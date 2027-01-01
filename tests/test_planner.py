from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import replace
from fractions import Fraction
from functools import partial
from pathlib import Path
from typing import Any

import pytest
from open_sets import UNMET
from reached_part import reached_part
from rebinding import rebind

from valgebra_planning import _instances as instances
from valgebra_planning import _tidying as tidying
from valgebra_planning import planner
from valgebra_planning._instances import Instances
from valgebra_planning._ranking import (
    _called,
    _fits,
    _left,
    _rank,
    _ranked,
    _returned,
    _Shares,
    _shortest,
    _ties,
)
from valgebra_planning._reasons import _literal, _needed, _unreturned
from valgebra_planning._search import (
    MAX_BINDINGS,
    _Argument,
    _branch,
    _guards,
    _keyed,
    _Label,
    _Search,
    _State,
    _telling,
)
from valgebra_planning._tidying import (
    _alone,
    _carry,
    _changed,
    _endings,
    _improved,
    _Known,
    _named,
    _once,
    _pair_stops,
    _prune,
    _read_once,
    _reads,
    _sinkable,
    _sunk,
    _test_first,
    _testing,
    _unpadded,
    _unread,
    _unrepeated,
    _untested,
    _without,
)
from valgebra_planning._valgebra import Sampler
from valgebra_planning.cells import abstract
from valgebra_planning.contracts import (
    Contract,
    Postcondition,
    Task,
    apart,
    meet,
    read_contract,
    read_postcondition,
    read_task,
    record_of,
    written,
)
from valgebra_planning.critic import critique, read_program
from valgebra_planning.flows import Flow, read_flow
from valgebra_planning.library import read_library
from valgebra_planning.mining import Types, mine
from valgebra_planning.planner import Plan, Uncovered, _alike, _among, _assumed, plan, predicates
from valgebra_planning.policy import Policy, listings, read_policy
from valgebra_planning.program import (
    Block,
    Branch,
    Call,
    Const,
    For,
    Next,
    Ref,
    Return,
    Stop,
    render,
    renumber,
    steps,
)
from valgebra_planning.run import run
from valgebra_planning.verify import Unproven, Unreached, Verification, verify

ORDER_ID = {"type": "string", "pattern": "^ord_[0-9]+$"}
CLAIM = {"type": "string", "pattern": "^cl_[0-9]+$"}


def _settle(name: str, status: str) -> dict[str, object]:
    return {
        "name": name,
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": ORDER_ID, "status": {"const": status}},
            "required": ["order_id", "status"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"claim_id": CLAIM},
            "required": ["claim_id"],
        },
    }


FIND: dict[str, object] = {
    "name": "find_order",
    "inputSchema": {
        "type": "object",
        "properties": {"order_id": ORDER_ID},
        "required": ["order_id"],
    },
    "outputSchema": {
        "type": "object",
        "properties": {
            "order": {
                "type": "object",
                "properties": {"status": {"enum": ["open", "shipped", "lost"]}},
                "required": ["status"],
            }
        },
        "required": ["order"],
    },
}
SETTLE = [_settle("void_order", "open"), _settle("refund", "shipped"), _settle("trace", "lost")]
TASK = read_task("settle an order", {"order_id": ORDER_ID}, CLAIM)


def _library(*specs: dict[str, object]) -> dict[str, Contract]:
    return {contract.name: contract for contract in map(read_contract, specs)}


def test_a_strong_program_branches_on_every_status_and_verifies() -> None:
    tools = _library(FIND, *SETTLE)
    found = plan(tools, TASK)
    assert found.strong
    assert found.program is not None
    assert found.uncovered == ()
    checked = verify(found.program, tools, TASK)
    assert checked.proven, render(found.program)
    assert checked.count("proven") == len(checked.links)
    text = render(found.program)
    assert text.count("if c1.order.status in ") == 2
    # The last status is settled by a direct call once the other two are tested away.
    assert steps(found.program) == 4


def test_a_weak_program_names_the_status_no_tool_settles() -> None:
    tools = _library(FIND, *SETTLE[:2])
    found = plan(tools, TASK)
    assert not found.strong
    assert found.program is not None
    assert [(gap.ref, gap.examples, gap.undecided) for gap in found.uncovered] == [
        ("c1.order.status", ("lost",), 0)
    ]
    checked = verify(found.program, tools, TASK)
    assert checked.count("refuted") == checked.count("undecided") == 0
    assert len(checked.gaps) == 1


def test_no_program_reaches_a_goal_no_tool_returns() -> None:
    tools = _library(FIND, *SETTLE)
    unreachable = read_task("nothing returns it", {"order_id": ORDER_ID}, {"const": "zz"})
    found = plan(tools, unreachable)
    assert found.program is None
    assert not found.strong


def test_a_value_already_held_inside_the_goal_is_returned_at_once() -> None:
    tools = _library(FIND)
    held = read_task("echo", {"order_id": ORDER_ID}, {"type": "string"})
    found = plan(tools, held)
    assert found.program is not None
    assert isinstance(found.program.end, Return)
    assert found.program.calls == ()


#: A goal no tool's result lies in by default.
NAMED = {"type": "string", "pattern": "^g_[0-9]+$"}


@pytest.mark.parametrize(
    ("made", "takes", "held", "written"),
    [
        ("f", "g", "x", "c1 = f(v=x)\nc2 = g(v=x, w=c1.out)\nreturn c2.done"),
        ("f", "g", "c1", "c2 = f(v=c1)\nc3 = g(v=c1, w=c2.out)\nreturn c3.done"),
        ("c1", "g", "x", "c2 = c1(v=x)\nc3 = g(v=x, w=c2.out)\nreturn c3.done"),
        ("c2", "g", "c1", "c3 = c2(v=c1)\nc4 = g(v=c1, w=c3.out)\nreturn c4.done"),
        ("f", "g", "c01", "c1 = f(v=c01)\nc2 = g(v=c01, w=c1.out)\nreturn c2.done"),
        ("f", "c10", "c0", "c11 = f(v=c0)\nc12 = c10(v=c0, w=c11.out)\nreturn c12.done"),
    ],
)
def test_a_result_is_named_past_every_input_and_tool_a_program_reads(
    made: str, takes: str, held: str, written: str
) -> None:
    # `g` reads the input again after `f`'s result is bound: a result named like the input
    # would rebind it, and one named like a tool would be the value the program calls.
    out = {"type": "string", "pattern": "^o_"}
    tools = {
        made: _required(made, {"v": {"type": "integer"}}, {"out": out}),
        takes: _required(takes, {"v": {"type": "integer"}, "w": out}, {"done": NAMED}),
    }
    task = read_task("t", {held: {"type": "integer"}}, NAMED)
    found = plan(tools, task)
    assert found.program is not None
    assert render(found.program) == written
    assert verify(read_program(written), tools, task).verified


@pytest.mark.parametrize(("others", "found"), [(15, True), (16, False)])
def test_a_call_is_tried_with_the_first_bindings_its_bound_allows(
    others: int, *, found: bool
) -> None:
    # The policy allows `use` on the `k` value alone, the last of the inputs: the 16th binding is
    # tried and the 17th is not, and the reason names the bound.
    tools = _library(
        {
            "name": "use",
            "inputSchema": _record_of("v", {"type": "string"}),
            "outputSchema": _record_of("r", NAMED),
        }
    )
    only_k = read_policy(
        {
            "name": "k alone",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "start",
                    "tool": "use",
                    "arguments": {"properties": {"v": {"type": "string", "pattern": "^k"}}},
                    "to": "used",
                },
                {"from": "start", "tool": "use", "to": "violated"},
            ],
        }
    )
    inputs = {f"a{at:02d}": {"type": "string", "pattern": "^a"} for at in range(others)}
    task = read_task("t", inputs | {"k": {"type": "string", "pattern": "^k"}}, NAMED)
    bounded = plan(tools, task, policies=[only_k], depth=1)
    assert (bounded.program is not None) is found
    assert found or f"from the first {MAX_BINDINGS} bindings" in (bounded.reason or "")


def test_the_depth_bounds_the_calls_and_tests_on_a_path() -> None:
    tools = _library(FIND, *SETTLE)
    assert plan(tools, TASK, depth=3, weak=False).program is None
    found = plan(tools, TASK, depth=4, weak=False)
    assert found.program is not None
    assert isinstance(found.program.end, Branch)


def test_a_return_of_what_the_task_holds_is_strong_at_the_bound_of_no_calls() -> None:
    held = read_task("held", {"x": NAMED}, NAMED)
    for depth in (0, 1):
        found = plan({}, held, depth=depth, weak=False)
        assert found.program is not None
        assert (render(found.program), found.strong, found.uncovered) == ("return x", True, ())


def test_a_plan_bounded_at_no_calls_calls_no_tool() -> None:
    # Three tools pass a value along to the goal: one program, of three calls.
    tools = _library(
        _passing("s1", {"type": "string", "pattern": "^a"}, {"type": "string", "pattern": "^b"}),
        _passing("s2", {"type": "string", "pattern": "^b"}, {"type": "string", "pattern": "^c"}),
        _passing("s3", {"type": "string", "pattern": "^c"}, NAMED),
    )
    chained = read_task("chained", {"x": {"type": "string", "pattern": "^a"}}, NAMED)
    found = plan(tools, chained, depth=3)
    assert found.program is not None
    assert found.strong
    assert len(found.program.calls) == 3
    bounded = plan(tools, chained, depth=0)
    assert (bounded.program, bounded.strong, bounded.cut) == (None, False, 1)
    assert bounded.reason is not None
    assert bounded.reason.startswith(
        "no program the search writes within the bound of 0 calls and tests, which cut paths short "
        "of the goal"
    )
    with pytest.raises(ValueError, match="a path may take, 0 or more, not -1"):
        plan(tools, chained, depth=-1)


#: A policy allowing `act` only once `ask` has answered yes.
AGREED = {
    "name": "agreed first",
    "initial": "start",
    "bad": ["violated"],
    "transitions": [
        {
            "from": "start",
            "tool": "ask",
            "result": {"properties": {"answer": {"const": "yes"}}},
            "to": "agreed",
        },
        {"from": "start", "tool": "act", "to": "violated"},
    ],
}


def _asking(answer: dict[str, Any]) -> dict[str, Contract]:
    """Return `ask`, read-only, its answer in ``answer``, and `act`, which returns a goal."""
    nothing = {"type": "object", "properties": {}}
    return _library(
        {
            "name": "ask",
            "inputSchema": nothing,
            "outputSchema": _record_of("answer", answer),
            "annotations": {"readOnlyHint": True},
        },
        {"name": "act", "inputSchema": nothing, "outputSchema": _record_of("done", NAMED)},
    )


def _holding(fields: dict[str, Any]) -> dict[str, Any]:
    """Return the schema of a record requiring each of ``fields``."""
    return {"type": "object", "properties": fields, "required": [*fields]}


def _record_of(key: str, schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": {key: schema}, "required": [key]}


def test_a_call_only_a_test_of_a_guard_allows_is_cut_by_the_bound_and_said_so() -> None:
    # `act` is allowed only on the yes side of a test of `ask`'s answer: a call, a test and a
    # call, which the bound of 2 cuts.
    tools, policies = _asking({"enum": ["yes", "no"]}), [read_policy(AGREED)]
    task = read_task("act", {}, NAMED)
    bounded = plan(tools, task, policies=policies, depth=2)
    assert (bounded.program, bounded.cut) == (None, 1)
    assert bounded.reason is not None
    assert bounded.reason.startswith(
        "no program the search writes within the bound of 2 calls and tests, which cut paths short "
        "of the goal"
    )
    found = plan(tools, task, policies=policies, depth=3)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = ask()\nif c1.answer in ('yes',):\n    c2 = act()\n    return c2.done\n"
        "else:\n    stop(c1.answer)"
    )


def _answering(**answer: dict[str, Any]) -> tuple[dict[str, Contract], Policy]:
    """Return `ask` answering a record of ``answer``, and `act`, allowed once it answered yes to it:
    a policy reading both fields of one answer."""
    record = {"type": "object", "properties": answer, "required": [*answer]}
    tools = _asking({"type": "string"}) | {"ask": _reading("ask", record)}
    yes = {"answer": {"const": "yes"}, "to": {"const": "act"}}
    spec = json.loads(json.dumps(AGREED))
    spec["transitions"][0]["result"] = {"properties": yes, "required": [*yes]}
    return tools, read_policy(spec)


def test_a_guard_of_two_fields_is_a_test_of_each_the_second_where_the_first_holds() -> None:
    """A yes to another question allows no act: the plan tests what was answered and what it was
    answered to, stops on each where it fails, and takes a step for each test."""
    tools, agreed = _answering(answer={"enum": ["yes", "no"]}, to={"enum": ["act", "wait"]})
    task = read_task("act", {}, NAMED)
    found = plan(tools, task, policies=[agreed], depth=4)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = ask()\n"
        "if c1.answer in ('yes',):\n"
        "    if c1.to in ('act',):\n"
        "        c2 = act()\n"
        "        return c2.done\n"
        "    else:\n"
        "        stop(c1.to)\n"
        "else:\n"
        "    stop(c1.answer)"
    )
    assert [(gap.ref, gap.examples) for gap in found.uncovered] == [
        ("c1.to", ("wait",)),
        ("c1.answer", ("no",)),
    ]
    checked = verify(found.program, tools, task, policies=[agreed])
    assert {link.verdict for link in checked.links} == {"proven"}
    # A call, two tests and a call: the bound of 3 cuts the path, and the one a step shorter on the
    # first test's other side, and says so.
    cut = plan(tools, task, policies=[agreed], depth=3)
    assert (cut.program, cut.cut) == (None, 2)


def test_a_guard_s_field_holding_its_members_alone_is_tested_by_none() -> None:
    """The field answered to lists `act` alone, so one test is written and its step is left. The
    call alone takes the transition where every field does."""
    tools, agreed = _answering(answer={"enum": ["yes", "no"]}, to={"const": "act"})
    task = read_task("act", {}, NAMED)
    found = plan(tools, task, policies=[agreed], depth=3)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = ask()\nif c1.answer in ('yes',):\n    c2 = act()\n    return c2.done\n"
        "else:\n    stop(c1.answer)"
    )
    # With every field's members the guard's, no test is written and the plan is strong.
    tools, agreed = _answering(answer={"const": "yes"}, to={"const": "act"})
    sure = plan(tools, task, policies=[agreed], depth=2)
    assert sure.program is not None
    assert (sure.strong, render(sure.program)) == (True, "c1 = ask()\nc2 = act()\nreturn c2.done")


def test_a_guard_one_field_of_which_no_result_meets_is_tested_by_none() -> None:
    """An answer never given to `act` allows none, whatever the other field holds, and neither does
    one whose record guarantees no such field."""
    task = read_task("act", {}, NAMED)
    tools, agreed = _answering(answer={"enum": ["yes", "no"]}, to={"enum": ["wait", "go"]})
    assert plan(tools, task, policies=[agreed], depth=6).program is None
    fields = {"answer": {"enum": ["yes", "no"]}, "to": {"type": "string"}}
    record = {"type": "object", "properties": fields}
    tools |= {"ask": _reading("ask", record | {"required": ["answer"]})}
    assert plan(tools, task, policies=[agreed], depth=6).program is None


def test_the_side_a_guard_fails_on_holds_the_answers_the_tool_gives_alone() -> None:
    """`ask` answers yes or no. A policy that also reads a maybe, after which nobody leaves, says
    nothing of the other side, where the answer is a no: the plan leaves there."""
    answer, ticket = {"enum": ["yes", "no"]}, _starting("^k")
    record = {"answer": answer, "ticket": ticket}
    tools = _asking(answer) | {
        "ask": _closed("ask", {}, record),
        "leave": _closed("leave", {"on": ticket}, {"left": NAMED}),
    }
    spec = json.loads(json.dumps(AGREED))
    maybe = {"properties": {"answer": {"const": "maybe"}}}
    spec["transitions"] += [
        {"from": "start", "tool": "ask", "result": maybe, "to": "put off"},
        {"from": "put off", "tool": "leave", "to": "violated"},
        {"from": "agreed", "tool": "leave", "to": "violated"},
    ]
    found = plan(tools, read_task("act", {}, NAMED), policies=[read_policy(spec)], depth=3)
    assert found.program is not None
    assert found.strong
    assert render(found.program) == (
        "c1 = ask()\nif c1.answer in ('yes',):\n    c2 = act()\n    return c2.done\n"
        "else:\n    c2 = leave(on=c1.ticket)\n    return c2.left"
    )


def test_the_side_a_guard_s_second_test_fails_on_holds_what_its_first_left(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past both tests each field holds the members listed, past the second alone the first does
    and the second the others, and past the first the second is not read. Each test is a step."""
    tools, agreed = _answering(answer={"enum": ["yes", "no"]}, to={"enum": ["act", "wait"]})
    abstraction = abstract(predicates(tools, read_task("act", {}, NAMED), [agreed]))
    search = _Search(tools, abstraction, frozenset(), policies=(agreed,))
    search.guards = _guards([agreed])
    ((_, tests),) = search.cuts(tools["ask"], "c1")
    answer, to = ((test.inside, test.cells - test.inside) for test in tests)
    state = _State(tuple((test.ref, test.cells) for test in tests), frozenset(), 2)
    read: list[tuple[str, object, int]] = []

    def solved(_self: Any, state: Any, depth: int, *, weak: bool) -> Any:
        assert weak
        read.append(("solve", tuple(cells for _, cells in state.refs), depth))
        return Block((), Return(tests[0].ref)) if len(read) == 1 else None

    def stopped(_self: Any, state: Any, ref: Ref, depth: int) -> Block:
        read.append((str(ref), tuple(cells for _, cells in state.refs), depth))
        return Block((), Stop(ref))

    monkeypatch.setattr(_Search, "solve", solved)
    monkeypatch.setattr(_Search, "stopping", stopped)
    monkeypatch.setattr(_Search, "settled", lambda _self, _state: True)
    assert search.sides(state, state, tests, 6, weak=True) is not None
    every = tests[1].cells
    assert read == [
        ("solve", (answer[0], to[0]), 3),
        ("solve", (answer[0], to[1]), 3),
        ("solve", (answer[1], every), 4),
        ("c1.to", (answer[0], to[1]), 3),
        ("c1.answer", (answer[1], every), 4),
    ]

    # Two tests and the call take three steps, and at three the yes side only returns.
    def untestable(tests: Any, depths: Any, *, weak: bool) -> list[bool]:
        return [search.untestable(state, tests, depth, weak=weak) for depth in depths]

    monkeypatch.setattr(_Search, "returnable", lambda _self, state: state.refs[1][1] == to[0])
    assert untestable(tests, (2, 3, 4), weak=False) == [True, False, False]
    assert search.cut == 0
    monkeypatch.setattr(_Search, "returnable", lambda _self, _state: None)
    assert untestable(tests, (2, 3, 4), weak=False) == [True, True, False]
    assert search.cut == 1
    # A weak program goes on from any side, and the first test's other side has a step left.
    assert untestable(tests, (2, 3, 4), weak=True) == [True, False, False]
    assert untestable(tests[:1], (1, 2, 3), weak=True) == [True, True, False]
    assert search.cut == 2
    monkeypatch.setattr(_Search, "returnable", lambda _self, state: state.refs[0][1] == answer[1])
    assert untestable(tests[:1], (2,), weak=True) == [False]
    assert untestable(tests[:1], (2,), weak=False) == [True]


DENIED = {
    "name": "shut out",
    "initial": "unread",
    "bad": ["violated"],
    "transitions": [
        {"from": "unread", "tool": "act", "to": "violated"},
        {"from": "unread", "tool": "ask", "to": "open"},
        {
            "from": "open",
            "tool": "ask",
            "result": {"properties": {"answer": {"enum": ["no", "never"]}}},
            "to": "shut",
        },
        {"from": "shut", "tool": "act", "to": "violated"},
    ],
}


def test_a_guard_a_policy_refuses_past_is_gone_on_from_where_it_fails() -> None:
    """`act` is refused once `ask` answered no or never, so the plan stops on the side the guard
    holds on and acts on the other, an observation splitting the belief into two cases (Bertoli
    et al. 2006, Def. 3.6); a strong program has none to take past a no."""
    tools = _asking({"enum": ["yes", "no", "never"]})
    task, policies = read_task("act", {}, NAMED), [read_policy(DENIED)]
    found = plan(tools, task, policies=policies)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = ask()\n"
        "if c1.answer in ('no', 'never',):\n"
        "    stop(c1.answer)\n"
        "else:\n"
        "    c2 = act()\n"
        "    return c2.done"
    )
    assert (found.strong, [(u.where, u.examples) for u in found.uncovered]) == (
        False,
        [("then", ("no", "never"))],
    )
    checked = verify(found.program, tools, task, policies=policies)
    assert {link.verdict for link in checked.links} == {"proven"}
    assert plan(tools, task, policies=policies, weak=False).program is None
    assert plan(tools, task, policies=policies, depth=2).cut == 1


def test_a_guard_of_two_fields_refused_past_is_gone_on_from_where_either_fails() -> None:
    tools, _ = _answering(answer={"enum": ["yes", "no"]}, to={"enum": ["act", "wait"]})
    spec = json.loads(json.dumps(DENIED))
    refused = {"answer": {"const": "no"}, "to": {"const": "act"}}
    spec["transitions"][2]["result"] = {"properties": refused, "required": [*refused]}
    found = plan(tools, read_task("act", {}, NAMED), policies=[read_policy(spec)])
    assert found.program is not None
    assert render(found.program) == (
        "c1 = ask()\n"
        "if c1.answer in ('no',):\n"
        "    if c1.to in ('act',):\n"
        "        stop(c1.to)\n"
        "    else:\n"
        "        c2 = act()\n"
        "        return c2.done\n"
        "else:\n"
        "    c2 = act()\n"
        "    return c2.done"
    )


ANSWERS = ("yes", "no", 1, None)


@pytest.mark.parametrize("elsewhere", [False, True], ids=["stops", "goes-on-elsewhere"])
@pytest.mark.parametrize(
    "allowed",
    [some for many in range(1, len(ANSWERS)) for some in itertools.combinations(ANSWERS, many)],
    ids=str,
)
def test_a_call_refused_past_some_answers_is_planned_as_one_allowed_past_the_others(
    allowed: tuple[Any, ...], *, elsewhere: bool
) -> None:
    """A rule refusing `act` past some answers allows it past the others alone, so the two ways to
    write it name one set of runs: each plan acts on the same answers and stops on the same, or
    goes on there with a tool the policy reads nothing of, and is proven."""
    refused = [one for one in ANSWERS if one not in allowed]
    tools = _asking({"enum": [*ANSWERS]})
    tools |= {"wait": _reading("wait", _record_of("left", NAMED))} if elsewhere else {}
    task, found = read_task("act", {}, NAMED), []
    for members, source in (([*allowed], "asked"), (refused, "after")):
        spec = json.loads(json.dumps(DENIED))
        first, asked, guarded, last = spec["transitions"]
        asked["to"] = guarded["from"] = "asked"
        guarded["result"] = {"properties": {"answer": {"enum": members}}}
        guarded["to"], last["from"] = "after", source
        spec["transitions"] = [first, asked, guarded, last]
        if elsewhere:
            spec["transitions"].append({"from": "unread", "tool": "wait", "to": "violated"})
        policy = read_policy(spec)
        planned = plan(tools, task, policies=[policy])
        assert planned.program is not None
        checked = verify(planned.program, tools, task, policies=[policy])
        assert {link.verdict for link in checked.links} == {"proven"}
        left = {one for gap in planned.uncovered for one in gap.examples}
        found.append((planned.strong, left))
    assert found[0] == found[1]
    assert found[0] == (elsewhere, set() if elsewhere else {*refused})


def test_a_field_no_result_meets_the_guard_on_opens_no_side() -> None:
    """`told` takes the act an answer is given to, which no answer names: the side the guard
    holds on holds no value, so it fills no argument and is written in no program."""
    tools, agreed = _answering(answer={"enum": ["yes", "no"]}, to={"enum": ["wait", "go"]})
    takes = {"type": "object", "properties": {"to": {"const": "act"}}, "required": ["to"]}
    told = {"name": "told", "inputSchema": takes, "outputSchema": _record_of("done", NAMED)}
    tools = {"ask": tools["ask"], "told": read_contract(told)}
    assert plan(tools, read_task("act", {}, NAMED), policies=[agreed], depth=6).program is None


def test_each_side_a_guard_s_test_fails_on_goes_on_from_what_it_holds() -> None:
    """`ask_again` may be called only where `ask` gave no yes to `act`, so the side each test fails
    on asks again, a step deeper on the second's."""
    tools, _ = _answering(answer={"enum": ["yes", "no"]}, to={"enum": ["act", "wait"]})
    tools |= {"ask_again": _reading("ask_again", _record_of("again", {"enum": ["yes", "no"]}))}
    yes = {"answer": {"const": "yes"}, "to": {"const": "act"}}
    asked = {"properties": yes, "required": [*yes]}
    policy = read_policy(
        {
            "name": "asked again after a no",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "ask", "to": "refused"},
                {"from": "refused", "tool": "ask", "result": asked, "to": "agreed"},
                {"from": "start", "tool": "ask_again", "to": "violated"},
                {"from": "agreed", "tool": "ask_again", "to": "violated"},
                {"from": "start", "tool": "act", "to": "violated"},
                {
                    "from": "refused",
                    "tool": "ask_again",
                    "result": {"properties": {"again": {"const": "yes"}}},
                    "to": "agreed",
                },
                {"from": "refused", "tool": "act", "to": "violated"},
            ],
        }
    )
    task = read_task("act", {}, NAMED)
    found = plan(tools, task, policies=[policy], depth=6)
    assert found.program is not None
    again = (
        "c2 = ask_again()\n"
        "{0}if c2.again in ('yes',):\n"
        "{0}    c3 = act()\n"
        "{0}    return c3.done\n"
        "{0}else:\n"
        "{0}    stop(c2.again)"
    )
    assert render(found.program) == (
        "c1 = ask()\n"
        "if c1.answer in ('yes',):\n"
        "    if c1.to in ('act',):\n"
        "        c2 = act()\n"
        "        return c2.done\n"
        "    else:\n"
        f"        {again.format(' ' * 8)}\n"
        "else:\n"
        f"    {again.format(' ' * 4)}"
    )
    checked = verify(found.program, tools, task, policies=[policy])
    assert {link.verdict for link in checked.links} == {"proven"}
    # Two steps fewer leave the inner side none to ask again in, and one fewer the outer.
    short = plan(tools, task, policies=[policy], depth=5)
    assert short.program is not None
    assert render(short.program).count("ask_again") == 1
    assert [gap.ref for gap in short.uncovered] == ["c1.to", "c2.again"]


def test_a_test_of_a_guard_is_written_where_two_steps_are_left() -> None:
    # The yes side returns the answer and the other stops: a call and a test, within 2.
    found = plan(
        _asking({"type": "string"}),
        read_task("yes", {}, {"const": "yes"}),
        policies=[read_policy(AGREED)],
        depth=2,
    )
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == (
        "c1 = ask()\nif c1.answer in ('yes',):\n    return c1.answer\nelse:\n    stop(c1.answer)"
    )


def test_a_guard_test_whose_yes_side_cannot_return_steps_no_policy_at_the_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # With two steps left a guard's test has none past it, so its yes side only returns: `ask`'s
    # answer holds no value of the goal, the path is cut, and no side's policy is stepped. With
    # three, the sides are searched.
    sides: list[str] = []
    policed = _Search.policed

    def stepped(self: Any, *args: Any) -> Any:
        if len(args) == 4:
            sides.append(args[1].name)
        return policed(self, *args)

    monkeypatch.setattr(_Search, "policed", stepped)
    tools, task, policies = (
        _asking({"enum": ["yes", "no"]}),
        read_task("act", {}, NAMED),
        [read_policy(AGREED)],
    )
    assert plan(tools, task, policies=policies, depth=2).cut == 1
    assert sides == []
    plan(tools, task, policies=policies, depth=3)
    assert sides


def test_each_guard_test_the_bound_cuts_is_counted() -> None:
    # `ask` and `check` each answer what lets `act` run: each of their guards' tests is cut at
    # the bound of 2, beside the path through both, which the search reads in one order: each
    # count adds to the others.
    nothing = {"type": "object", "properties": {}}
    answered = _record_of("answer", {"enum": ["yes", "no"]})
    tools = _library(
        {"name": "ask", "inputSchema": nothing, "outputSchema": answered},
        {"name": "check", "inputSchema": nothing, "outputSchema": answered},
        {"name": "act", "inputSchema": nothing, "outputSchema": _record_of("done", NAMED)},
    )
    yes = {"properties": {"answer": {"const": "yes"}}}
    either = read_policy(
        {
            "name": "either answers first",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "ask", "result": yes, "to": "agreed"},
                {"from": "start", "tool": "check", "result": yes, "to": "agreed"},
                {"from": "start", "tool": "act", "to": "violated"},
            ],
        }
    )
    found = plan(tools, read_task("act", {}, NAMED), policies=[either], depth=2)
    assert (found.program, found.cut) == (None, 3)


def test_once_the_bound_cut_a_path_a_search_calls_only_a_tool_a_return_may_follow_within_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `join` alone returns a goal, from what three tools each return: four calls.
    parts = {name: {"type": "string", "pattern": f"^{name}"} for name in "abc"}
    start = {"type": "string", "pattern": "^x"}
    tools = _library(
        *(_passing(name, start, part) for name, part in parts.items()),
        {
            "name": "join",
            "inputSchema": {"type": "object", "properties": parts, "required": [*parts]},
            "outputSchema": _record_of("done", NAMED),
        },
    )
    task = read_task("joined", {"x": start}, NAMED)
    made: list[tuple[int, str]] = []
    read: list[tuple[Any, int]] = []
    call, reaching = _Search.call, _Search.reaching

    def called(self: Any, state: Any, contract: Contract, depth: int, *, weak: bool) -> Any:
        if self.cut:
            made.append((depth, contract.name))
        return call(self, state, contract, depth, weak=weak)

    def asked(self: Any, state: Any, depth: int) -> frozenset[str]:
        read.append((state, depth))
        return reaching(self, state, depth)

    monkeypatch.setattr(_Search, "call", called)
    monkeypatch.setattr(_Search, "reaching", asked)
    # A value in the goal the task holds, read from no input it requires, is returned on no path.
    holding = read_task("joined", {"x": start, "y": NAMED}, NAMED, reads=["x"])
    assert (plan(tools, holding, depth=3, weak=False).program, len(made)) == (None, 2)
    made.clear()
    read.clear()
    found = plan(tools, task, depth=3, weak=False)
    # Each bound cuts the first path it follows to its end. Calls that need nothing of each other
    # count as one step, so from the start a bound of three leaves room for `join` after each.
    assert (found.program, found.cut, made) == (None, 1, [(3, "b"), (3, "c")])
    # What a state reaches is read once for all its calls.
    assert len({(id(state), depth) for state, depth in read}) == len(read)
    found = plan(tools, task, depth=4)
    assert found.program is not None
    assert [step.tool for step in found.program.calls] == ["a", "b", "c", "join"]


def test_a_call_under_a_test_of_its_argument_is_cut_by_the_bound_and_said_so() -> None:
    # `x` only meets `f`'s argument: a test and the call, which the bound of 1 cuts.
    tools = _library(_passing("f", {"type": "string", "pattern": "^a"}, NAMED))
    task = read_task("t", {"x": {"type": "string"}}, NAMED)
    bounded = plan(tools, task, depth=1)
    assert (bounded.program, bounded.cut) == (None, 1)
    assert bounded.reason is not None
    assert bounded.reason.startswith(
        "no program the search writes within the bound of 1 calls and tests, which cut paths short "
        "of the goal"
    )
    found = plan(tools, task, depth=2)
    assert found.program is not None
    assert render(found.program) == (
        "if x in f.x:\n    c1 = f(x=x)\n    return c1.y\nelse:\n    stop(x)"
    )


def _arrays(*keys: tuple[str, str]) -> dict[str, Any]:
    record = {
        "type": "object",
        "properties": {name: {"type": kind} for name, kind in keys},
        "required": [name for name, _ in keys],
    }
    return {"type": "array", "items": record}


def _passing(name: str, takes: dict[str, Any], gives: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "inputSchema": {"type": "object", "properties": {"x": takes}, "required": ["x"]},
        "outputSchema": {"type": "object", "properties": {"y": gives}, "required": ["y"]},
    }


#: Arrays of records beside arrays of strings, whose meets valgebra leaves partly undecided, and
#: three of whose sets more than one slot names.
STRINGS: dict[str, Any] = {"type": "array", "items": {"type": "string"}}
ARRAYS: list[dict[str, Any]] = [
    _passing("t0", STRINGS | {"minItems": 1}, _arrays(("c", "string")) | {"minItems": 1}),
    _passing("t1", _arrays(("a", "string"), ("b", "integer")), _arrays(("b", "integer"))),
    _passing("t2", _arrays(("c", "string")) | {"minItems": 1}, _arrays(("a", "string"))),
    _passing("t3", STRINGS, STRINGS | {"minItems": 1}),
    _passing("t4", _arrays(("b", "integer")), STRINGS | {"minItems": 1}),
]


def _taking(name: str, takes: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "inputSchema": {"type": "object", "properties": {"x": takes}, "required": ["x"]},
    }


#: Arrays of objects beside the values that are not arrays of three booleans or more. Cut in
#: their listing order, these keep 9 cells, 1 undecided, and cut in the reverse 9, each
#: decided: valgebra proves the arrays of three booleans or more inhabited in the reverse
#: alone, and no candidate lies there.
BOOLEAN_ARRAYS: list[dict[str, Any]] = [
    _taking("t0", {"type": "array", "items": {"type": "object"}}),
    _taking("t1", {"not": {"type": "array", "items": {"type": "boolean"}, "minItems": 3}}),
]


@pytest.mark.parametrize("tools", [ARRAYS, BOOLEAN_ARRAYS], ids=["records", "booleans"])
def test_the_cut_is_the_same_whatever_order_the_tools_are_listed_in(
    tools: list[dict[str, Any]],
) -> None:
    task = read_task("a string", {"text": {"type": "string"}}, {"type": "string"})
    cuts = set()
    for order in (tools, tools[::-1]):
        cut = abstract(predicates({spec["name"]: read_contract(spec) for spec in order}, task))
        names = [predicate.names for predicate in cut.predicates]
        cuts.add(
            frozenset(
                (cell.kind, frozenset(names[i] for i in cell.inside), cell.status)
                for cell in cut.cells
            )
        )
    assert len(cuts) == 1


def test_a_cut_of_arrays_of_records_keeps_each_drawn_value_in_one_cell() -> None:
    # The cut of these keeps 16 cells, 2 undecided, each a meet of arrays of records that
    # valgebra leaves open asked cut by cut and spelled whole alike.
    task = read_task("a string", {"text": {"type": "string"}}, {"type": "string"})
    found = predicates({spec["name"]: read_contract(spec) for spec in ARRAYS}, task)
    cut = abstract(found)
    assert len(cut.cells) <= 16
    assert sum(cell.status == "undecided" for cell in cut.cells) <= 2
    # A part dropped as empty holds no value: every value drawn lies in exactly one cell.
    rng = random.Random(0)
    drawn = [v for p in found for v in Sampler(p.root, rng).draw(p.schema, 20)]
    assert drawn
    assert all(sum(cell.values.is_valid(v) for cell in cut.cells) == 1 for v in drawn)


def test_a_cell_of_many_overlapping_ranges_is_decided() -> None:
    # Ranges sharing one value overlap, so no relation settles a cut, and a cell is the meet of
    # many ranges and complements: the cut of these keeps 135 cells, which valgebra decides
    # asked cut by cut and spelled whole alike.
    rng = random.Random(2)

    def quota() -> dict[str, Any]:
        low, high = rng.randrange(10000, 15000), rng.randrange(15000, 20000)
        return {"type": "integer", "minimum": low, "maximum": high}

    specs = [_passing(f"t{i}", quota(), quota()) for i in range(32)]
    held = {"x": {"type": "integer", "minimum": 15000, "maximum": 15000}}
    task = read_task("a quota", held, {"type": "integer"})
    found = predicates({spec["name"]: read_contract(spec) for spec in specs}, task)
    cut = abstract(found)
    assert len(cut.cells) == 135
    assert all(cell.status == "inhabited" for cell in cut.cells)
    # A part dropped as empty holds no value: every value drawn lies in exactly one cell.
    draw = random.Random(0)
    drawn = [v for p in found for v in Sampler(p.root, draw).draw(p.schema, 20)]
    assert drawn
    assert all(sum(cell.values.is_valid(v) for cell in cut.cells) == 1 for v in drawn)


def test_two_spellings_of_one_set_are_one_predicate() -> None:
    spelled = [
        _passing("u", {"type": "string", "description": "a code"}, {"type": "integer"}),
        _passing("v", {"type": "string", "title": "Code"}, {"type": "integer", "default": 0}),
    ]
    task = read_task("an integer", {"text": {"type": "string"}}, {"type": "integer"})
    found = predicates({spec["name"]: read_contract(spec) for spec in spelled}, task)
    by_name = {name: predicate for predicate in found for name in predicate.names}
    assert by_name[("argument", "u", "x")] is by_name[("argument", "v", "x")]
    assert by_name[("result", "u", "y")] is by_name[("result", "v", "y")]


def test_a_field_the_task_holds_is_named_by_its_input_and_path_after_an_argument_of_its_set() -> (
    None
):
    # Each set is named by its kind, then a slot's by its input and each step of its path, and
    # the sets are gathered in their names' order: the field `id` of the input `order` and the
    # argument `a.v` hold one set, spelled as the argument.
    x = {"type": "string", "pattern": "^x_"}
    goal = {"type": "string", "pattern": "^g"}
    a = _passing("a", x, goal)
    task = read_task(
        "t", {"order": {"type": "object", "properties": {"id": x}, "required": ["id"]}}, goal
    )
    found = predicates({"a": read_contract(a)}, task)
    assert [predicate.names for predicate in found] == [
        (("argument", "a", "x"), ("held", "order", "id")),
        (("goal",), ("result", "a", "y")),
    ]


#: Two tools returning one set, and a call whose argument a rule lets one of them fill.
TWINS = {
    "other": {"name": "other", "inputSchema": {"type": "object"}, "outputSchema": {}},
    "ask": {"name": "ask", "inputSchema": {"type": "object"}, "outputSchema": {}},
    "act": {
        "name": "act",
        "inputSchema": {
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
            "additionalProperties": False,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string", "pattern": "^id_"}},
            "required": ["id"],
        },
    },
}
TWIN_RESULT = {
    "type": "object",
    "properties": {"v": {"type": "string"}},
    "required": ["v"],
    "additionalProperties": False,
}
ACTED = read_task("act", {}, {"type": "string", "pattern": "^id_"})


#: The argument a rule on `_twins`' values holds.
SINK = {"tool": "act", "argument": "x"}


def _twins(order: tuple[str, ...]) -> dict[str, Contract]:
    specs = {name: {**TWINS[name]} for name in order}
    for name in ("other", "ask"):
        specs[name]["outputSchema"] = TWIN_RESULT
    return {name: read_contract(spec) for name, spec in specs.items()}


@pytest.mark.parametrize("order", list(itertools.permutations(TWINS)))
def test_a_strong_program_a_flow_admits_is_found_at_its_depth_whatever_the_order(
    order: tuple[str, ...],
) -> None:
    only = read_flow(
        {
            "name": "the ask's",
            "sources": ["ask"],
            "sink": {"tool": "act", "argument": "x"},
            "only": True,
        }
    )
    found = plan(_twins(order), ACTED, depth=2, flows=(only,))
    assert found.strong
    assert found.program is not None
    assert render(found.program) == "c1 = ask()\nc2 = act(x=c1.v)\nreturn c2.id"


def test_the_arguments_a_call_fills_are_read_once_a_search(monkeypatch: pytest.MonkeyPatch) -> None:
    # Each tool, of one argument, is called from many states, and what it takes is its own alone.
    made: list[str] = []
    asked: list[str] = []
    required = _Search.required

    def filled(name: str, *given: Any, **named: Any) -> _Argument:
        made.append(name)
        return _Argument(name, *given, **named)

    def requiring(self: Any, contract: Contract, reading: frozenset[str]) -> Any:
        asked.append(contract.name)
        return required(self, contract, reading)

    monkeypatch.setattr("valgebra_planning._search._Argument", filled)
    monkeypatch.setattr(_Search, "required", requiring)
    tools = _twins(("other", "ask", "act"))
    assert plan(tools, ACTED, depth=3).program is not None
    assert set(asked) == set(tools)
    assert made == [slot.path[0] for name in dict.fromkeys(asked) for slot in tools[name].arguments]
    assert len(asked) > len(made) > 0


def test_an_argument_the_task_fixes_has_no_cell_read_of_it() -> None:
    tools = _twins(("other", "ask", "act"))
    fixed = Ref("constant:0")
    abstraction = abstract(predicates(tools, ACTED))
    search = _Search(tools, abstraction, frozenset(), fixed={("act", "x"): fixed})
    [slot] = tools["act"].arguments
    assert search.required(tools["act"], frozenset()) == (("x", slot, fixed, frozenset(), False),)
    assert search.takes == {}


@pytest.mark.parametrize(
    ("rule", "refused"),
    [
        ({"sources": ["ask"], "only": True}, True),
        ({"sources": ["other"]}, True),
        ({"sources": ["other"], "endorsed": {"type": "string"}}, False),
        ({"sources": ["ask"], "only": True, "sink": {"tool": "ask", "argument": "x"}}, False),
        (None, False),
    ],
    ids=["only", "sources", "endorsed", "another-sink", "no-rule"],
)
def test_a_binding_a_flow_rule_refuses_by_its_origin_is_left_out_before_its_step(
    monkeypatch: pytest.MonkeyPatch, rule: dict[str, Any] | None, *, refused: bool
) -> None:
    # `other` is called first, and a rule holding its value refuses it at `act.x` in every call
    # that takes it there, so the search steps no policy for one. A value the rule may endorse,
    # and one at the sink of another tool, is asked of the rule with the call's other values.
    order = ("other", "ask", "act")
    rules = () if rule is None else (read_flow({"name": "r", "sink": SINK} | rule),)
    unrefused, policed = _Search.unrefused, _Search.policed
    read: list[int] = []
    stepped: list[tuple[str, str]] = []

    def reading(self: Any, state: Any, contract: Any, choices: Any, picks: Any) -> Any:
        drawn = list(picks)
        kept = list(unrefused(self, state, contract, choices, iter(drawn)))
        read.append(len(drawn) - len(kept))
        return iter(kept)

    def stepping(self: Any, state: Any, contract: Contract, bindings: Any, *args: Any) -> Any:
        stepped.extend((contract.name, state.origin(ref)) for _, ref in bindings)
        return policed(self, state, contract, bindings, *args)

    monkeypatch.setattr(_Search, "unrefused", reading)
    monkeypatch.setattr(_Search, "policed", stepping)
    found = plan(_twins(order), ACTED, depth=3, flows=rules)
    assert found.program is not None
    assert (("act", "other") not in stepped) is refused
    assert any(read) is refused
    assert bool(read) is bool(rules)
    monkeypatch.setattr(_Search, "unrefused", lambda *given: given[-1])
    every = plan(_twins(order), ACTED, depth=3, flows=rules)
    assert ("act", "other") in stepped
    assert (every.program, every.expanded, every.cut) == (found.program, found.expanded, found.cut)


@pytest.mark.parametrize("order", list(itertools.permutations(TWINS)))
def test_a_strong_program_mined_types_admit_is_found_at_its_depth_whatever_the_order(
    order: tuple[str, ...],
) -> None:
    calls = [
        {"tool": "ask", "arguments": {}, "result": {"v": "k1"}},
        {"tool": "act", "arguments": {"x": "k1"}, "result": {"id": "id_1"}},
        {"tool": "other", "arguments": {}, "result": {"v": "z9"}},
    ]
    contracts = _twins(order)
    found = plan(contracts, ACTED, depth=2, types=mine(calls, contracts))
    assert found.strong


def test_a_plan_with_no_program_says_whether_the_bound_cut_a_path() -> None:
    tools = _twins(("other", "ask", "act"))
    shallow = plan(tools, ACTED, depth=1)
    assert shallow.program is None
    assert shallow.reason is not None
    assert shallow.reason.startswith(
        "no program the search writes within the bound of 1 calls and tests, which cut"
    )
    # No path of any length reaches a value inside this goal, so the count from the start is
    # none and no deeper search finds a program, at any binding.
    unreachable = plan(tools, read_task("never", {}, {"type": "string", "pattern": "^zz_"}))
    assert unreachable.program is None
    assert not unreachable.cut
    assert unreachable.reason == (
        "no program the search writes: no path it writes returns at any bound, so no deeper "
        "search finds one; each of ask.v, other.v meets the goal and lies outside it, and lists "
        "no members a test into the goal could name"
    )
    assert plan(tools, ACTED).reason is None


def test_a_reason_claims_no_program_but_of_those_the_search_writes() -> None:
    # The search loops over no array, so it writes no program reading `items`; the critic reads
    # one, which reaches the goal where the array holds an item.
    number = {"type": "integer"}
    items = {"type": "object", "properties": {"items": {"type": "array", "items": number}}}
    tools = {"f": _reading("f", {**items, "required": ["items"]})}
    task = read_task("a number", {}, number)
    found = plan(tools, task)
    assert found.program is None
    assert found.reason is not None
    assert found.reason == (
        "no program the search writes: no path it writes returns at any bound, so no deeper "
        "search finds one; f.items[] meets the goal in an item of an array, and the search writes "
        "no loop, where a program written elsewhere may read it"
    )
    looped = "c1 = f()\nfor x in c1.items:\n    return x\nstop(c1.items)\n"
    checked = critique(looped, tools, task).verification
    assert checked.verified
    assert checked.returns


def test_a_plan_asked_for_a_strong_program_alone_claims_no_strong_one() -> None:
    number = {"type": "integer"}
    tools = {"f": _reading("f", {"type": "object", "properties": {"n": number}})}
    task = read_task("a number", {}, number)
    assert plan(tools, task).program is not None
    found = plan(tools, task, weak=False)
    assert found.program is None
    assert found.reason is not None
    assert found.reason.startswith("no strong program the search writes: no path reached")


#: A record whose `y` lists `"b"`, which the root's `not` rules out of every value.
_NO_B: dict[str, Any] = {
    "type": "object",
    "properties": {"y": {"enum": ["a", "b"]}},
    "required": ["y"],
    "additionalProperties": False,
    "not": {"properties": {"y": {"const": "b"}}},
}
#: The reason past the bound's sentence where the search writes only a test of `c1.y` into `"b"`.
_NO_B_REASON = (
    "no program the search writes returns on an execution valgebra proves: no path reached the "
    "bound of 6, so no deeper search finds one from the first 16 bindings of each call the "
    "search tries; one it writes returns c1.y past the tests of c1.y, which valgebra proves no "
    "value meets"
)


def test_a_weak_program_is_planned_only_where_valgebra_proves_a_return_reached() -> None:
    """`y`'s slot lists `"b"`, so the cells hold a path testing it into the goal, and valgebra
    proves no value of the result meets the test: the return is reached on no execution."""
    letter = {"enum": ["b", "c"]}
    task = read_task("a letter", {}, letter)
    found = plan({"f": _reading("f", _NO_B)}, task)
    assert found.program is None
    assert found.reason == _NO_B_REASON
    allowed = {key: value for key, value in _NO_B.items() if key != "not"}
    tested = "if c1.y in ('b',):\n    return c1.y\nelse:\n    stop(c1.y)"
    program = plan({"f": _reading("f", allowed)}, task).program
    assert program is not None
    assert render(program) == f"c1 = f()\n{tested}"
    # Left out, the program of `f` costs no other tool's.
    program = plan({"f": _reading("f", _NO_B), "g": _reading("g", allowed)}, task).program
    assert program is not None
    assert render(program) == f"c1 = g()\n{tested}"
    # Nor is the one toward a later goal kept.
    later = read_task("a letter", {}, {"const": "z"}, fallbacks=[letter])
    found = plan({"f": _reading("f", _NO_B)}, later)
    assert found.program is None
    assert found.reason == _NO_B_REASON


def test_a_reason_names_each_reference_a_test_on_the_way_to_the_return_narrowed() -> None:
    """`r` holds null or a record whose `y` is not `"b"`: the return past the test of `r`'s members
    and of `y`'s is reached by no value, and the reason names both tests."""
    inner = {
        "type": "object",
        "properties": {"y": {"enum": ["a", "b"]}},
        "required": ["y"],
        "additionalProperties": False,
    }
    output = {
        "type": "object",
        "properties": {"r": {"anyOf": [{"type": "null"}, inner]}},
        "required": ["r"],
        "additionalProperties": False,
        "not": {"properties": {"r": {"type": "object", "properties": {"y": {"const": "b"}}}}},
    }
    found = plan({"f": _reading("f", output)}, read_task("a letter", {}, {"enum": ["b", "c"]}))
    assert found.program is None
    assert found.reason is not None
    assert found.reason.endswith(
        "; one it writes returns c1.r.y past the tests of c1.r, c1.r.y, which valgebra proves no "
        "value meets"
    )


@pytest.mark.left_open
def test_a_reason_says_where_valgebra_leaves_a_return_open() -> None:
    """`w` requires a `v` no number is, which valgebra leaves open: a test of `u` is written, and
    valgebra proves neither that a value of `w` meets it nor that none does."""
    w = {
        "type": "object",
        "properties": {"u": {"enum": ["b", "c"]}, "v": UNMET},
        "required": ["v"],
        "additionalProperties": False,
    }
    output = {
        "type": "object",
        "properties": {"w": w},
        "required": ["w"],
        "additionalProperties": False,
    }
    found = plan({"f": _reading("f", output)}, read_task("a letter", {}, {"enum": ["b", "c"]}))
    assert found.program is None
    assert found.reason is not None
    assert found.reason.endswith(
        "; one it writes returns c1.w.u past the tests of c1.w, which valgebra proves neither "
        "some value meets nor none does"
    )


def test_a_reason_names_a_return_and_never_a_stop_no_value_reaches() -> None:
    stop = Unreached("else", "c1.y", ("c1.y",), stops=True)
    tested = Unproven("then", "c1.w.u", ("c1.w",))
    assert _unreturned(Verification((), (), unreached=(stop,), unproven=(tested,))) == (
        "; one it writes returns c1.w.u past the tests of c1.w, which valgebra proves neither "
        "some value meets nor none does"
    )


def _reading(name: str, output: dict[str, Any]) -> Contract:
    """Return a tool of no argument returning ``output`` as written."""
    return read_contract(
        {"name": name, "inputSchema": {"type": "object", "properties": {}}, "outputSchema": output}
    )


#: Output schemas valgebra proves no value meets, each a record of the goal's field.
_RETURNING_NOTHING = {
    "a clash": {"allOf": [{"type": "object"}, {"type": "string"}]},
    "a not of everything": {"not": {}},
    "a required field of no value": {
        "properties": {"n": {"type": "integer"}, "m": False},
        "required": ["n", "m"],
    },
}


@pytest.mark.parametrize("errors", [False, True])
@pytest.mark.parametrize("nothing", _RETURNING_NOTHING.values(), ids=_RETURNING_NOTHING)
def test_a_tool_valgebra_proves_returns_no_value_is_called_on_no_path(
    nothing: dict[str, Any], *, errors: bool
) -> None:
    """A call of `f` has no outcome but an error (Cimatti et al. 2003, Def. 2.1), which reaches
    nothing a program does not reach without the call: `g` is called, and alone `f` is named."""
    count = {"type": "integer"}
    record = {"type": "object", "properties": {"n": count}, "required": ["n"]}
    empty = _reading("f", record | nothing)
    task = read_task("an n", {}, count)
    found = plan({"f": empty, "g": _reading("g", record)}, task, errors=errors)
    assert found.program is not None
    assert render(found.program).startswith("c1 = g()")
    # `z` is as empty, and no result of it would meet the goal: the reason leaves it out.
    unrelated = _reading(
        "z", {"type": "object", "properties": {"s": {"type": "string"}}, "not": {}}
    )
    alone = plan({"f": empty, "z": unrelated}, task, errors=errors)
    assert alone.program is None
    assert alone.reason is not None
    assert alone.reason.endswith(
        "; valgebra proves no value is a result of f, which no program calls"
    )
    both = plan({"f": empty, "e": _reading("e", record | nothing), "z": unrelated}, task)
    assert both.reason is not None
    assert both.reason.endswith(
        "; valgebra proves no value is a result of e, f, which no program calls"
    )


def test_an_input_tested_for_a_tool_no_value_is_a_result_of_is_no_answer() -> None:
    """The test of `i` for `f` narrows it into the goal, and no tool returned it."""
    letter = {"enum": ["a"]}
    nothing = {"type": "object", "properties": {"n": letter}, "required": ["n"], "not": {}}
    f = read_contract(
        {
            "name": "f",
            "inputSchema": {"type": "object", "properties": {"p": letter}, "required": ["p"]},
            "outputSchema": nothing,
        }
    )
    task = read_task("an a", {"i": {"enum": ["a", "b"]}}, letter)
    found = plan({"f": f}, task)
    assert found.program is None
    assert found.reason is not None
    assert found.reason.endswith(
        "; valgebra proves no value is a result of f, which no program calls; i lies inside the "
        "goal only past a test of it for an argument, and the search returns no input a test "
        "alone puts there, where a program written elsewhere may"
    )
    written = "if i in f.p:\n    return i\nelse:\n    stop(i)\n"
    assert critique(written, {"f": f}, task).verification.returns == ("then",)


def test_a_test_for_an_argument_of_a_tool_no_value_is_a_result_of_takes_a_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The test is a step of the bound, and the side it holds on is searched as weakly as the
    program: `g` is called there and its result tested, three steps no bound of two holds."""
    letter = {"enum": ["a"]}
    nothing = {"type": "object", "properties": {"n": letter}, "required": ["n"], "not": {}}
    taking = {"type": "object", "properties": {"p": letter}, "required": ["p"]}
    f = read_contract({"name": "f", "inputSchema": taking, "outputSchema": nothing})
    count = {"type": "object", "properties": {"n": {"type": "integer"}}}
    g = read_contract({"name": "g", "inputSchema": taking, "outputSchema": count})
    tools, task = (
        {"f": f, "g": g},
        read_task("an n", {"i": {"enum": ["a", "b"]}}, {"type": "integer"}),
    )
    assert plan(tools, task, depth=2).program is None
    guarded, found = _Search.guarded, []

    def spied(search: _Search, *args: Any, weak: bool) -> tuple[Block, Block] | None:
        sides = guarded(search, *args, weak=weak)
        found.append((args[1].name, args[-1], weak, sides and [*map(render, sides)]))
        return sides

    monkeypatch.setattr(_Search, "guarded", spied)
    assert plan(tools, task, depth=3).program is not None
    held = 'c1 = g(p=i)\nif "n" in c1:\n    return c1.n\nelse:\n    stop(c1)'
    assert ("f", 3, True, [held, "stop(i)"]) in found


def test_no_booking_is_read_back_with_a_tool_no_value_is_a_result_of() -> None:
    """The read shows nothing, so the block stops on the parcel, as where a policy refuses it."""
    reader = BOOKING["find_booking"]
    empty = {**reader, "outputSchema": {**reader["outputSchema"], "not": {}}}
    tools = {"book": read_contract(BOOKING["book"]), "find_booking": read_contract(empty)}
    found = plan(tools, BOOK, errors=True, postconditions=[read_postcondition(BOOKED, tools)])
    assert found.program is not None
    assert render(found.program) == _booked("    stop(parcel_id)\n")


def test_each_call_a_search_makes_is_named_after_its_place_on_the_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The name holds whatever the call does on an error: retried, a block checking its effect or
    planning past it, a stop, or nothing."""
    search, met = _Search.failure, set()

    def failure(self: _Search, state: _State, *args: Any, **named: Any) -> Any:
        made, result = search(self, state, *args, **named), args[3]
        assert result == f"c{state.fresh}"
        if made is not None:
            call: Call = made[0]
            assert call.result == result
            ends = None if call.on_error is None else type(call.on_error.end)
            met.add("retry" if call.retry else ends)
        return made

    monkeypatch.setattr(_Search, "failure", failure)
    tools = {name: read_contract(spec) for name, spec in BOOKING.items()}
    post = read_postcondition(BOOKED, tools)
    assert plan(tools, BOOK, errors=True, postconditions=[post]).program is not None
    assert plan(tools, BOOK).program is not None
    other = read_contract({**BOOKING["book"], "name": "reserve"})
    assert plan({"book": tools["book"], "reserve": other}, BOOK, errors=True).program is not None
    assert met == {"retry", Branch, Return, Stop, None}
    # A call given nothing, on a path holding nothing: its error ends the run.
    alone = read_contract({**BOOKING["book"], "inputSchema": {"type": "object"}})
    assert plan({"book": alone}, read_task("t", {}, LABEL), errors=True).program is not None


def test_a_key_of_a_result_is_tested_into_the_goal() -> None:
    # `f() -> {a?: integer}`: a test of the key is an observation splitting the belief, `a` held
    # on its `then` side, and a weak plan stops on the other, the task tolerating it.
    count = {"type": "integer"}
    optional = {"f": _reading("f", {"type": "object", "properties": {"a": count}})}
    task = read_task("an a", {}, count, stops={"f": {}})
    found = plan(optional, task)
    assert found.program is not None
    assert render(found.program) == 'c1 = f()\nif "a" in c1:\n    return c1.a\nelse:\n    stop(c1)'
    checked = verify(found.program, optional, task)
    assert checked.weak
    assert {link.verdict for link in checked.links} == {"proven"}
    assert run(found.program, optional, task, {}, {"f": lambda: {"a": 3}}).value == 3
    lacking = run(found.program, optional, task, {}, {"f": dict})
    assert (lacking.stopped, lacking.value) == ("c1", {})
    # The stop names the key the result lacks and a value of it without the key, which no cell
    # tells apart from one holding it.
    assert [(u.where, u.ref, u.lacks, u.examples) for u in found.uncovered] == [
        ("else", "c1", "a", ({},))
    ]


@pytest.mark.parametrize(
    "kind",
    [{}, {"type": ["object", "string"]}, {"type": ["array", "object"]}],
    ids=["untyped", "string", "array"],
)
@pytest.mark.parametrize("below", [False, True], ids=["the-result", "a-field"])
def test_no_key_is_tested_of_a_value_that_may_be_no_object(
    kind: dict[str, Any], *, below: bool
) -> None:
    # Python reads `in` on an array as membership, on a string as a substring and on a null as an
    # error, so a program testing a key of one is refuted, and no test of members tells an object
    # from a string or an array: the reason names the field in its place.
    count = {"type": "integer"}
    output = {"properties": {"a": count}, **kind}
    if below:
        output = {"type": "object", "properties": {"r": output}, "required": ["r"]}
    found = plan({"f": _reading("f", output)}, read_task("an a", {}, count))
    assert found.program is None
    assert found.reason is not None
    assert found.reason.endswith(
        f"; f.{'r.' * below}a meets the goal where present, in a value that may be no object: a "
        "key is tested of an object alone, and the search writes no test that tells one apart"
    )
    assert "guarantees it" not in found.reason


def test_the_reason_names_what_meets_the_goal_past_the_search_in_order() -> None:
    """A field outside the goal, one past the levels read, two in a value that may be no object,
    and a tool no value is a result of: each clause follows the one before."""
    count = {"type": "integer"}
    inner = {"type": "object", "properties": {"a": count}, "required": ["a"]}
    record = {"type": "object", "properties": {"n": count}, "required": ["n"]}
    tools = {
        "near": _reading("near", _record_of("v", {"type": "number"})),
        "deep": _reading("deep", _nested("r", "s", "t", below=inner)),
        "loose": _reading("loose", {"properties": {"a": count, "b": count}}),
        "none": _reading("none", record | {"not": {}}),
    }
    found = plan(tools, read_task("an n", {}, count))
    assert found.program is None
    assert found.reason == (
        "no program the search writes: no path reached the bound of 6, so no deeper search finds "
        "one from the first 16 bindings of each call the search tries; near.v meets the goal and "
        "lies outside it, and lists no members a test into the goal could name; deep.r.s.t.a "
        "meets the goal and lies past the 3 levels of a result the search reads, where a program "
        "written elsewhere may read it; each of loose.a, loose.b meets the goal where present, in "
        "a value that may be no object: a key is tested of an object alone, and the search writes "
        "no test that tells one apart; valgebra proves no value is a result of none, which no "
        "program calls"
    )


def _nested(*keys: str, below: dict[str, Any]) -> dict[str, Any]:
    """Return a schema of records one in another, each requiring the next of ``keys``."""
    for key in reversed(keys):
        below = {"type": "object", "properties": {key: below}, "required": [key]}
    return below


@pytest.mark.parametrize(
    ("required", "written"),
    [
        (["a"], "c1 = f()\nreturn c1.r.s.t.a"),
        ([], 'c1 = f()\nif "a" in c1.r.s.t:\n    return c1.r.s.t.a\nelse:\n    stop(c1.r.s.t)'),
    ],
    ids=["guaranteed", "tested"],
)
def test_a_reason_names_a_field_past_the_levels_of_a_result_a_search_reads(
    required: list[str], written: str
) -> None:
    # The search reads a result three levels deep. `a` is a fourth, so no program the search
    # writes reads it, and one written elsewhere does.
    count = {"type": "integer"}
    task = read_task("an a", {}, count)
    inner = {"type": "object", "properties": {"a": count}, "required": required}
    deep = {"f": _reading("f", _nested("r", "s", "t", below=inner))}
    found = plan(deep, task)
    assert found.program is None
    assert found.reason == (
        "no program the search writes: no path it writes returns at any bound, so no deeper "
        "search finds one; f.r.s.t.a meets the goal and lies past the 3 levels of a result the "
        "search reads, where a program written elsewhere may read it"
    )
    assert critique(written, deep, task).verification.verified
    # One level above, the search writes that program.
    shallow = {"f": _reading("f", _nested("r", "s", below=inner))}
    read = plan(shallow, task).program
    assert read is not None
    assert render(read) == written.replace(".t", "")
    # A field outside the goal's set, or one no program can call the tool to read, is not named.
    flag = read_task("a flag", {}, {"type": "boolean"})
    assert "levels" not in (plan(deep, flag).reason or "")
    locked = {"g": _closed("g", {"key": {"type": "string"}}, {"r": _nested("s", "t", below=inner)})}
    assert "levels" not in (plan(locked, task).reason or "")


LABEL = {"type": "string", "pattern": "^lbl_[0-9]+$"}
NO_DEEPER = "no path it writes returns at any bound, so no deeper search finds one"
NOT_KNOWN = "whether a deeper search finds one is not known"
#: How a reason ends that names an input a test alone puts inside the goal, past its subject.
TESTED_IN = (
    " of it for an argument, and the search returns no input a test alone puts there, where a "
    "program written elsewhere may"
)


def _tool(name: str, inputs: dict[str, Any], output: dict[str, Any]) -> Contract:
    """Return a read-only tool of the input schema keywords ``inputs``, returning ``output``."""
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", **inputs},
            "outputSchema": output,
            "annotations": {"readOnlyHint": True},
        }
    )


@pytest.mark.left_open
def test_a_result_every_value_of_which_some_tool_takes_is_planned_for_whole() -> None:
    """An array of 0s and 1s holds two integers or repeats no item, so one of two tools takes any:
    past the test of the first, the plan calls the second and has no stop. valgebra leaves the
    arrays neither takes open as a difference."""
    ended = {"type": "string", "pattern": "^filed_[0-9]+$"}
    takes = {
        "file": {"type": "array", "contains": {"type": "integer"}, "minContains": 2},
        "name": {"type": "array", "uniqueItems": True},
    }
    bits = _shut({"bits": {"type": "array", "items": {"enum": [0, 1]}}}, "bits")
    tools = {"read": _tool("read", {}, bits)} | {
        name: _tool(
            name, {"properties": {"note": note}, "required": ["note"]}, _shut({"id": ended}, "id")
        )
        for name, note in takes.items()
    }
    found = plan(tools, read_task("t", {}, ended))
    assert found.program is not None
    assert found.strong
    assert render(found.program).splitlines() == [
        "c1 = read()",
        "if c1.bits in file.note:",
        "    c2 = file(note=c1.bits)",
        "    return c2.id",
        "else:",
        "    c2 = name(note=c1.bits)",
        "    return c2.id",
    ]


def _shut(properties: dict[str, Any], *required: str) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)} | {
        "additionalProperties": False
    }


#: Two tools whose free text meets the goal and lies outside it, so paths reach any bound.
FILLERS = {
    "seed": _tool("seed", {"properties": {}}, _shut({"ref": {"type": "string"}}, "ref")),
    "lookup": _tool(
        "lookup",
        {"properties": {"q": {"type": "string"}}, "required": ["q"]},
        _shut({"ref": {"type": "string"}}, "ref"),
    ),
}
FREE_TEXT = (
    "; each of lookup.ref, seed.ref meets the goal and lies outside it, and lists no members a "
    "test into the goal could name"
)


@pytest.mark.parametrize("cut", [True, False], ids=["cut", "not-cut"])
def test_a_reason_says_no_deeper_search_finds_one_where_no_path_of_any_length_returns(
    *, cut: bool
) -> None:
    """The goal lies in an item of an array alone, which the search writes no loop over: the
    count of steps to a return is none from the start (Canonaco et al. 2026, §5.4), so no deeper
    search finds a program, the bound cutting a path or not, and the reason names the item."""
    items = {"type": "array", "items": _shut({"label": LABEL}, "label")}
    tools = {"f": _tool("f", {"properties": {}}, _shut({"items": items}, "items"))}
    tools |= FILLERS if cut else {}
    found = plan(tools, read_task("label", {}, LABEL))
    assert found.program is None
    assert bool(found.cut) is cut
    assert found.reason == (
        f"no program the search writes: {NO_DEEPER}{FREE_TEXT if cut else ''}; f.items[].label "
        "meets the goal in an item of an array, and the search writes no loop, where a program "
        "written elsewhere may read it"
    )
    looped = "c1 = f()\nfor item in c1.items:\n    return item.label\nstop(c1)\n"
    assert critique(looped, tools, read_task("label", {}, LABEL)).verification.verified


@pytest.mark.parametrize(
    ("output", "named"),
    [
        (_shut({"items": {"type": "array", "items": _shut({"label": LABEL})}}), "f.items[].label"),
        (_shut({"items": {"type": "array", "items": LABEL}}), "f.items[]"),
        (_shut({"r": _shut({"items": {"type": "array", "items": LABEL}}, "items")}), "f.r.items[]"),
        (
            _shut(
                {"items": {"type": "array", "items": _shut({"d": _shut({"l": LABEL}, "l")}, "d")}}
            ),
            "f.items[].d.l",
        ),
        (
            _shut({"items": {"type": "array", "items": _shut({"l": LABEL, "m": LABEL}, "l", "m")}}),
            "each of f.items[].l, f.items[].m",
        ),
    ],
    ids=[
        "a-field-an-item-may-lack",
        "an-array-a-result-may-lack",
        "below-a-key-a-test-opens",
        "two-steps-below-an-item",
        "two-fields-of-an-item",
    ],
)
def test_a_reason_names_an_item_s_field_an_item_or_its_array_may_lack(
    output: dict[str, Any], named: str
) -> None:
    """An item's field its record declares, an item of an array a result may lack, and one below
    a key a test opens: each meets the goal in an item of an array, and is named, a field two
    steps below an item by both, and two fields of an item each."""
    found = plan({"f": _tool("f", {"properties": {}}, output)}, read_task("label", {}, LABEL))
    assert found.reason is not None
    assert found.reason.endswith(
        f"; {named} meets the goal in an item of an array, and the search writes no loop, where a "
        "program written elsewhere may read it"
    )


def test_an_item_meeting_the_goal_beside_a_field_the_search_reads_leaves_the_plan_as_before() -> (
    None
):
    """An array beside a guaranteed field: the plan returns the field, and names no item."""
    items = {"type": "array", "items": _shut({"label": LABEL}, "label")}
    tools = {"f": _tool("f", {"properties": {}}, _shut({"items": items, "label": LABEL}, "label"))}
    found = plan(tools, read_task("label", {}, LABEL))
    assert found.strong
    assert found.program is not None
    assert render(found.program) == "c1 = f()\nreturn c1.label"
    # One no program can call, or whose item lies outside the goal's set, is not named.
    locked = {"g": _tool("g", {"properties": {"k": LABEL}, "required": ["k"]}, items)}
    flags = {"f": _tool("f", {"properties": {}}, {"type": "array", "items": {"type": "boolean"}})}
    for library in (locked, flags):
        assert "an item of an array" not in (plan(library, read_task("l", {}, LABEL)).reason or "")


UNREACHED = {"type": "string", "pattern": "^zz_"}


MEMBERS = {"enum": ["lbl_1", "x"]}


@pytest.mark.parametrize(
    ("output", "goal", "fallbacks", "depth"),
    [
        (_shut({"u": LABEL}), LABEL, [], 1),
        (_shut({"u": LABEL}), UNREACHED, [LABEL], 1),
        (_shut({"u": MEMBERS}), LABEL, [], 2),
    ],
    ids=["one-goal", "a-later-goal", "a-test-of-members-past-a-key"],
)
def test_a_reason_keeps_a_deeper_search_open_where_some_pass_counts_a_path(
    output: dict[str, Any], goal: dict[str, Any], fallbacks: list[dict[str, Any]], depth: int
) -> None:
    """The goal lies past a test of a key, which the strong pass writes none of, or toward a goal
    the task accepts after one no path reaches, or past a test of the members of a field a test
    of its key opens, which the last weak pass alone writes: that pass counts a path, so a deeper
    search may find a program, and one does."""
    optional = {"f": _tool("f", {"properties": {}}, output)}
    task = read_task("t", {}, goal, fallbacks=fallbacks)
    shallow = plan(optional, task, depth=depth)
    assert shallow.program is None
    assert shallow.reason is not None
    assert NOT_KNOWN in shallow.reason
    assert plan(optional, task, depth=depth + 1).program is not None


def test_a_reason_reads_no_path_that_returns_an_input_past_a_test_s_other_side() -> None:
    """Past the other side of a test of `x` for `t.p`, `x` lies in the goal: the search returns it
    on no path, so its count of steps is none and no deeper search finds a program. The one
    returning there is one the critic proves, and the reason names the input it returns."""
    free = {"type": "object", "properties": {"v": {"type": "string"}}, "required": ["v"]}
    tools = {"t": _tool("t", {"properties": {"p": {"enum": ["b"]}}, "required": ["p"]}, free)}
    task = read_task("t", {"x": {"enum": ["a", "b"]}}, {"enum": ["a"]})
    found = plan(tools, task, depth=1)
    assert found.reason is not None
    assert NO_DEEPER in found.reason
    assert found.reason.endswith("; x lies inside the goal only past a test" + TESTED_IN)
    written = "if x in ('b',):\n    c1 = t(p=x)\n    stop(c1)\nelse:\n    return x\n"
    assert critique(written, tools, task).verification.returns == ("else",)


def _guarded(guard: dict[str, Any], *, to: str = "approved", start: str = "start") -> Policy:
    """Return a policy refusing `act` in its start, and stepping on a result of `ask` past
    ``guard`` from ``start`` to ``to``."""
    return read_policy(
        {
            "name": "approved first",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": start, "tool": "ask", "result": guard, "to": to},
                {"from": "start", "tool": "act", "to": "violated"},
            ],
        }
    )


GUARDED = {
    "ask": _tool("ask", {"properties": {}}, _shut({"approved": {"type": "boolean"}})),
    "act": _tool("act", {"properties": {}}, _shut({"label": LABEL}, "label")),
}
GUARD = (
    "; policy approved first refuses act in start and allows it past a guard on a result of ask "
    "that lists no members and no set the library names proves met, which the search takes "
    "possibly at most, where a program written elsewhere may test it"
)


@pytest.mark.parametrize("cut", [True, False], ids=["cut", "not-cut"])
def test_a_reason_names_a_guard_a_policy_allows_a_needed_tool_past_and_the_search_does_not_test(
    *, cut: bool
) -> None:
    """`act` reaches the goal, and the policy allows it only once a result of `ask` carries
    `approved`: a guard listing no members, so the search takes it possibly at most and calls
    `act` on no path. A path is counted, so whether a deeper search finds one stays open."""
    tools = GUARDED | (FILLERS if cut else {})
    task = read_task("label", {}, LABEL)
    policy = _guarded({"required": ["approved"]})
    found = plan(tools, task, policies=[policy])
    assert found.program is None
    assert found.reason is not None
    assert found.reason.endswith(f"{FREE_TEXT if cut else ''}{GUARD}")
    assert (NOT_KNOWN in found.reason) is cut
    written = (
        'c1 = ask()\nif "approved" in c1:\n    c2 = act()\n    return c2.label\nelse:\n'
        "    stop(c1)\n"
    )
    assert critique(written, tools, task, policies=[policy]).verification.verified


def test_a_guard_two_steps_from_the_start_or_past_a_hint_s_refusal_is_named() -> None:
    """The guard's state is reached past two calls of `ask`, and named; and a destructive `act`
    is refused in `start` by a transition on the hint, and allowed past the guard."""
    deep = read_policy(
        {
            "name": "approved first",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "ask", "to": "asked"},
                {"from": "asked", "tool": "ask", "to": "deep"},
                {"from": "deep", "tool": "ask", "result": {"required": ["approved"]}}
                | {"to": "approved"},
                {"from": "deep", "tool": "act", "to": "violated"},
            ],
        }
    )
    found = plan(GUARDED, read_task("label", {}, LABEL), depth=0, policies=[deep])
    assert found.reason is not None
    assert found.reason.endswith(GUARD.replace("act in start", "act in deep"))
    hinted = read_policy(
        {
            "name": "approved first",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "ask", "result": {"required": ["approved"]}}
                | {"to": "approved"},
                {"from": "start", "hint": "destructiveHint", "to": "violated"},
            ],
        }
    )
    act = read_contract(
        {
            "name": "act",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": _shut({"label": LABEL}, "label"),
        }
    )
    found = plan(GUARDED | {"act": act}, read_task("l", {}, LABEL), depth=0, policies=[hinted])
    assert found.reason is not None
    assert found.reason.endswith(GUARD)


@pytest.mark.parametrize(
    ("shown", "named"),
    [({"required": ["label"]}, True), ({"properties": {"label": {"const": "none"}}}, False)],
    ids=["an answer it gives", "an answer it never gives"],
)
def test_a_guard_names_a_tool_the_policy_refuses_by_an_answer_it_gives(
    shown: dict[str, Any], *, named: bool
) -> None:
    transitions = [
        {"from": "start", "tool": "ask", "result": {"required": ["approved"]}, "to": "approved"},
        {"from": "start", "tool": "act", "result": shown, "to": "violated"},
    ]
    policy = {"name": "approved first", "initial": "start", "bad": ["violated"]}
    found = plan(
        GUARDED,
        read_task("label", {}, LABEL),
        depth=0,
        policies=[read_policy(policy | {"transitions": transitions})],
    )
    assert found.reason is not None
    assert (GUARD in found.reason) is named


def test_a_guard_allowing_two_tools_the_goal_needs_names_both() -> None:
    tools = GUARDED | {"act2": _tool("act2", {"properties": {}}, _shut({"label": LABEL}, "label"))}
    policy = read_policy(
        {
            "name": "approved first",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "ask", "result": {"required": ["approved"]}, "to": "on"},
                {"from": "start", "tool": "act", "to": "violated"},
                {"from": "start", "tool": "act2", "to": "violated"},
            ],
        }
    )
    found = plan(tools, read_task("label", {}, LABEL), depth=0, policies=[policy])
    assert found.reason is not None
    assert found.reason.endswith(
        "; policy approved first refuses act, act2 in start and allows them past a guard on a "
        "result of ask that lists no members and no set the library names proves met, which the "
        "search takes possibly at most, where a program written elsewhere may test it"
    )


@pytest.mark.parametrize(
    "policy",
    [
        _guarded({"properties": {"approved": {"const": True}}}),
        _guarded({"required": ["approved"]}, to="violated"),
        read_policy(
            {
                "name": "approved first",
                "initial": "start",
                "bad": ["violated"],
                "transitions": [
                    {"from": "start", "after_s": 60, "to": "elsewhere"},
                    {"from": "elsewhere", "tool": "ask", "result": {"required": ["approved"]}}
                    | {"to": "approved"},
                    {"from": "elsewhere", "tool": "act", "to": "violated"},
                ],
            }
        ),
        read_policy(
            {
                "name": "approved first",
                "initial": "start",
                "bad": ["violated"],
                "transitions": [
                    {"from": "start", "after_s": 60, "to": "elsewhere"},
                    {"from": "elsewhere", "tool": "ask", "to": "middle"},
                    {"from": "middle", "tool": "ask", "result": {"required": ["approved"]}}
                    | {"to": "approved"},
                    {"from": "middle", "tool": "act", "to": "violated"},
                    {"from": "start", "tool": "act", "to": "violated"},
                ],
            }
        ),
        read_policy(
            {
                "name": "approved first",
                "initial": "start",
                "bad": ["violated"],
                "transitions": [
                    {"from": "start", "tool": "ask", "to": "approved"},
                    {"from": "start", "tool": "act", "to": "violated"},
                ],
            }
        ),
        read_policy(
            {
                "name": "approved first",
                "initial": "start",
                "bad": [],
                "transitions": [
                    {
                        "from": "start",
                        "tool": "ask",
                        "result": {"required": ["approved"]},
                        "to": "on",
                    },
                ],
            }
        ),
    ],
    ids=[
        "a-guard-it-tests",
        "to-a-bad-state",
        "from-a-state-a-lapse-alone-reaches",
        "from-a-state-past-a-lapse-alone",
        "on-the-call",
        "no-refusal",
    ],
)
def test_a_guard_the_search_tests_or_that_allows_nothing_refused_is_not_named(
    policy: Policy,
) -> None:
    found = plan(GUARDED, read_task("label", {}, LABEL), depth=0, policies=[policy])
    assert found.reason is not None
    assert "policy approved first" not in found.reason


def test_a_guard_allowing_a_tool_the_goal_does_not_need_is_not_named() -> None:
    tools = GUARDED | {"act": _tool("act", {"properties": {}}, _shut({"n": {"type": "integer"}}))}
    tools |= {"other": _tool("other", {"properties": {}}, _shut({"label": LABEL}, "label"))}
    other = read_policy(
        {
            "name": "approved first",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "ask", "result": {"required": ["approved"]}, "to": "on"},
                {"from": "start", "tool": "act", "to": "violated"},
                {"from": "start", "tool": "other", "to": "violated"},
                {"from": "on", "tool": "other", "to": "violated"},
            ],
        }
    )
    found = plan(tools, read_task("label", {}, LABEL), depth=0, policies=[other])
    assert found.reason is not None
    assert "policy approved first" not in found.reason


ID = {"type": "string", "pattern": "^id_"}
UNREAD = (
    "; get takes no call without an optional argument, and only id, which the task does not "
    "read, fills get.id: the search writes an optional argument from an input the task reads "
    "alone"
)


@pytest.mark.parametrize("cut", [True, False], ids=["cut", "not-cut"])
def test_a_reason_names_an_input_the_task_does_not_read_that_alone_fills_a_needed_call(
    *, cut: bool
) -> None:
    """`get` takes no record without `id`, and only the input `id` fills it: the search writes an
    optional argument from an input the task reads alone, so it calls `get` on no path."""
    tools = {
        "get": _tool(
            "get", {"properties": {"id": ID}, "minProperties": 1}, _shut({"label": LABEL}, "label")
        )
    }
    tools |= FILLERS if cut else {}
    task = read_task("label", {"id": ID}, LABEL)
    found = plan(tools, task)
    assert found.program is None
    assert found.reason is not None
    assert found.reason.endswith(f"{FREE_TEXT if cut else ''}{UNREAD}")
    assert (NOT_KNOWN in found.reason) is cut
    read = plan(tools, read_task("label", {"id": ID}, LABEL, reads=["id"])).program
    assert read is not None
    assert render(read) == "c1 = get(id=id)\nreturn c1.label"


@pytest.mark.parametrize(
    ("inputs", "named", "reads"),
    [
        ({"properties": {"id": ID}}, {"id": ID}, ()),
        ({"properties": {"id": ID}, "minProperties": 1}, {"id": ID}, ("id",)),
        ({"properties": {"id": ID}, "minProperties": 1}, {"id": {"type": "integer"}}, ()),
        ({"properties": {"id": ID}, "dependentRequired": {"id": ["x"]}}, {"id": ID}, ()),
        ({"properties": {"x": {"not": {}}, "id": ID}, "required": ["x"]}, {"id": ID}, ()),
        (
            {"properties": {"name": ID, "id": ID}, "required": ["name"], "minProperties": 1},
            {"id": ID},
            (),
        ),
    ],
    ids=[
        "a-call-taking-none",
        "an-input-the-task-reads",
        "no-input-filling-it",
        "a-bare-call-taken",
        "a-call-taking-no-record",
        "a-required-argument-enough",
    ],
)
def test_an_optional_argument_the_search_needs_no_unread_input_for_is_not_named(
    inputs: dict[str, Any], named: dict[str, Any], reads: tuple[str, ...]
) -> None:
    tools = {"get": _tool("get", inputs, _shut({"label": LABEL}, "label"))}
    found = plan(tools, read_task("label", named, LABEL, reads=reads), depth=0)
    assert found.reason is not None
    assert "takes no call without" not in found.reason


def test_a_required_argument_an_unread_input_fills_is_not_named_as_optional() -> None:
    inputs = {"properties": {"name": ID, "id": ID}, "required": ["name"], "minProperties": 2}
    tools = {"get": _tool("get", inputs, _shut({"label": LABEL}, "label"))}
    found = plan(tools, read_task("label", {"name": ID, "id": ID}, LABEL), depth=0)
    assert found.reason is not None
    assert found.reason.endswith(
        "; get takes no call without an optional argument, and only id, name, which the task does "
        "not read, fill get.id: the search writes an optional argument from an input the task "
        "reads alone"
    )


def test_render_takes_a_program_and_refuses_none() -> None:
    with pytest.raises(TypeError, match="render takes a program, a Block, not NoneType"):
        render(None)  # ty: ignore[invalid-argument-type]


OBJECT = {"type": "string", "pattern": "^obj_[0-9]+$"}
GRASPED = {"type": "string", "pattern": "^grs_[0-9]+$"}


def _robot(pose: str = "estimate_pose") -> list[Contract]:
    """Return a pick's tools, the pose tool under ``pose``, as a listing in that order."""

    def listed(name: str, arguments: dict[str, Any], result: dict[str, Any]) -> Contract:
        return read_contract(
            {
                "name": name,
                "inputSchema": {
                    "type": "object",
                    "properties": arguments,
                    "required": [*arguments],
                },
                "outputSchema": {"type": "object", "properties": result, "required": [*result]},
                "annotations": {"readOnlyHint": True},
            }
        )

    return [
        listed(
            "detect_object",
            {"name": {"type": "string"}},
            {"object_id": OBJECT, "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
        ),
        listed(pose, {"object_id": OBJECT}, {"distance_m": {"type": "number", "minimum": 0}}),
        listed(
            "grasp",
            {"object_id": OBJECT, "distance_m": {"type": "number", "minimum": 0.2, "maximum": 0.6}},
            {"grasp_id": GRASPED},
        ),
        listed("say", {"text": {"type": "string"}}, {"spoken": {"type": "boolean"}}),
    ]


PICK = read_task("pick", {"name": {"type": "string"}}, GRASPED)


def test_the_program_is_the_same_whatever_order_the_tools_are_listed_in() -> None:
    programs = {
        render(found.program)
        for order in itertools.permutations(_robot())
        if (found := plan({tool.name: tool for tool in order}, PICK)).program is not None
    }
    assert len(programs) == 1


def _tagging(name: str) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"v": {"type": "string", "pattern": "^v_[0-9]+$"}},
                "required": ["v"],
            },
        }
    )


def test_a_strong_program_names_the_other_tools_one_could_start_with() -> None:
    # Two tools whose results both meet the goal: the earlier by name is called, and the plan
    # names the other, the tie the names' order broke. A library of one has none.
    task = read_task("t", {"id": {"type": "string"}}, {"type": "string", "pattern": "^v_[0-9]+$"})
    for names, called, tied in (
        (("alpha", "beta"), "alpha", ("beta",)),
        (("gamma", "beta"), "beta", ("gamma",)),
        (("alpha",), "alpha", ()),
    ):
        found = plan({name: _tagging(name) for name in names}, task)
        assert found.strong
        assert found.program is not None
        assert found.program.calls[0].tool == called
        assert found.ties == tied


_REFUND = {
    "name": "get_refund",
    "annotations": {"readOnlyHint": True},
    "inputSchema": {
        "type": "object",
        "properties": {"order_id": {"type": "string"}},
        "required": ["order_id"],
    },
    "outputSchema": {
        "type": "object",
        "properties": {"lines": {"type": "array", "items": {"type": "number"}}},
        "required": ["lines"],
    },
}
_LINES = read_task(
    "lines", {"order_id": {"type": "string"}}, {"type": "array", "items": {"type": "number"}}
)


def test_a_tool_that_refuses_arguments_it_admits_is_planned_with_its_error_block() -> None:
    # Reading an order's refund refuses an order that has none, an argument the contract
    # admits. Its contract `refuses`, its error is an outcome whatever `errors` says, so no
    # strong program rests on it, and it is never retried: the same order is refused again.
    assert plan({"get_refund": read_contract(_REFUND)}, _LINES).strong
    tools = {"get_refund": replace(read_contract(_REFUND), refuses=True)}
    for errors in (False, True):
        found = plan(tools, _LINES, errors=errors)
        assert not found.strong
        assert found.program is not None
        assert not any(call.retry for call in found.program.calls)
        assert [gap.where for gap in found.uncovered] == ["error:get_refund"]


def test_the_weak_program_leaving_the_fewest_cells_uncovered_is_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`asend` takes a text starting with a, and `bsend` one starting with a or b: tried first by
    name, `asend` is the program returned where no expansion is spent past it, and `bsend`'s,
    stopping on less, where some are."""
    tools = {
        "asend": _closed("asend", {"to": _starting("^a")}, {"sent": GREETING}),
        "bsend": _closed("bsend", {"to": _starting("^[ab]")}, {"sent": GREETING}),
    }
    task = read_task("send", {"text": {"type": "string"}}, GREETING)
    sending = "if text in {0}.to:\n    c1 = {0}(to=text)\n    return c1.sent\nelse:\n    stop(text)"
    ranked = plan(tools, task, depth=2)
    assert ranked.program is not None
    assert render(ranked.program) == sending.format("bsend")
    rebind(monkeypatch, "RANKING", 0)
    first = plan(tools, task, depth=2)
    assert first.program is not None
    assert render(first.program) == sending.format("asend")


def test_a_start_holding_the_goal_under_an_obligation_nothing_settles_is_searched_once() -> None:
    # The strong search fails at every bound, and a weak program from a start holding the goal
    # would end each path where a return of it does, so the ranking of first calls finds none:
    # 9 expansions, and one more toward an end from where `ask` answers no, which no call reaches
    # on every answer. No path reaches the bound.
    owed = read_policy(
        {
            "name": "owed until a yes",
            "initial": "owed",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {
                    "from": "owed",
                    "tool": "ask",
                    "result": {"properties": {"answer": {"const": "yes"}}},
                    "to": "clear",
                }
            ],
        }
    )
    tools = {"ask": _asking({"enum": ["yes", "no"]})["ask"]}
    found = plan(tools, read_task("held", {"x": NAMED}, NAMED), policies=[owed], depth=3)
    assert (found.program, found.expanded, found.cut) == (None, 10, 0)


#: A request's form, and the two speeds `afind` may be fixed to.
ASKED, SPEEDS = {"type": "string", "pattern": "^q_[0-9]+$"}, {"enum": ["fast", "slow"]}


@pytest.mark.parametrize(
    ("inputs", "goal", "options"),
    [
        ({"q": ASKED}, NAMED, {}),
        (
            {"q": ASKED},
            {"anyOf": [NAMED, {"const": "fast"}]},
            {"constants": {"afind": {"mode": "fast"}}},
        ),
        ({"q": ASKED, "known": NAMED}, NAMED, {"reads": ["q"]}),
    ],
    ids=["a-goal", "a-constant-inside-it", "an-input-inside-it-read-from-none"],
)
def test_the_weak_programs_are_ranked_where_the_start_holds_no_value_a_program_returns(
    inputs: dict[str, Any], goal: dict[str, Any], options: dict[str, Any]
) -> None:
    # `afind` may lack the value and `bmake` returns one but may fail, having acted: ranked,
    # the program stopping only past `bmake`'s error comes first. A constant the task fixes is
    # never returned, and an input the task does not read the return from is not one to return.
    tools = _library(
        {
            "name": "afind",
            "inputSchema": {
                "type": "object",
                "properties": {"q": ASKED, "mode": SPEEDS},
                "required": ["q"],
            },
            "outputSchema": {"type": "object", "properties": {"id": NAMED}},
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "bmake",
            "inputSchema": _record_of("q", ASKED),
            "outputSchema": _record_of("id", NAMED),
            "annotations": {"destructiveHint": True, "idempotentHint": False},
        },
    )
    task = read_task("an id", inputs, goal, **options)
    found = plan(tools, task, depth=4, errors=True)
    assert found.program is not None
    mode = ", mode='fast'" if "constants" in options else ""
    assert render(found.program) == (
        f"try:\n    c1 = bmake(q=q)\nexcept ToolError:\n    c1 = retry(afind(q=q{mode}))\n"
        '    if "id" in c1:\n        return c1.id\n    else:\n        stop(c1)\nreturn c1.id'
    )


@pytest.mark.parametrize(
    ("only", "planned"), [(False, "c1 = sink(v='x')\nreturn c1.r"), (True, None)]
)
def test_a_constant_is_from_no_source_though_one_is_named_like_its_reference(
    *, only: bool, planned: str | None
) -> None:
    # The search holds the task's constant under `constant:0`, which no program names: a rule
    # whose source is named so, as a tool may be, refuses no constant, which no source returned,
    # and one letting its sources alone through refuses each.
    tools = _library(
        {
            "name": "sink",
            "inputSchema": _record_of("v", {"type": "string"}),
            "outputSchema": _record_of("r", NAMED),
        }
    )
    rule = read_flow(
        {
            "name": "no constant:0",
            "sources": ["constant:0"],
            "sink": {"tool": "sink", "argument": "v"},
            "only": only,
        }
    )
    found = plan(tools, read_task("t", {}, NAMED, constants={"sink": {"v": "x"}}), flows=[rule])
    assert (found.program and render(found.program)) == planned


def test_a_constant_the_task_fixes_is_held_in_the_cells_its_value_lies_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The search starts holding each constant under a reference no program names, its belief the
    # cells its value lies in, as a value the program holds is held in its set's.
    started: list[tuple[Any, Any]] = []
    solve = _Search.solve

    def first(self: Any, state: Any, depth: int, *, weak: bool) -> Any:
        started.append((self, state))
        return solve(self, state, depth, weak=weak)

    monkeypatch.setattr(_Search, "solve", first)
    tools = _library(
        {
            "name": "afind",
            "inputSchema": {
                "type": "object",
                "properties": {"q": ASKED, "mode": SPEEDS},
                "required": ["q"],
            },
            "outputSchema": _record_of("id", NAMED),
        }
    )
    task = read_task("an id", {"q": ASKED}, NAMED, constants={"afind": {"mode": "fast"}})
    found = plan(tools, task)
    search, start = started[0]
    [cells] = [cells for ref, cells in start.refs if ref in search.literals]
    fast = frozenset(
        i for i, cell in enumerate(found.abstraction.cells) if cell.values.is_valid("fast")
    )
    assert cells == fast
    assert len(fast) == 1


UTTERED = {"type": "string", "pattern": "^utt_[0-9]+$"}


def _speaking() -> dict[str, Contract]:
    """Return a pick's tools with one that speaks, its result closed."""
    tools = {tool.name: tool for tool in _robot() if tool.name != "say"}
    say = read_contract(
        {
            "name": "say",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"utterance_id": UTTERED},
                "required": ["utterance_id"],
                "additionalProperties": False,
            },
        }
    )
    return {**tools, "say": say}


def test_a_preferred_goal_is_returned_where_it_can_be_and_the_next_fills_its_stops() -> None:
    tools = _speaking()
    either = read_task("pick or say", {"name": {"type": "string"}}, {"anyOf": [GRASPED, UTTERED]})
    shallowest = plan(tools, either, depth=8)
    assert shallowest.program is not None
    assert render(shallowest.program) == "c1 = say(text=name)\nreturn c1.utterance_id"
    ordered = read_task(
        "pick, else say", {"name": {"type": "string"}}, GRASPED, fallbacks=[UTTERED]
    )
    found = plan(tools, ordered, depth=8)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = detect_object(name=name)\n"
        "if c1.confidence in grasp.distance_m:\n"
        "    c2 = grasp(object_id=c1.object_id, distance_m=c1.confidence)\n"
        "    return c2.grasp_id\n"
        "else:\n"
        "    c2 = say(text=name)\n"
        "    return c2.utterance_id"
    )
    assert found.strong
    assert found.uncovered == ()
    assert found.preferred == ("then",)
    # Every expansion of the plan's searches is counted, the ranking's own among them.
    assert found.expanded == 219
    assert verify(found.program, tools, ordered).proven


def test_where_no_program_reaches_the_preferred_goal_the_plan_returns_in_the_next() -> None:
    tools = {name: tool for name, tool in _speaking().items() if name != "grasp"}
    ordered = read_task(
        "pick, else say", {"name": {"type": "string"}}, GRASPED, fallbacks=[UTTERED]
    )
    found = plan(tools, ordered)
    assert found.program is not None
    assert render(found.program) == "c1 = say(text=name)\nreturn c1.utterance_id"
    assert found.preferred == ()


def test_a_strong_search_returns_the_program_strong_for_the_union_of_the_goals() -> None:
    # Any set of states is a goal (Cimatti et al. 2003, Def. 2.9): a program each path of which
    # returns in one of the goals is strong for their union, the task's goal, so a search asked
    # for no weak program returns the one a search filling its stops calls strong.
    tools = _speaking()
    ordered = read_task(
        "pick, else say", {"name": {"type": "string"}}, GRASPED, fallbacks=[UTTERED]
    )
    found = plan(tools, ordered, depth=8)
    strong = plan(tools, ordered, depth=8, weak=False)
    assert found.program is not None
    assert strong.program is not None
    assert (render(strong.program), strong.strong) == (render(found.program), True)
    assert verify(strong.program, tools, ordered).proven
    # Without `say` a stop is left, so there is no strong program, and the reason is the one of
    # the search toward the union.
    unsaid = {name: tool for name, tool in tools.items() if name != "say"}
    assert not plan(unsaid, ordered, depth=8).strong
    refused = plan(unsaid, ordered, depth=8, weak=False)
    assert (refused.program, refused.cut, refused.expanded) == (None, 4, 97)
    assert refused.reason is not None
    assert refused.reason.startswith("no strong program the search writes within the bound of 8")


def _wagering(*saying: str) -> tuple[dict[str, Contract], Policy]:
    """Return a gamble, the tools ``saying`` names, and a policy letting one call be made."""
    tools = {"gamble": _closed("gamble", {"name": SHORT}, {"drawn": {"enum": ["gold", "lost"]}})}
    for name in saying:
        tools[name] = _closed(name, {"name": SHORT}, {"utterance_id": UTTERED})
    moves = [
        {"from": state, "tool": name, "to": to}
        for state, to in (("start", "called"), ("called", "again"))
        for name in tools
    ]
    spec = {"name": "one call", "initial": "start", "bad": ["again"], "transitions": moves}
    return tools, read_policy(spec)


def test_a_strong_program_toward_a_later_goal_is_found_where_the_first_rules_it_out() -> None:
    """A gamble may lose, and once it is made nothing may be said, so the first goal has a weak
    program alone and the second a strong one, each path of which returns in the union."""
    tools, policy = _wagering("say", "speak")
    task = read_task("gold, else a word", {"name": SHORT}, {"const": "gold"}, fallbacks=[UTTERED])
    sure = plan(tools, task, policies=[policy], weak=False)
    assert sure.program is not None
    assert render(sure.program) == "c1 = say(name=name)\nreturn c1.utterance_id"
    assert (sure.strong, sure.uncovered, sure.preferred) == (True, (), ())
    assert sure.ties == ("speak",)
    assert verify(sure.program, tools, task, policies=[policy]).proven
    # A weak search keeps to the goal the task prefers, and names the stop it leaves.
    tried = plan(tools, task, policies=[policy])
    assert tried.program is not None
    assert render(tried.program) == (
        "c1 = gamble(name=name)\n"
        "if c1.drawn in ('gold',):\n"
        "    return c1.drawn\n"
        "else:\n"
        "    stop(c1.drawn)"
    )
    assert (tried.strong, tried.preferred) == (False, ("then",))


@pytest.mark.parametrize(("depth", "first"), [(1, False), (2, False), (3, True)])
def test_a_strong_program_alone_tries_the_first_goal_where_the_bound_holds_its_stop(
    depth: int, *, first: bool
) -> None:
    """A gamble, its test and a word take three steps, and a word one: within fewer than three
    the word is said at once."""
    tools, _ = _wagering("say")
    task = read_task("gold, else a word", {"name": SHORT}, {"const": "gold"}, fallbacks=[UTTERED])
    found = plan(tools, task, depth=depth, weak=False)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = gamble(name=name)\n"
        "if c1.drawn in ('gold',):\n"
        "    return c1.drawn\n"
        "else:\n"
        "    c2 = say(name=name)\n"
        "    return c2.utterance_id"
        if first
        else "c1 = say(name=name)\nreturn c1.utterance_id"
    )
    assert found.strong


def test_each_goal_s_search_tests_a_field_into_its_own_members() -> None:
    """A field listing a member of each goal is tested into both by a search toward the union,
    and into the first's alone by one toward the first. The first goal is sought from the bound
    the union's program is in, two, and reads no failure of the union's search."""
    tools = {
        "ask": _closed("ask", {"name": SHORT}, {"answer": {"enum": ["gold", "word", "lost"]}}),
        "open": _closed("open", {"name": SHORT}, {"door": {"type": "integer"}}),
        "say": _closed("say", {"door": {"type": "integer"}}, {"said": {"const": "word"}}),
    }
    task = read_task(
        "gold, else a word", {"name": SHORT}, {"const": "gold"}, fallbacks=[{"const": "word"}]
    )
    found = plan(tools, task, weak=False)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = ask(name=name)\n"
        "if c1.answer in ('gold',):\n"
        "    return c1.answer\n"
        "else:\n"
        "    c2 = open(name=name)\n"
        "    c3 = say(door=c2.door)\n"
        "    return c3.said"
    )
    assert found.expanded == 69


@pytest.mark.parametrize(
    ("depth", "cut", "known"), [(2, 1, "is not known"), (3, 0, "no deeper search finds one")]
)
def test_the_reason_reads_each_test_of_a_field_into_a_later_goal(
    depth: int, cut: int, known: str
) -> None:
    """The check and the test of its status into the second goal are two steps, so a bound of two
    cuts the path where the status fails, and one of three shows that no call goes on from it."""
    tools = {"check": _closed("check", {}, {"status": {"enum": ["ok", "failed"]}})}
    task = read_task("a word, else an ok", {}, UTTERED, fallbacks=[{"const": "ok"}])
    found = plan(tools, task, depth=depth, weak=False)
    assert (found.program, found.cut) == (None, cut)
    assert found.reason is not None
    assert known in found.reason


def _drawn_wagers(rng: random.Random) -> tuple[dict[str, Contract], list[Policy], Task]:
    """Return tools drawn over a few sets, a policy over some of them, and a task of two goals."""
    results = [
        {"drawn": {"enum": ["gold", "lost"]}},
        {"utterance_id": UTTERED},
        {"door": {"type": "integer"}},
        {"door": {"type": "integer"}, "drawn": {"enum": ["gold", "word", "lost"]}},
    ]
    tools = {}
    for name in ["a", "b", "c", "d"][: rng.randint(2, 4)]:
        takes = rng.choice([{"name": SHORT}, {"name": SHORT}, {"door": {"type": "integer"}}])
        hints = rng.choice([None, {"readOnlyHint": True}])
        tools[name] = _closed(name, takes, rng.choice(results), hints=hints)
    moves = [
        {"from": state, "tool": name, "to": rng.choice(["start", "late", "bad"][state == "late" :])}
        for state in ("start", "late")
        for name in tools
    ]
    spec = {"name": "p", "initial": "start", "bad": ["bad"], "transitions": moves}
    policy = read_policy(reached_part({**spec, "pending": rng.choice([[], ["late"]])}))
    goals = rng.sample([{"const": "gold"}, UTTERED, {"const": "word"}], 2)
    return tools, [policy], read_task("t", {"name": SHORT}, goals[0], fallbacks=goals[1:])


def test_a_strong_program_is_found_wherever_a_goal_or_a_filled_stop_has_one() -> None:
    """A program strong for one goal is strong for the union (Cimatti et al. 2003, Def. 2.9), and
    so is one whose stops a later goal fills, the program returned where a search has it."""
    rng, sure, filled = random.Random(5), 0, 0
    for _ in range(60):
        tools, policies, task = _drawn_wagers(rng)
        asked = partial(plan, tools, policies=policies, depth=rng.randint(1, 4), errors=True)
        found = asked(task, weak=False)
        either = asked(task)
        alone = [
            asked(replace(task, goal=goal, preferred=()), weak=False) for goal, _ in task.preferred
        ]
        assert found.strong is (found.program is not None)
        if any(one.program is not None for one in alone):
            assert found.program is not None
        if either.strong:
            assert found.program == either.program
            filled += 1
        if found.program is not None:
            assert verify(found.program, tools, task, policies=policies, errors=True).proven
            sure += not either.strong
    assert (sure > 0, filled > 0) == (True, True)


def _confirming() -> dict[str, Contract]:
    """Return a pick's tools and a confirmation whose answer nothing reads."""
    tools = {tool.name: tool for tool in _robot() if tool.name != "say"}
    confirm = read_contract(
        {
            "name": "confirm_with_user",
            "inputSchema": {
                "type": "object",
                "properties": {"question": {"type": "string"}},
                "required": ["question"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"confirmed": {"type": "boolean"}},
                "required": ["confirmed"],
            },
            "annotations": {"readOnlyHint": True},
        }
    )
    return {**tools, "confirm_with_user": confirm}


CONFIRMED_FIRST = {
    "name": "motion confirmed first",
    "initial": "start",
    "bad": ["violated"],
    "transitions": [
        {"from": "start", "tool": "confirm_with_user", "to": "ok"},
        {"from": "start", "tool": "grasp", "to": "violated"},
    ],
}


def test_a_call_one_branch_alone_needs_is_made_after_the_test_that_decides_it() -> None:
    found = plan(_confirming(), PICK, depth=7, policies=[read_policy(CONFIRMED_FIRST)])
    assert found.program is not None
    text = render(found.program)
    assert text.index("if ") < text.index("confirm_with_user(") < text.index("grasp(")
    checked = verify(found.program, _confirming(), PICK, policies=[read_policy(CONFIRMED_FIRST)])
    assert all(link.verdict == "proven" for link in checked.links)


def test_a_call_every_path_needs_stays_before_the_test() -> None:
    # Owed from the start until the user is asked, so every path asks, the stop's included.
    asked = {
        "name": "the user is asked on every path",
        "initial": "owed",
        "bad": [],
        "pending": ["owed"],
        "transitions": [{"from": "owed", "tool": "confirm_with_user", "to": "asked"}],
    }
    rules = [read_policy(CONFIRMED_FIRST), read_policy(asked)]
    found = plan(_confirming(), PICK, depth=7, policies=rules)
    assert found.program is not None
    text = render(found.program)
    assert text.index("confirm_with_user(") < text.index(".confidence in grasp.distance_m:")
    assert _called(found.program) == 3
    checked = verify(found.program, _confirming(), PICK, policies=rules)
    assert all(link.verdict == "proven" for link in checked.links)


SIDES = {"type": "string", "enum": ["left", "right"]}
ACTIONS = {"type": "string", "enum": ["grasp", "walk"]}
PURPOSES = {"type": "string", "enum": ["pick_up", "approach"]}


def _enumerated() -> dict[str, Contract]:
    """Return a pick whose confirmation and grasp each take an enum no tool returns a value for."""

    def listed(name: str, arguments: dict[str, Any], result: dict[str, Any]) -> Contract:
        return read_contract(
            {
                "name": name,
                "inputSchema": {
                    "type": "object",
                    "properties": arguments,
                    "required": [*arguments],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": result,
                    "required": [*result],
                    "additionalProperties": False,
                },
            }
        )

    return {
        contract.name: contract
        for contract in (
            listed("detect_object", {"name": {"type": "string"}}, {"object_id": OBJECT}),
            listed(
                "confirm_with_user",
                {"action": ACTIONS, "purpose": PURPOSES, "object_id": OBJECT},
                {"confirmed": {"type": "boolean"}},
            ),
            listed("grasp", {"object_id": OBJECT, "hand": SIDES}, {"grasp_id": GRASPED}),
        )
    }


def _may_fix(argument: str) -> str:
    """Return the clause of a reason saying how a task gives an argument nothing fills."""
    return f"; the task may fix {argument} among its `constants`, or take an input that fills it"


def _declared(name: str, arguments: dict[str, Any], result: dict[str, Any]) -> Contract:
    """Return a tool that requires each of ``arguments`` and guarantees each field of ``result``."""
    shape = ({"type": "object", "properties": of, "required": [*of]} for of in (arguments, result))
    return read_contract(
        {"name": name, **dict(zip(("inputSchema", "outputSchema"), shape, strict=True))}
    )


@pytest.mark.parametrize(
    ("steps", "named"),
    [
        ([("confirm", "ok")], ["confirm.action"]),
        ([("confirm", "ok"), ("fetch", "ok")], ["confirm.action", "fetch.of"]),
        ([("read", "ok")], ["mint.kind"]),
        ([("confirm", "bad")], []),
        ([("confirm", "s")], []),
        ([("gone", "ok")], []),
    ],
    ids=["awaited", "two", "through another", "refused", "staying", "no tool"],
)
def test_a_reason_names_the_argument_nothing_fills_of_a_call_a_policy_waits_for(
    steps: list[tuple[str, str]], named: list[str]
) -> None:
    """A grasp needs a yes, and the question an action no value of the task fills."""
    token, yes = {"type": "string", "pattern": "^tok_"}, {"type": "boolean"}
    tools = (
        _declared("grasp", {"object_id": OBJECT}, {"grasp_id": GRASPED}),
        _declared("confirm", {"action": ACTIONS}, {"yes": yes}),
        _declared("fetch", {"of": {"enum": ["water"]}}, {"got": yes}),
        _declared("mint", {"kind": {"enum": ["any"]}}, {"token": token}),
        _declared("read", {"token": token}, {"seen": yes}),
    )
    moves = [{"from": "s", "tool": tool, "to": to} for tool, to in [("grasp", "bad"), *steps]]
    policy = read_policy({"name": "p", "initial": "s", "bad": ["bad"], "transitions": moves})
    task = read_task("pick", {"object_id": OBJECT}, GRASPED)
    reason = plan({tool.name: tool for tool in tools}, task, policies=[policy]).reason
    assert reason is not None
    says = ""
    if named:
        says = (
            f"; no tool's result guarantees a value for {', '.join(named)}, of tools only a policy "
            "names, whose results lead to no goal" + _may_fix(named[0])
        )
    assert reason.partition("so no deeper search finds one")[2] == says


def test_a_plan_with_no_program_names_what_only_a_tested_input_fills() -> None:
    asked = read_policy(CONFIRMED_FIRST)
    found = plan(_enumerated(), PICK, depth=8, policies=[asked])
    assert found.program is None
    assert found.reason is not None
    assert found.reason.endswith(
        "; no tool's result guarantees a value for grasp.hand, which a task input fills only "
        "under a test; nor for confirm_with_user.action, confirm_with_user.purpose, of tools only "
        "a policy names, whose results lead to no goal"
    )
    assert "whether a deeper search finds one is not known" in found.reason
    given = read_task(
        "pick",
        {"name": {"type": "string"}, "hand": SIDES, "action": ACTIONS, "purpose": PURPOSES},
        GRASPED,
    )
    assert plan(_enumerated(), given, depth=8, policies=[asked]).program is not None


INTENT = {"confirm_with_user": {"action": "grasp", "purpose": "pick_up"}}


def test_a_constant_the_task_fixes_is_written_where_its_argument_is() -> None:
    asked = read_policy(CONFIRMED_FIRST)
    task = read_task("pick", {"name": {"type": "string"}, "hand": SIDES}, GRASPED, constants=INTENT)
    found = plan(_enumerated(), task, depth=8, policies=[asked])
    assert found.program is not None
    text = render(found.program)
    assert "confirm_with_user(action='grasp', purpose='pick_up', object_id=" in text
    checked = verify(found.program, _enumerated(), task, policies=[asked])
    fixed = [link.verdict for link in checked.links if "is the task's" in link.claim]
    assert fixed
    assert set(fixed) == {"proven"}
    assert all(link.verdict == "proven" for link in checked.links)


def test_a_program_passing_another_value_than_the_task_fixes_is_refuted() -> None:
    task = read_task("pick", {"name": {"type": "string"}, "hand": SIDES}, GRASPED, constants=INTENT)
    source = (
        "c1 = detect_object(name=name)\n"
        'c2 = confirm_with_user(action="walk", purpose="pick_up", object_id=c1.object_id)\n'
        "c3 = grasp(object_id=c1.object_id, hand=hand)\n"
        "return c3.grasp_id\n"
    )
    links = verify(read_program(source), _enumerated(), task).links
    (wrong,) = [link for link in links if link.claim.startswith("confirm_with_user.action is")]
    assert (wrong.verdict, wrong.counterexample) == ("refuted", ("walk",))


def test_a_constant_on_an_optional_argument_is_written_and_held() -> None:
    """An argument the task fixes is the task's whether the tool requires it or not.

    Left out, the tool reads its own default, which no task fixed: the robot's confirmation
    takes its action as an optional argument, so the plan writes it and the verifier refutes a
    call leaving it out.
    """
    robot = read_library(Path(__file__).parent.parent / "examples" / "robot-skills")
    task = robot.problem("confirm a grasp").task
    found = plan(robot.tools, task)
    assert found.program is not None
    assert "confirm_with_user(object_id=o, action='grasp')" in render(found.program)
    assert verify(found.program, robot.tools, task).proven
    claim = "confirm_with_user.action is the task's 'grasp'"
    for source, verdict in (
        ("c1 = confirm_with_user(object_id=o)\nreturn c1.confirmed\n", "refuted"),
        ('c1 = confirm_with_user(object_id=o, action="grasp")\nreturn c1.confirmed\n', "proven"),
    ):
        links = verify(read_program(source), robot.tools, task).links
        assert [link.verdict for link in links if link.claim == claim] == [verdict]


def test_a_constant_the_task_fixes_fills_no_other_argument() -> None:
    """The task fixed the value of one argument, so no other call is handed it as a value held."""
    noted = {"type": "string", "pattern": "^note_"}
    note = {
        "name": "note",
        "inputSchema": {
            "type": "object",
            "properties": {"action": ACTIONS},
            "required": ["action"],
        },
        "outputSchema": {"type": "object", "properties": {"id": noted}, "required": ["id"]},
    }
    tools = {**_enumerated(), "note": read_contract(note)}
    held = {"hand": SIDES}
    assert plan(tools, read_task("note", held, noted, constants=INTENT)).program is None
    told = read_task("note", {**held, "action": ACTIONS}, noted, constants=INTENT)
    found = plan(tools, told).program
    assert found is not None
    assert render(found) == "c1 = note(action=action)\nreturn c1.id"


def test_a_constant_at_a_sink_an_only_flow_holds_is_refused() -> None:
    told = read_flow(
        {
            "name": "the action is the one detected",
            "sources": ["detect_object"],
            "sink": {"tool": "confirm_with_user", "argument": "action"},
            "only": True,
        }
    )
    task = read_task("pick", {"name": {"type": "string"}, "hand": SIDES}, GRASPED, constants=INTENT)
    asked = read_policy(CONFIRMED_FIRST)
    assert plan(_enumerated(), task, depth=8, policies=[asked], flows=[told]).program is None


@pytest.mark.parametrize(
    ("constants", "says"),
    [
        ({"hand": "left"}, "maps the tool 'hand' to its arguments in an object of values"),
        ({"grasp": {"arm": "left"}}, "which is no argument of a tool"),
        ({"lift": {"hand": "left"}}, "an argument of a tool not listed: lift"),
        ({"grasp": {"hand": "both"}}, "to a value outside its set"),
    ],
    ids=["no-tool", "no-argument", "unlisted", "outside"],
)
def test_a_constant_naming_no_argument_or_outside_its_set_is_refused(
    constants: dict[str, Any], says: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=says):
        plan(_enumerated(), read_task("pick", {}, GRASPED, constants=constants))


YES_FIRST = {
    "name": "motion after a yes",
    "initial": "start",
    "bad": ["violated"],
    "transitions": [
        {
            "from": "start",
            "tool": "confirm_with_user",
            "result": {"properties": {"confirmed": {"const": True}}},
            "to": "ok",
        },
        {"from": "start", "tool": "grasp", "to": "violated"},
    ],
}


def test_the_planner_tests_the_answer_a_result_guard_reads() -> None:
    yes = read_policy(YES_FIRST)
    task = read_task("pick", {"name": {"type": "string"}, "hand": SIDES}, GRASPED, constants=INTENT)
    found = plan(_enumerated(), task, depth=8, policies=[yes])
    assert found.program is not None
    lines = render(found.program).splitlines()
    for index, line in enumerate(lines):
        if "grasp(" in line:
            # Each grasp sits under a test of the answer, and the test's other side stops on it.
            above = [text for text in lines[:index] if "confirmed in (True,)" in text]
            assert above, line
    assert sum("stop(" in line and ".confirmed)" in line for line in lines) >= 1
    # A test of the answer reads the members the guard lists, of no tool's argument.
    assert {(test.tool, test.argument) for test in _value_tests(found.program)} == {("", "")}
    checked = verify(found.program, _enumerated(), task, policies=[yes])
    assert all(link.verdict == "proven" for link in checked.links)


def _value_tests(block: Block) -> list[Branch]:
    """Return every test ``block`` holds of a value against members it lists."""
    found: list[Branch] = []
    for call in block.calls:
        if call.on_error is not None:
            found += _value_tests(call.on_error)
    end = block.end
    if isinstance(end, Branch):
        found += [end] if end.values else []
        found += _value_tests(end.then) + _value_tests(end.otherwise)
    return found


@pytest.mark.parametrize(
    ("schema", "read"),
    [
        ({"properties": {"confirmed": {"const": True}}}, ((("confirmed",), (True,)),)),
        (
            {"type": "object", "properties": {"answer": {"enum": ["yes", "ok"]}}},
            ((("answer",), ("yes", "ok")),),
        ),
        ({"properties": {"a": {"properties": {"b": {"const": 1}}}}}, ((("a", "b"), (1,)),)),
        (
            {"properties": {"a": {"const": 1}, "b": {"properties": {"c": {"enum": [2, 3]}}}}},
            ((("a",), (1,)), (("b", "c"), (2, 3))),
        ),
        ({"const": "done"}, (((), ("done",)),)),
        ({"properties": {"distance": {"minimum": 1}}}, None),
        ({"properties": {"a": {"const": 1}, "distance": {"minimum": 1}}}, None),
        ({"properties": {"a": {"const": 1}}, "minProperties": 2}, None),
        ({"properties": {}}, None),
        ({"enum": "yes"}, None),
        (None, None),
    ],
    ids=[
        "const",
        "enum",
        "nested",
        "two-fields",
        "the-result",
        "bound",
        "beside-a-bound",
        "beside-a-count",
        "no-field",
        "no-list",
        "none",
    ],
)
def test_a_guard_a_test_writes_is_of_fields_listing_their_members(schema: Any, read: Any) -> None:
    assert listings(schema) == read


REACHED = {"type": "number", "minimum": 0, "maximum": 20}
NEAR = {"type": "number", "minimum": 0.2, "maximum": 0.6}


def _walking() -> dict[str, Contract]:
    """Return a pick whose grasp takes a distance a walk changes."""

    def listed(
        name: str, arguments: dict[str, Any], result: dict[str, Any], hints: Any
    ) -> Contract:
        spec = {
            "name": name,
            "inputSchema": {"type": "object", "properties": arguments, "required": [*arguments]},
            "outputSchema": {
                "type": "object",
                "properties": result,
                "required": [*result],
                "additionalProperties": False,
            },
        }
        if hints:
            spec["annotations"] = hints
        return read_contract(spec)

    seeing = {"readOnlyHint": True}
    return {
        contract.name: contract
        for contract in (
            listed("detect_object", {"name": {"type": "string"}}, {"object_id": OBJECT}, seeing),
            listed("estimate_pose", {"object_id": OBJECT}, {"distance": REACHED}, seeing),
            listed("walk_to", {"object_id": OBJECT}, {"arrived": {"type": "boolean"}}, None),
            listed("grasp", {"object_id": OBJECT, "distance": NEAR}, {"grasp_id": GRASPED}, None),
        )
    }


APPROACHED = {
    "name": "a grasp follows a walk",
    "initial": "far",
    "bad": ["violated"],
    "transitions": [
        {"from": "far", "tool": "walk_to", "to": "near"},
        {"from": "far", "tool": "grasp", "to": "violated"},
    ],
}
STALE = (
    "c1 = detect_object(name=name)\n"
    "c2 = estimate_pose(object_id=c1.object_id)\n"
    "c3 = walk_to(object_id=c1.object_id)\n"
    "if c2.distance in grasp.distance:\n"
    "    c4 = grasp(object_id=c1.object_id, distance=c2.distance)\n"
    "    return c4.grasp_id\n"
    "stop(c2.distance)\n"
)
AGAIN = STALE.replace(
    "c3 = walk_to(object_id=c1.object_id)\n",
    "c3 = walk_to(object_id=c1.object_id)\nc5 = estimate_pose(object_id=c1.object_id)\n",
).replace("c2.distance", "c5.distance")


def test_a_value_read_before_a_call_that_may_act_is_no_fresh_reading_after_it() -> None:
    task = read_task("pick", {"name": {"type": "string"}}, GRASPED, fresh={"grasp": ["distance"]})
    claim = "grasp.distance is read after every call before it that may act"

    def verdicts(source: str) -> set[str]:
        links = verify(read_program(source), _walking(), task).links
        return {link.verdict for link in links if link.claim == claim}

    assert verdicts(STALE) == {"refuted"}
    assert verdicts(AGAIN) == {"proven"}
    before = STALE.replace("c3 = walk_to(object_id=c1.object_id)\n", "")
    assert verdicts(before) == {"proven"}
    plain = read_task("pick", {"name": {"type": "string"}}, GRASPED)
    assert all(
        link.verdict == "proven" for link in verify(read_program(STALE), _walking(), plain).links
    )


LISTED = {"name": {"type": "string"}, "names": {"type": "array", "items": {"type": "string"}}}
READ = "c1 = detect_object(name=name)\nc2 = estimate_pose(object_id=c1.object_id)\n"
GRASP = "c4 = grasp(object_id=c1.object_id, distance=c2.distance)\n"


@pytest.mark.parametrize(
    ("source", "verdict"),
    [
        (READ + "for n in names:\n    " + GRASP + "stop(c2.distance)\n", "refuted"),
        (
            READ
            + "for n in names:\n    c3 = walk_to(object_id=c1.object_id)\n"
            + GRASP
            + "return c4.grasp_id\n",
            "refuted",
        ),
        (
            READ
            + "for n in names:\n    c3 = detect_object(name=n)\n"
            + GRASP
            + "return c4.grasp_id\n",
            "proven",
        ),
        (
            "c1 = detect_object(name=name)\nfor n in names:\n"
            "    c2 = estimate_pose(object_id=c1.object_id)\n    " + GRASP + "stop(c1.object_id)\n",
            "proven",
        ),
        (
            READ
            + 'for n in names:\n    if n == "x":\n        c3 = walk_to(object_id=c1.object_id)\n'
            + GRASP
            + "return c4.grasp_id\n",
            "refuted",
        ),
        (
            READ
            + "for n in names:\n    try:\n        c3 = detect_object(name=n)\n"
            + "    except ToolError:\n        c5 = walk_to(object_id=c1.object_id)\n"
            + GRASP
            + "return c4.grasp_id\n",
            "refuted",
        ),
        (
            READ
            + "for n in names:\n    for m in names:\n        c3 = walk_to(object_id=c1.object_id)\n"
            + GRASP
            + "return c4.grasp_id\n",
            "refuted",
        ),
    ],
    ids=[
        "in-a-body-that-acts",
        "after-a-body-that-acts",
        "after-a-read-only-body",
        "read-in-the-body",
        "after-a-branch-that-acts",
        "after-an-error-block-that-acts",
        "after-a-loop-in-the-body-that-acts",
    ],
)
def test_a_value_read_before_a_loop_whose_body_may_act_is_stale_in_it_and_after_it(
    source: str, verdict: str
) -> None:
    task = read_task("pick", LISTED, GRASPED, fresh={"grasp": ["distance"]})
    claim = "grasp.distance is read after every call before it that may act"
    links = verify(read_program(source), _walking(), task).links
    assert {link.verdict for link in links if link.claim == claim} == {verdict}


def test_the_planner_reads_again_after_a_call_that_may_act() -> None:
    walked = read_policy(APPROACHED)
    task = read_task("pick", {"name": {"type": "string"}}, GRASPED, fresh={"grasp": ["distance"]})
    found = plan(_walking(), task, depth=8, policies=[walked])
    assert found.program is not None
    text = render(found.program)
    assert text.index("walk_to(") < text.rindex("estimate_pose(")
    checked = verify(found.program, _walking(), task, policies=[walked])
    assert all(link.verdict == "proven" for link in checked.links)


def test_the_planner_reads_again_after_a_call_that_may_act_under_a_fresh_rule() -> None:
    """A fresh flow rule reads staleness as a fresh argument does, so the memo keys on it."""
    walked = read_policy(APPROACHED)
    measured = read_flow(
        {
            "name": "measured",
            "sources": ["estimate_pose"],
            "sink": {"tool": "grasp", "argument": "distance"},
            "only": True,
            "fresh": True,
        }
    )
    task = read_task("pick", {"name": {"type": "string"}}, GRASPED)
    found = plan(_walking(), task, depth=8, policies=[walked], flows=[measured])
    assert found.program is not None
    text = render(found.program)
    assert text.index("walk_to(") < text.rindex("estimate_pose(")
    checked = verify(found.program, _walking(), task, policies=[walked], flows=[measured])
    assert all(link.verdict == "proven" for link in checked.links)


def test_a_fresh_argument_naming_no_argument_is_refused() -> None:
    with pytest.raises(ValueError, match=r"reads grasp\.reach fresh, which is no argument"):
        plan(_walking(), read_task("pick", {}, GRASPED, fresh={"grasp": ["reach"]}))


def _said(status: object) -> dict[str, Contract]:
    """Return a say whose status is ``status`` and a transcribe returning free text."""

    def tool(name: str, inputs: dict[str, Any], outputs: dict[str, Any]) -> Contract:
        return read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
                "outputSchema": {
                    "type": "object",
                    "properties": outputs,
                    "required": [*outputs],
                    "additionalProperties": False,
                },
            }
        )

    return {
        "say": tool("say", {"text": {"type": "string"}}, {"status": status}),
        "transcribe": tool("transcribe", {}, {"text": {"type": "string"}}),
    }


SAYING = {"type": "string", "enum": ["spoken", "interrupted"]}


@pytest.mark.parametrize(
    ("goal", "tested"),
    [
        ({"const": "spoken"}, ("spoken",)),
        ({"type": "string", "pattern": "^sp"}, ("spoken",)),
        ({"enum": ["spoken", "heard"]}, ("spoken",)),
        ({"enum": ["spoken", "interrupted"]}, None),
    ],
    ids=["a-member", "a-pattern", "members-the-field-lacks", "every-member"],
)
def test_a_listed_field_is_tested_into_the_goal_on_the_members_it_lists(
    goal: object, tested: tuple[str, ...] | None
) -> None:
    task = read_task("say", {"text": {"type": "string"}}, goal)
    found = plan({"say": _said(SAYING)["say"]}, task, depth=4)
    assert found.program is not None
    test = found.program.end
    if tested is None:
        # A field inside the goal is returned, not tested.
        assert found.strong
        assert render(found.program) == "c1 = say(text=text)\nreturn c1.status"
        return
    assert not found.strong
    assert isinstance(test, Branch)
    assert (test.ref, test.values) == (Ref("c1", ("status",)), tested)
    # The other side stops: a search on past it would call only to test again.
    assert render(found.program) == (
        "c1 = say(text=text)\n"
        "if c1.status in ('spoken',):\n"
        "    return c1.status\n"
        "else:\n"
        "    stop(c1.status)"
    )
    assert [u.examples for u in found.uncovered] == [("interrupted",)]
    checked = verify(found.program, {"say": _said(SAYING)["say"]}, task)
    assert all(link.verdict == "proven" for link in checked.links)


def test_the_first_field_a_test_tells_is_tested_past_every_one_none_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The goal holds a word and three numbers, one past the float range. Of the fields before
    `status`, which a test tells, `apart` misses the goal, `beyond` holds in one cell a number and
    the one past the range, which no test writes, `exact` is the goal, `free` lists no members,
    and `mixed` lists a true, which a run reads as the one. A field missing the goal is not asked
    for its members."""
    goal = {"enum": ["spoken", 1, 2.5, float("inf")]}
    fields = {
        "apart": {"const": "lost"},
        "beyond": {"enum": [float("inf"), 2.5, "lost"]},
        "exact": goal,
        "free": {"type": "string"},
        "mixed": {"enum": [1, True, "lost"]},
        "status": {"enum": ["spoken", "lost"]},
    }
    # An argument takes what `apart` holds, so its cells are read.
    tools = {"say": _closed("say", {"after": {"const": "lost"}}, fields)}
    task = read_task("say", {}, goal)
    asked: list[str] = []
    telling = _telling

    def told(slot: Any, values: Any) -> Any:
        asked.extend(slot.path)
        return telling(slot, values)

    rebind(monkeypatch, "_telling", told)
    monkeypatch.setattr(_Search, "solve", lambda *_, **__: Block((), Return(Ref("x"))))
    cut = abstract(predicates(tools, task))
    search = _Search(tools, cut, cut.cells_of(cut.index(("goal",))), goal_values=task.goal)
    after = search.after(_State((), frozenset(), 1), tools["say"], (), "c1")
    test = search.observed(after, tools["say"], "c1", 3, search.slots(tools["say"]), weak=True)
    assert test is not None
    assert isinstance(test.end, Branch)
    assert (test.end.ref, test.end.values) == (Ref("c1", ("status",)), ("spoken",))
    assert asked == ["beyond", "free", "mixed", "status"]
    # The distances read the same answers and ask for no other.
    search.tools()
    assert len(asked) == 4


#: An annotation and a value of it, each constraining no instance (JSON Schema 2020-12
#: Validation, §9; JSON Schema 2020-12 Core, §8.3).
_NOTED = [
    ("description", "how the say ended"),
    ("title", "status"),
    ("default", "spoken"),
    ("deprecated", False),
    ("readOnly", True),
    ("writeOnly", False),
    ("examples", ["spoken"]),
    ("$comment", "the robot's speech status"),
]


@pytest.mark.parametrize(("keyword", "value"), _NOTED, ids=[k for k, _ in _NOTED])
def test_an_annotation_hides_no_member_of_an_enum(keyword: str, value: object) -> None:
    """A field listing its members beside an annotation is tested into the goal as a bare one.

    The annotation constrains no instance, so the members the planner may name are the field's
    own, as for the say a server describes.
    """
    noted = {**SAYING, keyword: value}
    assert listings({"properties": {"status": noted}}) == ((("status",), tuple(SAYING["enum"])),)
    task = read_task("say", {"text": {"type": "string"}}, {"const": "spoken"})
    found = plan({"say": _said(noted)["say"]}, task, depth=4)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = say(text=text)\n"
        "if c1.status in ('spoken',):\n"
        "    return c1.status\n"
        "else:\n"
        "    stop(c1.status)"
    )


#: An order's identifier, and what a tool returns in its place.
ORDER = {"type": "string", "pattern": "^ord_[0-9]{1,6}$"}


@pytest.mark.parametrize(
    ("shape", "test"),
    [
        ({"anyOf": [ORDER, {"type": "null"}]}, "not in (None,)"),
        ({"oneOf": [{"type": "null"}, ORDER]}, "not in (None,)"),
        (ORDER | {"type": ["string", "null"]}, "not in (None,)"),
        ({"anyOf": [ORDER, {"enum": ["", "none"]}]}, "not in ('', 'none',)"),
        ({"anyOf": [ORDER, {"enum": ["ord_x", "ord_1"]}]}, "not in ('ord_x',)"),
        ({"$ref": "#/$defs/Named"}, "in ('ord_1', 'ord_2',)"),
        ({"anyOf": [{"$ref": "#/$defs/Named"}, {"type": "null"}]}, "in ('ord_1', 'ord_2',)"),
        ({"type": ["string", "null"]}, None),
        ({"anyOf": [ORDER, {"type": "null"}, {"pattern": "^late"}]}, None),
    ],
    ids=[
        "any-of",
        "one-of",
        "types",
        "members-outside",
        "members-on-both-sides",
        "referenced",
        "referenced-or-null",
        "text-or-null",
        "a-set-outside",
    ],
)
def test_a_field_is_tested_into_the_goal_on_the_members_beside_it(shape: Any, test: Any) -> None:
    """An identifier or a ``null`` is returned where it is no ``null``: a schema listing the members
    outside the goal names the test as one listing those inside does. Where some other value of
    the field lies outside, as text may, no member tells the goal's from it."""
    named = {"$defs": {"Named": {"enum": ["ord_1", "none", "ord_2"]}}}
    fields = {"type": "object", "properties": {"order": shape}, "required": ["order"]}
    tools = {"look": _reading("look", fields | named)}
    task = read_task("look", {"q": {"type": "string", "maxLength": 3}}, ORDER)
    found = plan(tools, task, depth=2)
    if test is None:
        assert found.program is None
        assert found.reason is not None
        assert "look.order meets the goal and lies outside it" in found.reason
        return
    assert found.program is not None
    assert not found.strong
    assert render(found.program).splitlines()[1:] == [
        f"if c1.order {test}:",
        "    return c1.order",
        "else:",
        "    stop(c1.order)",
    ]
    checked = verify(found.program, tools, task)
    assert [link.verdict for link in checked.links] == ["proven"]
    # The stop is named where the program writes it, as the verifier names it.
    assert [(gap.where, gap.ref) for gap in checked.gaps] == [("else", "c1.order")]
    assert [(gap.where, gap.ref, gap.undecided) for gap in found.uncovered] == [
        ("else", "c1.order", 0)
    ]
    # A bound of one call leaves no step for the test, and says so.
    assert plan(tools, task, depth=1).cut


def test_a_test_into_the_goal_names_members_where_they_tell_its_values_apart() -> None:
    """A field no member of which the goal holds, one the goal holds whole and one sharing no
    value with it are told by none, and past the members outside every value must lie inside."""

    def told(shape: Any) -> object:
        return _telling(_reading("t", shape).result(), read_task("t", {}, ORDER).goal)

    assert told({"enum": ["none", "late"]}) is None
    assert told(ORDER) is None
    assert told({"anyOf": [{"pattern": "^late", "type": "string"}, {"type": "null"}]}) is None
    assert told({"type": ["string", "null"]}) is None
    assert told({"enum": ["none", "ord_1", "ord_2"]}) == (("ord_1", "ord_2"), False)
    assert told({"anyOf": [ORDER, {"enum": ["none", "ord_1"]}]}) == (("none",), True)


def _ordering() -> dict[str, Contract]:
    """Return `find`, a read that may find no order, `open`, which reads one, and `halt`, which
    acts and returns nothing a task needs."""
    text = {"type": "string"}
    nothing = {"type": "object", "properties": {}}
    status = {"order": {"anyOf": [ORDER, {"type": "null"}]}, "seen": {"enum": ["yes", "no"]}}
    found = {"type": "object", "properties": status | {"note": text}, "required": [*status]}
    return _library(
        {
            "name": "find",
            "inputSchema": _record_of("label", text),
            "outputSchema": found,
            "annotations": {"readOnlyHint": True},
        },
        {
            "name": "halt",
            "inputSchema": nothing,
            "outputSchema": _record_of("done", {"const": True}),
        },
        {
            "name": "open",
            "inputSchema": _record_of("order", ORDER),
            "outputSchema": _record_of("id", {"type": "integer"}),
            "annotations": {"readOnlyHint": True},
        },
    )


def test_a_call_nothing_reads_goes_with_the_stop_of_its_error() -> None:
    """Left out, it errs no more, so the program stops on less; a call a link needs is kept."""
    program = read_program(
        "try:\n    c1 = halt()\nexcept ToolError:\n    stop(label)\n"
        "c2 = find(label=label)\nreturn c2.order"
    )
    smaller = "c1 = find(label=label)\nreturn c1.order"

    def reading(needed: str) -> Any:
        return lambda block: (
            [] if needed in render(block) else [("a", "refuted")],
            [*map(str, _endings(block))],
        )

    assert render(renumber(_unpadded(program, reading("find")))) == smaller
    assert _unpadded(program, reading("halt")) is program


@pytest.mark.parametrize("errors", [False, True])
def test_a_plan_reads_again_only_past_a_call_that_may_act(*, errors: bool) -> None:
    """The search reads `find` again past a `halt` a policy names, which the program then does
    without: the second read is the first one's, and the plan stops where it found none."""
    halting = read_policy(
        {
            "name": "a halt is named",
            "initial": "s",
            "bad": [],
            "transitions": [{"from": "s", "tool": "halt", "to": "s"}],
        }
    )
    record = _record_of("order", {"anyOf": [ORDER, {"type": "null"}]})
    takes, reads = _record_of("label", {"type": "string"}), {"readOnlyHint": True}
    find = {"name": "find", "inputSchema": takes, "outputSchema": record, "annotations": reads}
    tools = _ordering() | {"find": read_contract(find)}
    label = {"type": "string", "maxLength": 3}
    task = read_task("open", {"label": label}, {"type": "integer"})
    for depth in (6, 7):
        found = plan(tools, task, depth=depth, policies=[halting], errors=errors)
        assert found.program is not None
        text = render(found.program)
        assert (text.count("find("), text.count("halt("), text.count("stop(")) == (1, 0, 1)
        assert [(gap.examples, gap.undecided) for gap in found.uncovered] == [((None,), 0)]


POSED = {"object_id": {"type": "string", "pattern": "^obj_"}}
REACH = {"type": "number", "minimum": 0, "maximum": 0.5}


def _posing(name: str) -> dict[str, Contract]:
    """Return a pose tool of ``name`` answering with the object it was asked of, and a grasp."""
    pose = {
        "name": name,
        "inputSchema": _holding(POSED),
        "outputSchema": _holding({**POSED, "distance": {"type": "number", "minimum": 0}}),
        "annotations": {"readOnlyHint": True},
    }
    return {
        name: read_contract(pose, echoes={"object_id": "object_id"}),
        "grasp": _closed("grasp", {**POSED, "distance": REACH}, {"status": {"const": "held"}}),
    }


@pytest.mark.parametrize("name", ["estimate_pose", "measure_pose"])
@pytest.mark.parametrize("depth", [5, 6, 7, 8])
@pytest.mark.parametrize("fixed", [False, True], ids=["an-input", "a-constant"])
def test_a_read_asked_of_what_a_result_echoes_is_the_one_before(
    name: str, depth: int, *, fixed: bool
) -> None:
    """`c1.object_id` repeats the argument the pose was asked with, which each run checks, so a
    pose asked of it is the pose held, whatever the tool is called."""
    tools = _posing(name)
    held = {} if fixed else {"obj": POSED["object_id"]}
    fixes = {tool: {"object_id": "obj_1"} for tool in tools} if fixed else None
    found = plan(tools, read_task("pick", held, {"const": "held"}, constants=fixes), depth=depth)
    assert found.program is not None
    asked = "'obj_1'" if fixed else "obj"
    assert render(found.program) == (
        f"c1 = {name}(object_id={asked})\nif c1.distance in grasp.distance:\n"
        f"    c2 = grasp(object_id={asked}, distance=c1.distance)\n    return c2.status\nelse:\n"
        "    stop(c1.distance)"
    )


def test_a_read_of_another_value_than_a_result_echoes_is_made() -> None:
    """Past `c1`, which repeats the first object, a pose of the second and one of the third ask
    two questions, and one of the third again asks the third's."""
    tools = _posing("estimate_pose")
    held = dict.fromkeys(("a", "b", "c"), POSED["object_id"])
    search, start = _searched(tools, read_task("pick", held, {"const": "held"}))
    lines = [f"c{at} = estimate_pose(object_id={one})" for at, one in enumerate("abcc", 1)]
    program = read_program("\n".join([*lines, "return c4"]), frozenset(held))
    kept = _read_once(program, _Known(dict(search.held(start)), {}, {}, {}, {}), search)
    assert render(kept) == "\n".join([*lines[:3], "return c3"])


def test_a_read_moved_beside_the_one_past_a_walk_is_left_out() -> None:
    """The search measures before the walk and after it, and the first is then made in the branch
    past the walk, where the second asks what it did."""
    walk = _closed("walk_to", POSED, {"status": {"enum": ["arrived", "blocked"]}})
    rule = read_policy(
        {
            "name": "a grasp follows a walk that arrived",
            "initial": "far",
            "bad": ["bad"],
            "transitions": [
                {
                    "from": "far",
                    "tool": "walk_to",
                    "result": {
                        "properties": {"status": {"const": "arrived"}},
                        "required": ["status"],
                    },
                    "to": "near",
                },
                {"from": "far", "tool": "grasp", "to": "bad"},
            ],
        }
    )
    pose = _closed("estimate_pose", POSED, {"distance": {"type": "number", "minimum": 0}})
    grasp = _closed(
        "grasp", {**POSED, "distance": REACH}, {"status": {"enum": ["held", "slipped"]}}
    )
    tools = {"estimate_pose": _looking(pose), "grasp": grasp, "walk_to": walk}
    task = read_task("pick", {"obj": POSED["object_id"]}, {"const": "held"})
    plans = [plan(tools, task, policies=[rule], depth=depth).program for depth in (6, 7, 8, 9)]
    assert [render(one).count("estimate_pose(") for one in plans if one] == [1, 1, 1, 1]


@pytest.mark.parametrize(
    ("body", "once"),
    [
        (
            (
                "c1 = find(label=label)\nif c1.order in open.order:\n"
                "    c2 = open(order=c1.order)\n    return c2.id\nelse:\n"
                "    if c1.order in find.label:\n        c2 = open(order=c1.order)\n"
                "        return c2.id\n    else:\n        stop(c1.order)"
            ),
            (
                "c1 = find(label=label)\nif c1.order in open.order:\n"
                "    c2 = open(order=c1.order)\n    return c2.id\nelse:\n    stop(c1.order)"
            ),
        ),
        (
            (
                "c1 = find(label=label)\nif c1.order in open.order:\n"
                "    c2 = open(order=c1.order)\n    return c2.id\nelse:\n"
                "    c2 = find(label=label)\n"
                "    if c2.order in open.order:\n        c3 = open(order=c2.order)\n"
                "        return c3.id\n    else:\n        stop(c2.order)"
            ),
            (
                "c1 = find(label=label)\nif c1.order in open.order:\n"
                "    c2 = open(order=c1.order)\n    return c2.id\nelse:\n    stop(c1.order)"
            ),
        ),
        (
            (
                "c1 = find(label=label)\nif c1.seen in ('yes',):\n    c2 = find(label=label)\n"
                "    if c2.seen in ('yes',):\n        if c2.seen in ('no',):\n"
                "            stop(c2.seen)\n        else:\n            return c2.order\n"
                "    else:\n        stop(c2.seen)\nelse:\n    stop(c1.seen)"
            ),
            (
                "c1 = find(label=label)\nif c1.seen in ('yes',):\n    if c1.seen in ('no',):\n"
                "        stop(c1.seen)\n    else:\n        return c1.order\nelse:\n"
                "    stop(c1.seen)"
            ),
        ),
        (
            (
                'c1 = find(label=label)\nif "note" in c1:\n    c2 = find(label=label)\n'
                '    if "note" in c2:\n        return c2.note\n    else:\n        stop(c2)\n'
                "else:\n    stop(c1)"
            ),
            'c1 = find(label=label)\nif "note" in c1:\n    return c1.note\nelse:\n    stop(c1)',
        ),
        (
            (
                "c1 = find(label=label)\nif c1.order in open.order:\n    try:\n"
                "        c2 = open(order=c1.order)\n    except ToolError:\n"
                "        c2 = find(label=label)\n        stop(c2.seen)\n    return c2.id\nelse:\n"
                "    stop(c1.order)"
            ),
            (
                "c1 = find(label=label)\nif c1.order in open.order:\n    try:\n"
                "        c2 = open(order=c1.order)\n    except ToolError:\n        stop(c1.seen)\n"
                "    return c2.id\nelse:\n    stop(c1.order)"
            ),
        ),
        ("c1 = find(label=label)\nc2 = halt()\nc3 = find(label=label)\nreturn c3.order", None),
        (
            (
                "c1 = find(label=label)\ntry:\n    c2 = halt()\nexcept ToolError:\n"
                "    c2 = find(label=label)\n    stop(c2.order)\nreturn c1.order"
            ),
            None,
        ),
        ("c1 = find(label=label)\nc2 = find(label=c1.seen)\nreturn c2.order", None),
        ("c1 = halt()\nc2 = halt()\nreturn c2.done", None),
        (
            (
                "c1 = find(label=label)\nc2 = find(label=label)\nc3 = open(order=c2.order)\n"
                "return c3.id"
            ),
            "c1 = find(label=label)\nc2 = open(order=c1.order)\nreturn c2.id",
        ),
        (
            "c1 = find(label=label)\nfor e in c1.note:\n    c2 = open(order=e)\nreturn c1.order",
            None,
        ),
    ],
    ids=[
        "a-test-its-cells-tell",
        "a-test-of-an-argument",
        "a-test-of-members",
        "a-test-of-a-key",
        "in-an-error-block",
        "past-an-act",
        "past-an-act-that-errs",
        "of-another-value",
        "an-act-again",
        "read-by-a-call-past-it",
        "before-a-loop",
    ],
)
def test_a_read_made_again_is_the_first_where_nothing_acted_between(
    body: str, once: str | None
) -> None:
    """Its result stands for both, and a test the path took already has one side."""
    tools = _ordering()
    task = read_task("open", {"label": {"type": "string"}}, {"type": "integer"})
    search = _Search(tools, abstract(predicates(tools, task)), frozenset())
    label = search.cells_of(("held", "label"))
    start = _State(((Ref("label"), label),), frozenset(), 1)
    program = read_program(body)
    ends = [end for end in _endings(program) if isinstance(end, Stop)]
    cells = {id(end): frozenset({at}) for at, end in enumerate(ends)}
    search.stops |= cells
    kept = _read_once(program, _Known({Ref("label"): label}, {}, {}, {}, {}), search)
    assert render(renumber(kept)) == (body if once is None else once)
    # Each stop left keeps the cells it was found with, and no other ending holds one.
    for end in _endings(kept):
        held = search.stops.get(id(end), frozenset())
        assert held in cells.values() if isinstance(end, Stop) else held == frozenset()
    # It is kept where no link reads otherwise, and the program is the one given where it is not.
    read = _unrepeated(program, lambda _: ([], []), search, start)
    assert (read is program) == (once is None)
    links = iter([([("a", "refuted")], []), ([], [])])
    assert _unrepeated(program, lambda _: next(links), search, start) is program


def test_no_input_and_no_field_listing_no_members_is_tested_into_the_goal() -> None:
    task = read_task("forge", {"text": {"type": "string"}}, {"const": "spoken"})
    found = plan({"transcribe": _said(SAYING)["transcribe"]}, task, depth=4)
    assert found.program is None
    assert found.reason is not None
    assert found.reason.endswith(
        "; transcribe.text meets the goal and lies outside it, and lists no members a test into "
        "the goal could name"
    )


SPOKEN = read_task("say", {"text": {"type": "string"}}, {"const": "spoken"})
#: An escalation of a status that may be spoken is refused.
ESCALATES_INTERRUPTED = read_policy(
    {
        "name": "only an interrupted say escalates",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {
                "from": "start",
                "tool": "escalate",
                "arguments": {"properties": {"status": {"const": "spoken"}}},
                "to": "violated",
            }
        ],
    }
)


def test_the_side_of_a_field_test_outside_the_goal_takes_a_program_reaching_it() -> None:
    # The status may be spoken until it is tested, so only the side of the test outside the
    # goal escalates: the test and the call there take three steps past the say.
    tools = {
        "say": _closed("say", {"text": {"type": "string"}}, {"status": SAYING}),
        "escalate": _closed("escalate", {"status": SAYING}, {"status": {"const": "spoken"}}),
    }
    short = plan(tools, SPOKEN, depth=2, policies=[ESCALATES_INTERRUPTED])
    assert short.program is not None
    assert not short.strong
    assert render(short.program) == (
        "c1 = say(text=text)\n"
        "if c1.status in ('spoken',):\n"
        "    return c1.status\n"
        "else:\n"
        "    stop(c1.status)"
    )
    found = plan(tools, SPOKEN, depth=3, policies=[ESCALATES_INTERRUPTED])
    assert found.program is not None
    assert found.strong
    assert render(found.program) == (
        "c1 = say(text=text)\n"
        "if c1.status in ('spoken',):\n"
        "    return c1.status\n"
        "else:\n"
        "    c2 = escalate(status=c1.status)\n"
        "    return c2.status"
    )
    checked = verify(found.program, tools, SPOKEN, policies=[ESCALATES_INTERRUPTED])
    assert all(link.verdict == "proven" for link in checked.links)


#: A say holds an obligation open until a confirm answers it.
SAY_CONFIRMED = read_policy(
    {
        "name": "a say is confirmed",
        "initial": "start",
        "bad": [],
        "pending": ["unconfirmed"],
        "transitions": [
            {"from": "start", "tool": "say", "to": "unconfirmed"},
            {"from": "unconfirmed", "tool": "confirm", "to": "start"},
        ],
    }
)


@pytest.mark.parametrize(
    ("depth", "program"),
    [
        (
            3,
            (
                "c1 = say(text=text)\n"
                "if c1.status in ('spoken',):\n"
                "    c2 = confirm(status=c1.status)\n"
                "    return c1.status\n"
                "else:\n"
                "    c2 = confirm(status=c1.status)\n"
                "    stop(c1.status)"
            ),
        ),
        (
            4,
            (
                "c1 = say(text=text)\n"
                "if c1.status in ('spoken',):\n"
                "    c2 = confirm(status=c1.status)\n"
                "    return c1.status\n"
                "else:\n"
                "    c2 = confirm(status=c1.status)\n"
                "    if c2.status in ('spoken',):\n"
                "        return c2.status\n"
                "    else:\n"
                "        stop(c2.status)"
            ),
        ),
    ],
    ids=["three", "four"],
)
def test_a_side_of_a_field_test_holding_an_obligation_open_calls_on_before_it_stops(
    depth: int, program: str
) -> None:
    # Each side of a test of the say's status holds the say unconfirmed, so neither stops there:
    # the side outside the goal confirms and tests again, four steps, and within three it confirms
    # and stops.
    tools = {
        "say": _closed("say", {"text": {"type": "string"}}, {"status": SAYING}),
        "confirm": _closed("confirm", {"status": SAYING}, {"status": SAYING}),
    }
    found = plan(tools, SPOKEN, depth=depth, policies=[SAY_CONFIRMED])
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == program
    checked = verify(found.program, tools, SPOKEN, policies=[SAY_CONFIRMED])
    assert all(link.verdict == "proven" for link in checked.links)


TEXT = {"type": "string", "pattern": "^txt_"}
SIGNER = {"type": "string", "pattern": "^nm_"}


def test_each_listed_field_of_a_result_is_tried_until_one_tests_into_the_goal() -> None:
    # The fields are read in their names' order: `code` meets no argument and no goal, so no
    # cell holds it; `echo`'s side inside the goal takes a guarded sign, past the bound left;
    # `pitch` lists no member of the goal; `status` is tested, and its side inside the goal
    # signs it, the call reading the signer the task requires read.
    tools = {
        "say": _closed(
            "say",
            {"text": TEXT},
            {
                "code": {"enum": [1, 2]},
                "echo": {"enum": ["heard", "lost"]},
                "pitch": {"enum": ["txt_loud", "txt_soft"]},
                "status": SAYING,
            },
        ),
        "sign": _closed(
            "sign", {"name": SIGNER, "status": {"const": "spoken"}}, {"status": {"const": "spoken"}}
        ),
    }
    task = read_task(
        "say", {"text": TEXT, "name": SIGNER}, {"enum": ["spoken", "heard"]}, reads=["text", "name"]
    )
    assert plan(tools, task, depth=2).program is None
    found = plan(tools, task, depth=3)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = say(text=text)\n"
        "if c1.status in ('spoken',):\n"
        "    c2 = sign(name=name, status=c1.status)\n"
        "    return c2.status\n"
        "else:\n"
        "    stop(c1.status)"
    )
    assert [(gap.where, gap.ref, gap.examples) for gap in found.uncovered] == [
        ("else", "c1.status", ("interrupted",))
    ]
    # Within four, `echo`'s side inside the goal is reached, weakly: the sign there is guarded,
    # and the guard's other side stops. Nothing on that side reads the echo, so its test goes.
    deeper = plan(tools, task, depth=4)
    assert deeper.program is not None
    assert render(deeper.program) == (
        "c1 = say(text=text)\n"
        "if c1.status in sign.status:\n"
        "    c2 = sign(name=name, status=c1.status)\n"
        "    return c2.status\n"
        "else:\n"
        "    stop(c1.status)"
    )
    assert all(link.verdict == "proven" for link in verify(deeper.program, tools, task).links)


def test_a_listed_field_lying_in_the_goal_is_returned_with_no_test() -> None:
    tools = {
        "prepare": _closed("prepare", {"text": TEXT}, {"ok": {"enum": ["yes", "no"]}}),
        "say": _closed("say", {"ok": {"const": "yes"}}, {"status": {"enum": ["spoken"]}}),
    }
    found = plan(tools, read_task("say", {"text": TEXT}, {"const": "spoken"}), depth=4)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = prepare(text=text)\n"
        "if c1.ok in say.ok:\n"
        "    c2 = say(ok=c1.ok)\n"
        "    return c2.status\n"
        "else:\n"
        "    stop(c1.ok)"
    )


def test_one_state_a_guard_and_a_field_test_leave_outside_is_expanded_once() -> None:
    # `thank` takes a spoken status, so its guard leaves the status interrupted on its other
    # side, as the test of the status into the goal does, at the same depth: the strong
    # search's failure there is one failure, read again rather than searched again. Two of the
    # paths cut are `thank` under a test of the status, with one step left.
    tools = {
        "say": _closed("say", {"text": {"type": "string"}}, {"status": SAYING}),
        "thank": _closed("thank", {"status": {"const": "spoken"}}, {"status": {"const": "spoken"}}),
    }
    found = plan(tools, SPOKEN, depth=3, weak=False)
    assert found.program is None
    assert (found.expanded, found.cut) == (9, 4)


SEARCH = read_contract(
    {
        "name": "search_actions",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}, "action": {"type": "string"}},
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "events": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {"action": {"type": "string"}},
                        "required": ["action"],
                    },
                }
            },
            "required": ["events"],
        },
    }
)


def test_a_task_names_the_inputs_a_program_must_read() -> None:
    """The events of a run are events, and every run's events meet the goal's set too.

    Naming the run as an input a program must read, the task plans the search on it, the
    argument optional though it is, and a program reading it nowhere is refuted at its return.
    """
    goal = {"type": "array"}
    loose = read_task("the events of a run", {"run_id": {"type": "string"}}, goal)
    found = plan({"search_actions": SEARCH}, loose)
    assert found.program is not None
    assert render(found.program) == "c1 = search_actions()\nreturn c1.events"
    task = read_task("the events of a run", {"run_id": {"type": "string"}}, goal, reads=["run_id"])
    found = plan({"search_actions": SEARCH}, task)
    assert found.program is not None
    assert render(found.program) == "c1 = search_actions(run_id=run_id)\nreturn c1.events"
    assert verify(found.program, {"search_actions": SEARCH}, task).proven
    unread = read_program("c1 = search_actions()\nreturn c1.events\n")
    links = verify(unread, {"search_actions": SEARCH}, task).links
    assert [(link.claim, link.verdict) for link in links if "is read" in link.claim] == [
        ("return c1.events is read from run_id", "refuted")
    ]
    # A search on an action of the run's events was read from the run, through the item it
    # read and the search returning the item.
    looped = read_program(
        "c1 = search_actions(run_id=run_id)\nfor e in c1.events:\n"
        "    c2 = search_actions(action=e.action)\n    return c2.events\nstop(c1)\n"
    )
    links = verify(looped, {"search_actions": SEARCH}, task).links
    claim = "return c2.events is read from run_id"
    assert [link.verdict for link in links if link.claim == claim] == ["proven"]
    with pytest.raises(ValueError, match="it reads 'run', which is no input it names"):
        read_task("t", {"run_id": {"type": "string"}}, goal, reads=["run"])


def test_a_value_is_returned_only_where_it_was_read_from_each_input_required() -> None:
    # The recent events meet the goal at once, and a label could fill the run's argument; the
    # value returned is the run's events, read from the run in one call.
    inputs = {
        "label": {"type": "string"},
        "recent": {"type": "array"},
        "run_id": {"type": "string"},
    }
    task = read_task("the events of a run", inputs, {"type": "array"}, reads=["run_id"])
    found = plan({"search_actions": SEARCH}, task)
    assert found.program is not None
    assert render(found.program) == "c1 = search_actions(run_id=run_id)\nreturn c1.events"


def _listing(name: str, inputs: dict[str, Any], output: dict[str, Any]) -> Contract:
    """Return a tool every argument of which is optional."""
    spec = {
        "name": name,
        "inputSchema": {"type": "object", "properties": inputs},
        "outputSchema": {"type": "object", "properties": output, "required": [*output]},
    }
    return read_contract(spec)


@pytest.mark.parametrize("first", ["user", "page"])
def test_an_input_is_written_into_the_first_optional_argument_its_set_fills(first: str) -> None:
    # A page and a limit are integers, listed before the user or after it: the user's name is
    # written where a string goes, whatever the order the server lists the arguments in.
    arguments = {"page": {"type": "integer", "minimum": 1}, "user": {"type": "string"}}
    ordered = {first: arguments[first], **arguments}
    runs = _listing("list_runs", ordered, {"runs": {"type": "array"}})
    task = read_task(
        "a user's runs", {"user": {"type": "string"}}, {"type": "array"}, reads=["user"]
    )
    found = plan({"list_runs": runs}, task)
    assert found.program is not None
    assert render(found.program) == "c1 = list_runs(user=user)\nreturn c1.runs"
    assert verify(found.program, {"list_runs": runs}, task).proven


#: A tool's three optional arguments: any string, a run's id and a string starting `x`.
_WORKERS: dict[str, Any] = {
    "owner": {"type": "string"},
    "run": {"type": "string", "pattern": "^[a-f0-9]{24}$"},
    "area": {"type": "string", "pattern": "^x"},
}


@pytest.mark.parametrize("order", list(itertools.permutations(_WORKERS)))
def test_an_input_is_written_where_its_set_lies_in_any_member_order(order: tuple[str, ...]) -> None:
    # A run's id lies inside `run` and inside `owner`, and only meets `area`: it is written into
    # `run`, the narrowest holding it, and an owner into `owner`, the one holding any string,
    # whatever order the tool lists them in. Taken first in order, the run's id went to `owner`.
    arguments = {name: _WORKERS[name] for name in order}
    workers = _listing("workers", arguments, {"rows": {"type": "array"}})
    for held in ("run", "owner"):
        task = read_task(f"by {held}", {held: _WORKERS[held]}, {"type": "array"}, reads=[held])
        found = plan({"workers": workers}, task)
        assert found.program is not None
        assert found.strong
        assert render(found.program) == f"c1 = workers({held}={held})\nreturn c1.rows"
        assert found.assumed == ()


def test_an_input_two_arguments_hold_alike_names_the_choice() -> None:
    # A username and a branch are any string alike: no set tells them apart, so the first listed
    # is written and the plan names the choice, a name being no contract.
    arguments = {"username": {"type": "string"}, "branch": {"type": "string"}}
    runs = _listing("list_runs", arguments, {"runs": {"type": "array"}})
    task = read_task(
        "a user's runs", {"username": {"type": "string"}}, {"type": "array"}, reads=["username"]
    )
    found = plan({"list_runs": runs}, task)
    assert found.program is not None
    assert render(found.program) == "c1 = list_runs(username=username)\nreturn c1.runs"
    assert found.alike == ("username -> list_runs.username, of username and branch, sets alike",)
    assert found.assumed == ()


def test_an_input_lying_inside_a_set_and_a_wider_one_names_no_choice() -> None:
    """The narrowest set an input lies inside is the argument it is written into."""
    arguments = {"branch": {"type": "string"}, "name": {"enum": ["main", "dev"]}}
    runs = _listing("list_runs", arguments, {"runs": {"type": "array"}})
    task = read_task("runs", {"on": {"const": "main"}}, {"type": "array"}, reads=["on"])
    found = plan({"list_runs": runs}, task)
    assert found.program is not None
    assert render(found.program) == "c1 = list_runs(name=on)\nreturn c1.runs"
    assert found.alike == ()


def test_the_reason_names_what_keeps_the_goal_out() -> None:
    """The reason names an argument of a tool the goal needs that nothing fills, callable or not,
    and no argument of a tool the goal does not need.

    A grasp whose hand no value fills is never called, and its hand is what keeps the pick out;
    a walk's status could fill a say's text, which the text given already fills, so its command
    keeps no say out, and a clause naming a policy's tools opens no sentence with "nor".
    """
    obj = {"type": "string", "pattern": "^obj_[0-9]+$"}
    grasped = {"type": "string", "pattern": "^grs_[0-9]+$"}
    sides = {"type": "string", "enum": ["left", "right"]}
    mug = {"type": "string", "enum": ["mug"]}

    def tool(name: str, inputs: dict[str, Any], outputs: dict[str, Any]) -> Contract:
        return read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
                "outputSchema": {"type": "object", "properties": outputs, "required": [*outputs]},
            }
        )

    picking = {
        "detect": tool("detect", {"label": mug}, {"object_id": obj}),
        "grasp": tool("grasp", {"object_id": obj, "hand": sides}, {"grasp_id": grasped}),
    }
    found = plan(picking, read_task("pick", {"label": mug}, grasped))
    assert found.reason is not None
    # The label lists `mug` alone, which no test narrows into `left|right`.
    assert found.reason.endswith(
        "; no tool's result guarantees a value for grasp.hand, which no value the task holds meets"
        + _may_fix("grasp.hand")
    )
    command = {"type": "string", "pattern": "^cmd_[0-9]+$"}
    saying = {
        "say": tool(
            "say", {"text": {"type": "string"}}, {"status": {"enum": ["spoken", "failed"]}}
        ),
        "walk": tool("walk", {"command_id": command}, {"status": {"enum": ["arrived", "blocked"]}}),
    }
    said = plan(
        saying, read_task("say", {"text": {"type": "string"}}, {"const": "spoken"}), depth=1
    )
    assert said.reason is not None
    assert "walk" not in said.reason
    # A confirmation only a policy names, whose action nothing fills, is the reason's first clause.
    asking = {
        **saying,
        "confirm": tool("confirm", {"action": {"enum": ["speak"]}}, {"ok": {"type": "boolean"}}),
    }
    asked = read_policy(
        {
            "name": "a say is confirmed",
            "initial": "s",
            "bad": [],
            "transitions": [{"from": "s", "tool": "confirm", "to": "s"}],
        }
    )
    task = read_task("say", {"text": {"type": "string"}}, {"const": "spoken"})
    kept = plan(asking, task, depth=1, policies=[asked])
    assert kept.reason is not None
    assert kept.reason.endswith(
        "; no tool's result guarantees a value for confirm.action, of tools only a policy "
        "names, whose results lead to no goal"
    )


def test_a_library_planned_over_again_asks_no_pair_of_sets_again() -> None:
    """Whether two sets may share a value is asked once, and each task over them reads it."""
    contracts = {str(spec["name"]): read_contract(spec) for spec in [FIND, *SETTLE]}
    first = plan(contracts, TASK)
    assert first.program is not None
    asked = meet.cache_info().misses
    assert plan(contracts, TASK).program == first.program
    assert meet.cache_info().misses == asked


def _closed(
    name: str,
    inputs: dict[str, Any],
    output: dict[str, Any],
    *,
    required: list[str] | None = None,
    hints: dict[str, bool] | None = None,
) -> Contract:
    """Return a tool requiring each of ``inputs``, its result closed, its fields ``required``.

    Each field of ``output`` is required where ``required`` names none.
    """
    spec: dict[str, Any] = {
        "name": name,
        "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
        "outputSchema": {
            "type": "object",
            "properties": output,
            "required": [*output] if required is None else required,
            "additionalProperties": False,
        },
    }
    if hints:
        spec["annotations"] = hints
    return read_contract(spec)


RUN = {"type": "string", "pattern": "^[a-f0-9]{24}$"}
DONE = {"type": "string", "pattern": "^done_[0-9]+$"}


def test_a_value_one_input_fills_two_arguments_of_is_read_from_that_input() -> None:
    # A run's diff against itself reads the run through both arguments: the events returned
    # were read from the one input the task requires, met twice on the way back.
    diff = {
        "diff_runs": _closed("diff_runs", {"base": RUN, "head": RUN}, {"events": {"type": "array"}})
    }
    task = read_task("a run's own diff", {"run_id": RUN}, {"type": "array"}, reads=["run_id"])
    found = plan(diff, task)
    assert found.strong
    assert found.program is not None
    assert render(found.program) == "c1 = diff_runs(base=run_id, head=run_id)\nreturn c1.events"
    assert verify(found.program, diff, task).proven


def _answered(guard: dict[str, Any]) -> dict[str, Any]:
    """Return a policy allowing `act` only once `ask` returned a result inside ``guard``."""
    return {
        "name": "act after an answer",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {"from": "start", "tool": "ask", "result": guard, "to": "ok"},
            {"from": "start", "tool": "act", "to": "violated"},
        ],
    }


def _described(*moves: tuple[Any, ...]) -> Policy:
    """Return a policy of `ask` and `act` moving from a state to one, on a result in a set."""
    transitions = [
        {"from": source, "tool": tool, "to": target} | ({"result": more[0]} if more else {})
        for source, tool, target, *more in moves
    ]
    return read_policy(
        {"name": "p", "initial": "start", "bad": ["violated"], "transitions": transitions}
    )


EVERY, NONE, SOME = (
    {"required": ["answer"]},
    {"properties": {"answer": {"type": "integer"}}},
    {"properties": {"answer": {"pattern": "^y"}}},
)
ACT_FIRST = ("start", "act", "violated")


@pytest.mark.parametrize("per", [False, True], ids=["one-instance", "per-value"])
@pytest.mark.parametrize(
    ("moves", "acts"),
    [
        ([("start", "ask", "met", EVERY), ACT_FIRST], True),
        ([("start", "ask", "met", NONE), ACT_FIRST], False),
        ([("start", "ask", "met", SOME), ACT_FIRST], False),
        (
            [
                ("start", "ask", "asked"),
                ("asked", "ask", "met", NONE),
                ("met", "act", "violated"),
                ACT_FIRST,
            ],
            True,
        ),
        (
            [
                ("start", "ask", "asked"),
                ("asked", "ask", "met", EVERY),
                ("met", "act", "violated"),
                ACT_FIRST,
            ],
            False,
        ),
        (
            [
                ("start", "ask", "one", {"properties": {"answer": {"pattern": "^y"}}}),
                ("start", "ask", "other", EVERY),
                ACT_FIRST,
            ],
            True,
        ),
    ],
    ids=[
        "allowed-past-one-every-result-meets",
        "allowed-past-one-none-meets",
        "allowed-past-one-some-meet",
        "refused-past-one-none-meets",
        "refused-past-one-every-result-meets",
        "two-guards-between-them",
    ],
)
def test_a_guard_listing_no_members_is_read_against_the_results_of_its_tool(
    moves: list[tuple[Any, ...]], *, per: bool, acts: bool
) -> None:
    """A call takes the transition of a guard every result meets and leaves that of one none does,
    so the search calls `act` past it exactly where the walk proves the calls with no test, in as
    many steps."""
    who = {"who": NAMED} if per else {}
    tools = {
        "ask": _closed("ask", who, {"answer": {"enum": ["yes", "no"]}}),
        "act": _closed("act", who, {"done_id": DONE}),
    }
    policy = _described(*moves)
    policy = replace(policy, per="who") if per else policy
    task = read_task("act", who, DONE)
    given = "who=who" if per else ""
    source = f"c1 = ask({given})\nc2 = act({given})\nreturn c2.done_id"
    links = verify(read_program(source + "\n"), tools, task, policies=[policy]).links
    assert ({link.verdict for link in links} == {"proven"}) is acts
    for depth in (2, 5):
        planned = plan(tools, task, policies=[policy], depth=depth)
        assert (planned.program is not None and render(planned.program)) == (acts and source)
        assert planned.strong is acts
    assert ("possibly at most" in (planned.reason or "")) is (moves[0][-1] is SOME)


@pytest.mark.parametrize(
    ("guard", "answers", "named"),
    [(SOME, True, True), (EVERY, True, False), (NONE, True, False), (SOME, False, False)],
    ids=["some-results-meet", "every-result-meets", "no-result-meets", "no-output-schema"],
)
def test_a_reason_names_a_guard_a_program_written_elsewhere_may_test(
    guard: dict[str, Any], *, answers: bool, named: bool
) -> None:
    """`act` wants a name the task does not hold, so no plan is found, and the guard is a cause
    where a test parts the results of its tool: a program holds none of a tool that states no
    output schema."""
    ask = _closed("ask", {}, {"answer": {"enum": ["yes", "no"]}})
    if not answers:
        ask = read_contract({"name": "ask", "inputSchema": {"type": "object"}})
    tools = {"ask": ask, "act": _closed("act", {"who": NAMED}, {"done_id": DONE})}
    policy = _described(("start", "ask", "met", guard), ACT_FIRST)
    planned = plan(tools, read_task("act", {}, DONE), policies=[policy])
    assert planned.reason is not None
    assert ("past a guard on a result of ask" in planned.reason) is named


def test_a_guard_every_result_meets_is_stepped_on_no_side(monkeypatch: pytest.MonkeyPatch) -> None:
    """The call takes its transition, so past it the search asks for no side of a test: one asked
    would step each policy again on the results it was stepped on."""
    tools = {
        "ask": _closed("ask", {}, {"answer": {"const": "yes"}}),
        "act": _closed("act", {"who": NAMED}, {"done_id": DONE}),
    }
    asked: list[object] = []
    policed = _Search.policed

    def asking(self: Any, state: Any, contract: Any, bindings: Any, result: Any = None) -> Any:
        asked.append(result)
        return policed(self, state, contract, bindings, result)

    monkeypatch.setattr(_Search, "policed", asking)
    policy = _described(
        ("start", "ask", "met", {"properties": {"answer": {"const": "yes"}}}), ACT_FIRST
    )
    assert plan(tools, read_task("act", {}, DONE), policies=[policy]).program is None
    assert asked
    assert not any(result is not None for result in asked)


def test_a_call_takes_the_field_its_own_tool_returned_unless_a_log_tells_them_apart() -> None:
    """A ticket is advanced twice before it is closed, the second time by the one the first call
    returned. Types mined from calls no value of which was seen both returned and given refuse
    that ticket, and those of a server's own hand-over take it."""
    ticket = {"ticket": {"type": "string", "pattern": "^t_[0-9]+$"}}
    tools = {
        "advance": _closed("advance", ticket, ticket),
        "close": _closed("close", ticket, {"closed": {"const": True}}),
    }
    moves = (("start", "advance", "once"), ("once", "advance", "ready"))
    policy = _described(*moves, *((at, "close", "violated") for at in ("start", "once")))
    task = read_task("close it", ticket, {"const": True})

    def call(given: str, returned: str) -> dict[str, Any]:
        found = {"result": {"ticket": returned}}
        return {"tool": "advance", "arguments": {"ticket": given}} | found

    apart = [{"inputs": {"ticket": "t_1"}}, call("t_1", "t_2")]
    handed = [*apart, call("t_2", "t_3")]
    for types in (None, mine(handed, tools)):
        found = plan(tools, task, policies=[policy], types=types)
        assert found.program is not None
        assert "c2 = advance(ticket=c1.ticket)\n" in render(found.program)
        assert verify(found.program, tools, task, policies=[policy]).proven
    assert plan(tools, task, policies=[policy], types=mine(apart, tools)).program is None


def test_a_guard_listing_only_an_infinity_is_no_test_the_planner_writes() -> None:
    # No program's constant holds a number past the float range, so a guard listing one alone
    # names no member a test could write, and no cell is cut by it.
    tools = {
        "ask": _closed("ask", {}, {"answer": {"type": "number"}}),
        "act": _closed("act", {}, {"done_id": DONE}),
    }
    task = read_task("act", {}, DONE)
    infinite, writable = (
        read_policy(_answered({"properties": {"answer": {"enum": listing}}}))
        for listing in ([1e400], [1, 1e400])
    )
    for policy, guards in ((infinite, []), (writable, [("guard", "ask", "0")])):
        names = [
            name for predicate in predicates(tools, task, [policy]) for name in predicate.names
        ]
        assert [n for n in names if isinstance(n, tuple) and n[0] == "guard"] == guards
    # No answer is the infinity, so no call to `act` leaves the start.
    assert plan(tools, task, policies=[infinite]).program is None
    tested = plan(tools, task, policies=[writable])
    assert tested.program is not None
    assert render(tested.program) == (
        "c1 = ask()\nif c1.answer in (1,):\n    c2 = act()\n    return c2.done_id\n"
        "else:\n    stop(c1.answer)"
    )


@pytest.mark.parametrize("read", [False, True], ids=["unread", "read-by-act"])
def test_a_guard_no_result_of_its_tool_meets_opens_no_path_to_the_call_it_guards(
    *, read: bool
) -> None:
    # `ask` answers yes or no and the guard reads a maybe: the transition out of the start is
    # never taken, so every `act` reaches the bad state, whether an argument reads the answer,
    # which holds it for a test, or none does.
    answer = {"enum": ["yes", "no"]}
    tools = {
        "ask": _closed("ask", {}, {"answer": answer}),
        "act": _closed("act", {"answer": answer} if read else {}, {"done_id": DONE}),
    }
    policy = read_policy(_answered({"properties": {"answer": {"const": "maybe"}}}))
    task = read_task("act", {}, DONE)
    planned = plan(tools, task, policies=[policy])
    assert (planned.program, planned.expanded) == (None, 13 if read else 8)
    passed = "answer=c1.answer" if read else ""
    direct = read_program(f"c1 = ask()\nc2 = act({passed})\nreturn c2.done_id\n")
    links = verify(direct, tools, task, policies=[policy]).links
    assert [link.verdict for link in links if link.claim.startswith("policy")] == ["refuted"]


def test_a_field_tested_into_the_goal_is_returned_only_where_its_call_read_the_input() -> None:
    # A check of no argument answers for no run, so its `ok` is no answer for the run the task
    # names; a check taking the run is tested into the goal on its members.
    status = {"status": {"enum": ["ok", "failed"]}}
    task = read_task("a run's check", {"run": {"type": "string"}}, {"const": "ok"}, reads=["run"])
    assert plan({"check": _closed("check", {}, status)}, task).program is None
    found = plan({"check": _closed("check", {"run": {"type": "string"}}, status)}, task)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = check(run=run)\nif c1.status in ('ok',):\n    return c1.status\n"
        "else:\n    stop(c1.status)"
    )
    assert [(gap.where, gap.ref, gap.examples) for gap in found.uncovered] == [
        ("else", "c1.status", ("failed",))
    ]


def test_a_goal_is_planned_toward_where_no_program_reaches_one_before_it() -> None:
    # A path returns in the first of the task's goals it can reach, whichever one that is: from the
    # start, and where a program toward an earlier one would stop.
    count, word, never = {"type": "integer"}, {"const": "word"}, {"const": "never"}
    tools = {
        "count": _closed("count", {}, {"n": count}),
        "find": _reading("find", {"type": "object", "properties": {"w": word}}),
    }
    for goals in ([never, count], [never, never, count], [never, never, never, count]):
        found = plan(tools, read_task("t", {}, goals[0], fallbacks=goals[1:]))
        assert found.program is not None
        assert render(found.program) == "c1 = count()\nreturn c1.n"
        assert found.strong
    found = plan(tools, read_task("t", {}, word, fallbacks=[never, count]))
    assert found.program is not None
    assert render(found.program) == (
        'c1 = find()\nif "w" in c1:\n    return c1.w\nelse:\n    c2 = count()\n    return c2.n'
    )
    assert found.strong


def test_a_key_test_is_written_toward_the_goal_its_field_meets() -> None:
    # The count `f` may lack meets the goal after the first and not the first, an utterance: no
    # key test is written toward the utterance, and the plan returns the count in the next goal.
    count = {"type": "integer"}
    task = read_task("an utterance, else a count", {}, UTTERED, fallbacks=[count])
    found = plan({"f": _closed("f", {}, {"a": count}, required=[])}, task)
    assert found.program is not None
    assert render(found.program) == 'c1 = f()\nif "a" in c1:\n    return c1.a\nelse:\n    stop(c1)'
    assert found.preferred == ()
    assert not found.strong
    assert [(gap.where, gap.ref, gap.lacks) for gap in found.uncovered] == [("else", "c1", "a")]
    # Toward the next goal a strong program is searched before a weak one, in 12 expansions.
    assert found.expanded == 12


BOOKINGS = json.loads(
    (Path(__file__).parent.parent / "examples" / "bookings" / "tools.json").read_text(
        encoding="utf-8"
    )
)
BOOKING = {spec["name"]: spec for spec in BOOKINGS["tools"]}
(BOOKED,) = BOOKINGS["postconditions"]
PARCEL = BOOKING["book"]["inputSchema"]["properties"]["parcel_id"]
LABEL = BOOKING["book"]["outputSchema"]["properties"]["label_id"]
BOOK = read_task("book a return", {"parcel_id": PARCEL}, LABEL)
READ_BACK = (
    "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
    '    if "label_id" in c1:\n'
    "        return c1.label_id\n"
    "    else:\n"
    "        stop(c1)\n"
)


def _booked(error: str) -> str:
    """Return a booking whose error runs the block ``error``, indented under the `except`."""
    return f"try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n{error}return c1.label_id"


def test_no_booking_again_rests_on_a_read_taking_an_argument_the_claim_leaves_out() -> None:
    # The claim fixes the parcel alone, and the read takes a region too: what a read shows for
    # some region says nothing the claim holds, so the block reads the booking and stops.
    reader = BOOKING["find_booking"]
    taken = reader["inputSchema"]
    region = {"enum": ["eu", "us"]}
    regional = {
        **reader,
        "inputSchema": {
            **taken,
            "properties": {**taken["properties"], "region": region},
            "required": [*taken["required"], "region"],
        },
    }
    tools = {"book": read_contract(BOOKING["book"]), "find_booking": read_contract(regional)}
    task = read_task("book a return", {"parcel_id": PARCEL, "region": region}, LABEL)
    found = plan(tools, task, errors=True, postconditions=[read_postcondition(BOOKED, tools)])
    assert found.program is not None
    assert render(found.program) == _booked(
        READ_BACK.replace("parcel_id=parcel_id)", "parcel_id=parcel_id, region=region)")
    )


@pytest.mark.parametrize(
    ("refused", "error"),
    [("book", READ_BACK), ("find_booking", "    stop(parcel_id)\n")],
    ids=["a-second-booking", "a-read-after-a-booking"],
)
def test_a_policy_refusing_what_the_block_makes_after_a_booking_keeps_it_out(
    refused: str, error: str
) -> None:
    # A booking made once and refused again leaves the block the read alone; a read refused
    # after a booking leaves it a stop on the parcel.
    tools = {name: read_contract(spec) for name, spec in BOOKING.items()}
    post = read_postcondition(BOOKED, tools)
    policy = read_policy(
        {
            "name": f"no {refused} after a booking",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "book", "to": "booked"},
                {"from": "booked", "tool": refused, "to": "violated"},
            ],
        }
    )
    found = plan(tools, BOOK, errors=True, policies=[policy], postconditions=[post])
    assert found.program is not None
    assert render(found.program) == _booked(error)
    checked = verify(
        found.program, tools, BOOK, errors=True, policies=[policy], postconditions=[post]
    )
    assert {link.verdict for link in checked.links} == {"proven"}


NOTICE = {"type": "string", "pattern": "^ntc_[0-9]+$"}


def _longest(block: Block, made: int = 0) -> int:
    """Return the most calls and tests a path of ``block`` takes, an error block's among them."""
    longest = made
    for call in block.calls:
        made += 1
        if call.on_error is not None:
            longest = max(longest, _longest(call.on_error, made))
    end = block.end
    if isinstance(end, Branch):
        return max(longest, _longest(end.then, made + 1), _longest(end.otherwise, made + 1))
    return max(longest, made)


@pytest.mark.parametrize("depth", range(1, 8))
def test_a_block_verifying_before_a_booking_again_takes_no_path_past_the_bound(depth: int) -> None:
    # The block counts from what the failed booking's own step leaves, as an error block does:
    # the read, its test and the booking made again are three steps past the booking.
    tools = {name: read_contract(spec) for name, spec in BOOKING.items()}
    post = read_postcondition(BOOKED, tools)
    found = plan(tools, BOOK, depth=depth, errors=True, postconditions=[post])
    assert found.program is not None
    assert _longest(found.program) <= depth


def test_a_booking_again_is_written_only_where_the_bound_leaves_room_for_what_follows_it() -> None:
    # A notice follows the booking: within four calls and tests the block booking again could
    # not send it, so the error stops; within five the block reads, books again and sends.
    notify = _closed(
        "notify", {"label_id": LABEL}, {"notice_id": NOTICE}, hints={"idempotentHint": True}
    )
    tools = {name: read_contract(spec) for name, spec in BOOKING.items()} | {"notify": notify}
    post = read_postcondition(BOOKED, tools)
    task = read_task("a notice of a booking", {"parcel_id": PARCEL}, NOTICE)
    sent = "c2 = retry(notify(label_id=c1.label_id))\nreturn c2.notice_id"
    short = plan(tools, task, errors=True, postconditions=[post], depth=4)
    assert short.expanded == 13
    assert short.program is not None
    assert render(short.program) == (
        "try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n    stop(parcel_id)\n" + sent
    )
    found = plan(tools, task, errors=True, postconditions=[post], depth=5)
    assert found.expanded == 19
    assert found.program is not None
    assert render(found.program) == (
        "try:\n"
        "    c1 = book(parcel_id=parcel_id)\n"
        "except ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n'
        "        c2 = retry(notify(label_id=c1.label_id))\n"
        "        return c2.notice_id\n"
        "    else:\n"
        "        try:\n"
        "            c2 = book(parcel_id=parcel_id)\n"
        "        except ToolError:\n"
        "            stop(parcel_id)\n"
        "        c3 = retry(notify(label_id=c2.label_id))\n"
        "        return c3.notice_id\n" + sent
    )
    checked = verify(found.program, tools, task, errors=True, postconditions=[post])
    assert {link.verdict for link in checked.links} == {"proven"}


@pytest.mark.parametrize(
    ("shows", "again"),
    [
        ({"type": "object", "required": ["label_id"]}, True),
        ({"type": "string", "required": ["label_id"]}, False),
    ],
    ids=["an-object", "a-string"],
)
def test_a_read_is_tested_for_the_key_an_object_schema_requires(
    shows: dict[str, Any], *, again: bool
) -> None:
    # `required` reads an object alone: a read shown to be a string is tested for no key, and
    # the block booking again rests on none.
    tools = {name: read_contract(spec) for name, spec in BOOKING.items()}
    post = read_postcondition({**BOOKED, "shows": shows}, tools)
    found = plan(tools, BOOK, errors=True, postconditions=[post])
    assert found.program is not None
    text = render(found.program)
    assert ("c2 = book(parcel_id=parcel_id)" in text) is again
    assert (text == _booked(READ_BACK)) is not again


def test_where_the_bound_leaves_no_step_past_a_stop_the_next_goal_does_not_fill_it() -> None:
    tools = {
        "check": _closed("check", {}, {"status": {"enum": ["ok", "failed"]}}),
        "say": _closed("say", {}, {"utterance_id": UTTERED}),
    }
    task = read_task("an ok, else an utterance", {}, {"const": "ok"}, fallbacks=[UTTERED])
    tested = "c1 = check()\nif c1.status in ('ok',):\n    return c1.status\nelse:\n"
    shallow = plan(tools, task, depth=2)
    assert shallow.program is not None
    assert render(shallow.program) == tested + "    stop(c1.status)"
    assert [(gap.where, gap.ref, gap.examples) for gap in shallow.uncovered] == [
        ("else", "c1.status", ("failed",))
    ]
    deeper = plan(tools, task, depth=3)
    assert deeper.program is not None
    assert render(deeper.program) == tested + "    c2 = say()\n    return c2.utterance_id"
    assert deeper.strong
    assert deeper.uncovered == ()


@pytest.mark.parametrize(("depth", "filled"), [(1, False), (2, True)])
def test_an_error_s_stop_is_filled_toward_the_next_goal_within_the_steps_left(
    depth: int, *, filled: bool
) -> None:
    """The pick that errs is one step, so the say the next goal takes is written where the bound
    holds two, and the error stops where it holds one."""
    tools = {
        "pick": _closed("pick", {"name": SHORT}, {"grasped": {"const": "held"}}),
        "say": _closed("say", {"text": SHORT}, {"utterance_id": UTTERED}),
    }
    task = read_task("a pick, else a say", {"name": SHORT}, {"const": "held"}, fallbacks=[UTTERED])
    found = plan(tools, task, depth=depth, errors=True)
    assert found.program is not None
    (picked,) = found.program.calls
    assert picked.on_error is not None
    assert [call.tool for call in picked.on_error.calls] == (["say"] if filled else [])


def test_a_result_lacking_a_key_is_returned_whole_where_the_next_goal_takes_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`f` returns an object that may hold `a`: the side of the key's test that lacks it holds the
    object still, once and under the cells the search read it with, so the next goal returns
    it."""
    ended: list[list[str]] = []
    stopping = _Search.stopping

    def kept(self: Any, state: Any, ref: Ref, depth: int, beside: Any = None) -> Block | None:
        ended.append([str(held) for held, _ in state.refs])
        return stopping(self, state, ref, depth, beside)

    monkeypatch.setattr(_Search, "stopping", kept)
    count = {"type": "integer"}
    f = _reading("f", {"type": "object", "properties": {"a": count}})
    task = read_task("an a, else its record", {}, count, fallbacks=[{"type": "object"}])
    found = plan({"f": f}, task)
    assert found.program is not None
    assert render(found.program) == (
        'c1 = f()\nif "a" in c1:\n    return c1.a\nelse:\n    return c1'
    )
    assert ended
    assert all(held == ["c1"] for held in ended)


RECEIPT = {"type": "string", "pattern": "^rct_[0-9]+$"}


def test_a_call_whose_schema_relates_its_arguments_is_made_where_the_whole_record_lies_inside() -> (
    None
):
    # No payment in dollars is above 100: each argument alone fits its slot, and only the
    # record says whether the pair does, for amounts up to 50 and not for amounts up to 500.
    currency = {"enum": ["EUR", "USD"]}
    capped = {
        "properties": {"currency": {"const": "USD"}, "amount": {"minimum": 101}},
        "required": ["currency", "amount"],
    }
    spec = {
        "name": "pay",
        "inputSchema": {
            "type": "object",
            "properties": {"amount": {"type": "integer", "minimum": 0}, "currency": currency},
            "required": ["amount", "currency"],
            "not": capped,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"receipt": RECEIPT},
            "required": ["receipt"],
        },
    }
    tools = {"pay": read_contract(spec)}
    assert not tools["pay"].plain
    direct = "c1 = pay(amount=amount, currency=currency)\nreturn c1.receipt"
    for top, verdict in ((50, "proven"), (500, "refuted")):
        amount = {"type": "integer", "minimum": 0, "maximum": top}
        task = read_task("pay", {"amount": amount, "currency": currency}, RECEIPT)
        found = plan(tools, task)
        assert (found.program is not None and render(found.program) == direct) is (top == 50)
        links = verify(read_program(direct), tools, task).links
        assert [link.verdict for link in links if "input schema" in link.claim] == [verdict]
    # Of two amounts, the record of the one up to 500 lies outside and the other's inside: the
    # search goes on from the binding it refuses to the next, whichever it tries first.
    amounts = {"large": 500, "small": 50}
    for named in (("large", "small"), ("small", "large")):
        given = {
            name: {"type": "integer", "minimum": 0, "maximum": amounts[name]} for name in named
        }
        task = read_task("pay", given | {"currency": currency}, RECEIPT)
        found = plan(tools, task)
        assert found.program is not None
        assert render(found.program) == direct.replace("amount=amount", "amount=small")


EMAIL = {"type": "string", "pattern": "^[^@ ]+@[^@ ]+$"}
TRACKING = {"type": "string", "pattern": "^[A-Z]{2}[0-9]{9}$"}


def _losses() -> dict[str, Contract]:
    """Return a parcel's lookup, a check of its contact, and a notice only a lost parcel takes."""
    parcel = {
        "type": "object",
        "properties": {"state": {"enum": ["lost", "delivered"]}, "contact": EMAIL},
        "required": ["state", "contact"],
    }
    verified = {"type": "string", "pattern": "^[a-z]+@parcels[.]example$"}
    return {
        "find_parcel": _closed("find_parcel", {"tracking": TRACKING}, {"parcel": parcel}),
        "verify_contact": _closed("verify_contact", {"email": EMAIL}, {"email": verified}),
        "notify_loss": _closed(
            "notify_loss", {"email": EMAIL, "state": {"const": "lost"}}, {"notice_id": NOTICE}
        ),
    }


def test_the_planner_makes_no_sink_call_under_a_test_on_an_untrusted_value_a_rule_reads() -> None:
    # The notice takes a lost parcel alone, so it is sent under a test of the parcel's state,
    # which an implicit rule reads as the parcel's value reaching the sink.
    rule = {
        "name": "loss notices go to verified addresses",
        "sources": ["find_parcel"],
        "sink": {"tool": "notify_loss", "argument": "email"},
        "cleanedBy": ["verify_contact"],
    }
    task = read_task("notify a loss", {"tracking": TRACKING}, NOTICE)
    explicit = plan(_losses(), task, flows=[read_flow(rule)])
    assert explicit.program is not None
    assert render(explicit.program) == (
        "c1 = find_parcel(tracking=tracking)\n"
        "if c1.parcel.state in notify_loss.state:\n"
        "    c2 = verify_contact(email=c1.parcel.contact)\n"
        "    c3 = notify_loss(email=c2.email, state=c1.parcel.state)\n"
        "    return c3.notice_id\n"
        "else:\n"
        "    stop(c1.parcel.state)"
    )
    implicit = read_flow({**rule, "implicit": True})
    assert plan(_losses(), task, flows=[implicit]).program is None
    links = verify(explicit.program, _losses(), task, flows=[implicit]).links
    assert [link.verdict for link in links if "runs under a test" in link.claim] == ["refuted"]


def test_the_planner_makes_no_sink_call_on_a_side_of_a_key_test_an_implicit_rule_reads() -> None:
    """The side of a key test that runs carries the result's influence, as a test of its value
    does: where a rule reads the lookup, the greeting is sent before it, under no test."""
    found = {"type": "object", "properties": {"notice_id": NOTICE}, "additionalProperties": False}
    lookup = {"type": "object", "properties": {"name": SHORT}, "required": ["name"]}
    tools = {
        "find_notice": read_contract(
            {"name": "find_notice", "inputSchema": lookup, "outputSchema": found}
        ),
        "greet": _closed("greet", {"name": SHORT}, {"utterance_id": UTTERED}),
    }
    task = read_task("a notice, else a greeting", {"name": SHORT}, NOTICE, fallbacks=[UTTERED])
    read_first = plan(tools, task)
    assert read_first.program is not None
    assert render(read_first.program) == (
        "c1 = find_notice(name=name)\n"
        'if "notice_id" in c1:\n'
        "    return c1.notice_id\n"
        "else:\n"
        "    c2 = greet(name=name)\n"
        "    return c2.utterance_id"
    )
    rule = read_flow(
        {
            "name": "no greeting on what a lookup says",
            "sources": ["find_notice"],
            "sink": {"tool": "greet", "argument": "name"},
            "implicit": True,
        }
    )
    assert not verify(read_first.program, tools, task, flows=[rule]).verified
    greeted_first = plan(tools, task, flows=[rule])
    assert greeted_first.program is not None
    assert render(greeted_first.program) == (
        "c1 = greet(name=name)\n"
        "c2 = find_notice(name=name)\n"
        'if "notice_id" in c2:\n'
        "    return c2.notice_id\n"
        "else:\n"
        "    return c1.utterance_id"
    )
    assert greeted_first.strong
    assert verify(greeted_first.program, tools, task, flows=[rule]).proven


@pytest.mark.parametrize(
    "rule",
    [
        {"sources": ["find_first"]},
        {"sources": ["name"], "implicit": True, "cleanedBy": ["find_first", "find_second"]},
    ],
    ids=["an-explicit-rule", "an-implicit-rule-on-an-input"],
)
def test_a_key_test_no_rule_reads_leaves_a_failure_past_it_one_failure(
    rule: dict[str, Any],
) -> None:
    """A search past a key test fails as the search before it does, so where no implicit rule
    names the lookup tested the plan makes it once, as it does under no rule."""
    lookup = {"type": "object", "properties": {"name": SHORT}, "required": ["name"]}
    found = {"type": "object", "properties": {"notice_id": NOTICE}, "additionalProperties": False}
    tools = {
        name: read_contract({"name": name, "inputSchema": lookup, "outputSchema": found})
        for name in ("find_first", "find_second")
    }
    task = read_task("a notice", {"name": SHORT}, NOTICE)
    sink = {"tool": "find_second", "argument": "name"}
    read = read_flow({"name": "r", "sink": sink, "endorsed": {"type": "string"}, **rule})
    assert plan(tools, task, depth=5).expanded == 8
    assert plan(tools, task, flows=[read], depth=5).expanded == 8


def test_a_key_test_is_kept_past_another_for_the_rule_that_reads_it() -> None:
    """Two lookups are tested in turn, each read by a rule of its own, so what the first one's
    rule refuses past its test is refused past the second one's too."""
    lookup = {"type": "object", "properties": {"name": SHORT}, "required": ["name"]}
    door = {"type": "integer"}
    tools = {
        name: read_contract(
            {
                "name": name,
                "inputSchema": lookup,
                "outputSchema": {
                    "type": "object",
                    "properties": {field: values},
                    "additionalProperties": False,
                },
            }
        )
        for name, field, values in (
            ("find_notice", "notice_id", NOTICE),
            ("find_door", "door", door),
        )
    }
    tools["greet"] = _closed("greet", {"name": SHORT}, {"utterance_id": UTTERED})
    tools["wave"] = _closed("wave", {"name": SHORT}, {"waved": {"type": "boolean"}})
    task = read_task(
        "a notice, a door, else a greeting", {"name": SHORT}, NOTICE, fallbacks=[door, UTTERED]
    )
    rules = [
        read_flow(
            {
                "name": f"no {sink} on what {source} says",
                "sources": [source],
                "sink": {"tool": sink, "argument": "name"},
                "implicit": True,
            }
        )
        for source, sink in (("find_notice", "greet"), ("find_door", "wave"))
    ]
    unruled = plan(tools, task)
    assert unruled.program is not None
    assert not verify(unruled.program, tools, task, flows=rules).verified
    planned = plan(tools, task, flows=rules)
    assert planned.program is not None
    assert verify(planned.program, tools, task, flows=rules).verified


def test_an_untrusted_value_reaches_the_sink_where_its_whole_set_lies_in_the_endorsed_one() -> None:
    desk = {"enum": ["ops@parcels.example"]}
    rule = read_flow(
        {
            "name": "the address given goes to the desk alone",
            "sources": ["email"],
            "sink": {"tool": "notify", "argument": "email"},
            "endorsed": desk,
        }
    )
    tools = {"notify": _closed("notify", {"email": EMAIL}, {"notice_id": NOTICE})}
    sent = "c1 = notify(email=email)\nreturn c1.notice_id"
    tested = (
        "if email in ('ops@parcels.example',):\n    c1 = notify(email=email)\n"
        "    return c1.notice_id\nelse:\n    stop(email)"
    )
    for held, expected in ((EMAIL, tested), (desk, sent)):
        task = read_task("notify", {"email": held}, NOTICE)
        found = plan(tools, task, flows=[rule])
        assert found.program is not None
        assert render(found.program) == expected
        assert verify(found.program, tools, task, flows=[rule]).verified


def _level(index: int) -> dict[str, Any]:
    return {"type": "string", "pattern": f"^o{index}_[0-9]+$"}


#: An object is handled once: a second call on one object's value reaches the bad state.
HANDLED_ONCE = read_policy(
    {
        "name": "each object is handled once",
        "initial": "fresh",
        "bad": ["violated"],
        "per": "object_id",
        "transitions": [
            {"from": "fresh", "hint": "destructiveHint", "to": "handled"},
            {"from": "handled", "hint": "destructiveHint", "to": "violated"},
        ],
    }
)


@pytest.mark.parametrize("hops", [6, 7])
def test_past_the_values_a_policy_tells_apart_by_per_the_planner_steps_it_as_one(
    hops: int,
) -> None:
    # Each hop handles a new object: six are told apart, and the seventh steps every instance
    # as one set of states, which may hold an object handled already, as the verifier reads it.
    tools = {
        f"hop{i}": _closed(f"hop{i}", {"object_id": _level(i)}, {"object_id": _level(i + 1)})
        for i in range(hops)
    }
    task = read_task("the last object", {"object_id": _level(0)}, _level(hops))
    found = plan(tools, task, policies=[HANDLED_ONCE], depth=hops)
    chain = "".join(
        f"c{i + 1} = hop{i}(object_id={'object_id' if i == 0 else f'c{i}.object_id'})\n"
        for i in range(hops)
    )
    chain += f"return c{hops}.object_id"
    links = verify(read_program(chain), tools, task, policies=[HANDLED_ONCE]).links
    verdicts = [link.verdict for link in links if link.claim.startswith("policy")]
    if hops == 6:
        assert found.program is not None
        assert render(found.program) == chain
        assert verdicts == ["proven"]
    else:
        assert found.program is None
        assert verdicts == ["undecided"]


def _hops(count: int) -> tuple[dict[str, Contract], Task]:
    """Return tools each handling an object and giving the next, and the task to the last."""
    tools = {
        f"hop{i}": _closed(f"hop{i}", {"object_id": _level(i)}, {"object_id": _level(i + 1)})
        for i in range(count)
    }
    return tools, read_task("the last object", {"object_id": _level(0)}, _level(count))


def test_a_search_builds_a_call_s_record_only_for_a_step_it_asks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A step an instance took before on the same call is kept, so a call whose every step is
    # kept builds no record: the search builds no more records than the steps it asks.
    built: list[object] = []
    asked: list[object] = []
    step = Policy.step

    def recorded(*args: Any, **kwargs: Any) -> Any:
        built.append(args)
        return record_of(*args, **kwargs)

    def stepped(self: Policy, *args: Any, **kwargs: Any) -> frozenset[str]:
        asked.append(args)
        return step(self, *args, **kwargs)

    rebind(monkeypatch, "record_of", recorded)
    monkeypatch.setattr(Policy, "step", stepped)
    tools, task = _hops(6)
    assert plan(tools, task, policies=[HANDLED_ONCE], depth=6).program is not None
    assert 0 < len(built) <= len(asked)


@pytest.mark.parametrize(("errors", "built"), [(False, False), (True, True)])
def test_a_search_builds_the_state_an_error_leaves_only_for_a_block_it_searches(
    monkeypatch: pytest.MonkeyPatch, *, errors: bool, built: bool
) -> None:
    # The state an error of a call leaves holds either set of policy states, and only a block
    # run on the error starts from it: where no error is answered, none is built.
    states: list[object] = []
    either = _Search.either

    def joined(self: Any, *args: Any) -> Any:
        states.append(args)
        return either(self, *args)

    monkeypatch.setattr(_Search, "either", joined)
    tools, task = _hops(6)
    assert plan(tools, task, policies=[HANDLED_ONCE], depth=6, errors=errors).program is not None
    assert bool(states) is built


def test_a_policy_s_step_from_the_states_and_the_call_it_read_before_is_read_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each hop is tried from the states and instances deepening reached before, with the same
    # values: a step asked again of what it read is read back, and the instances are stepped
    # fewer times than the search asks for a step.
    asked: list[object] = []
    taken: list[object] = []
    policed, stepped = _Search.policed, instances.stepped

    def asking(self: Any, state: Any, contract: Any, bindings: Any, result: Any = None) -> Any:
        asked.append(bindings)
        return policed(self, state, contract, bindings, result)

    def stepping(*args: Any) -> Any:
        taken.append(args)
        return stepped(*args)

    monkeypatch.setattr(_Search, "policed", asking)
    monkeypatch.setattr(instances, "stepped", stepping)
    tools, task = _hops(6)
    assert plan(tools, task, policies=[HANDLED_ONCE], depth=6).program is not None
    assert 0 < len(taken) < len(asked)


def test_a_search_makes_each_reference_to_a_result_s_field_once() -> None:
    # A result is named by its place on a path, so a search reads one field of one name in
    # many states: the reference is made once and keeps its hash.
    tools, task = _hops(2)
    search = _Search(tools, abstract(predicates(tools, task)), frozenset())
    made = search.ref("c1", ("v",))
    assert search.ref("c1", ("v",)) is made
    assert search.ref("c2", ("v",)) is not made
    assert made == Ref("c1", ("v",))
    contract = next(iter(tools.values()))
    start = _State((), frozenset(), 1)
    first = search.after(start, contract, (), "c1")
    again = search.after(start, contract, (), "c1")
    assert [ref for ref, _ in first.refs] == [ref for ref, _ in again.refs]
    assert all(one is other for (one, _), (other, _) in zip(first.refs, again.refs, strict=True))


def test_a_search_asks_an_instance_s_step_on_one_call_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each hop takes the one value of its level, so a tool and an instance's states name one
    # step: the search asks each once, however often its deepening makes the call again, and
    # from whichever state: the first hop takes either of two objects, and the hops after it
    # step the same states on either path. The verifier's walk of the program found asks its own,
    # and so does the bound on the steps left, once a search.
    asked: list[tuple[str, frozenset[str]]] = []
    walking: list[bool] = []
    step = Policy.step

    def stepped(self: Policy, states: frozenset[str], tool: str, *args: Any, **kwargs: Any) -> Any:
        if kwargs.get("instance") and not walking:
            asked.append((tool, states))
        return step(self, states, tool, *args, **kwargs)

    def apart(asking: Callable[..., Any]) -> Callable[..., Any]:
        def asked_apart(*args: Any, **kwargs: Any) -> Any:
            walking.append(True)
            try:
                return asking(*args, **kwargs)
            finally:
                walking.pop()

        return asked_apart

    monkeypatch.setattr(Policy, "step", stepped)
    rebind(monkeypatch, "verify", apart(verify))
    monkeypatch.setattr(_Search, "reaching", apart(_Search.reaching))
    tools, _ = _hops(6)
    task = read_task("the last object", {"object_id": _level(0), "other_id": _level(0)}, _level(6))
    assert plan(tools, task, policies=[HANDLED_ONCE], depth=6).program is not None
    assert asked
    assert len(asked) == len(set(asked))


def _aliasing() -> tuple[dict[str, Contract], Task]:
    """Return a lookup of an `a` object and one of a `b` object, a call handling either, and a
    task asking a handling no path settles: the search tries every call within its depth."""
    objects = {"a": {"type": "string", "pattern": "^a_[0-9]+$"}}
    objects["b"] = {"type": "string", "pattern": "^b_[0-9]+$"}
    tools = {
        f"find_{name}": _closed(f"find_{name}", {}, {"id": found}, hints={"readOnlyHint": True})
        for name, found in objects.items()
    }
    tools["handle"] = _closed(
        "handle",
        {"object_id": {"type": "string", "pattern": "^[ab]_[0-9]+$"}},
        {"receipt": RECEIPT},
        hints={"readOnlyHint": False, "destructiveHint": True},
    )
    task = read_task("a handling", {"x": objects["a"], "y": objects["a"]}, RECEIPT)
    return tools, task


#: An object handled is handled once more: a handling ends no path.
HANDLED_TWICE = read_policy(
    {
        "name": "each object is handled twice",
        "initial": "fresh",
        "bad": ["violated"],
        "pending": ["handled"],
        "per": "object_id",
        "transitions": [
            {"from": "fresh", "hint": "destructiveHint", "to": "handled"},
            {"from": "handled", "hint": "destructiveHint", "to": "twice"},
            {"from": "twice", "hint": "destructiveHint", "to": "violated"},
        ],
    }
)


def test_a_step_read_back_is_the_step_a_search_reading_none_back_takes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # `c1.id` holds an `a` object after `find_a` and a `b` object after `find_b`, so after
    # `handle(object_id=c1.id)` a handling of `x` may handle `c1.id`'s object again on the one
    # path and not on the other: the policy's states and instances are alike on both, and the
    # cells of the key `c1.id` tell the two steps apart.
    policed = _Search.policed
    taken: list[bool] = []

    def stepped(
        self: Any, state: Any, contract: Contract, bindings: Any, result: Any = None
    ) -> Any:
        found = policed(self, state, contract, bindings, result)
        fresh = replace(
            self, steps={}, shared={}, instance_steps={}, last_keyed=(None, frozenset())
        )
        taken.append(found == policed(fresh, state, contract, bindings, result))
        return found

    monkeypatch.setattr(_Search, "policed", stepped)
    tools, task = _aliasing()
    assert plan(tools, task, policies=[HANDLED_TWICE], depth=4).program is None
    assert taken
    assert all(taken)


def test_a_search_reads_a_state_s_keys_once_for_the_steps_it_asks_of_it_in_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The cells of the keys an instance is told apart by key a step read back, and a search asks
    # a step of each binding of a call from one state in turn: it reads them once for the run, and
    # for a call no transition reads not at all.
    read: list[Any] = []
    asked: list[Any] = []
    keyed, policed = _keyed, _Search.policed

    def counted(state: Any) -> Any:
        read.append(state)
        return keyed(state)

    def stepped(
        self: Any, state: Any, contract: Contract, bindings: Any, result: Any = None
    ) -> Any:
        if HANDLED_TWICE.moved_by(contract.name, contract.hints):
            asked.append(state)
        return policed(self, state, contract, bindings, result)

    rebind(monkeypatch, "_keyed", counted)
    monkeypatch.setattr(_Search, "policed", stepped)
    tools, task = _aliasing()
    assert plan(tools, task, policies=[HANDLED_TWICE], depth=4).program is None
    runs = sum(1 for at, state in enumerate(asked) if at == 0 or state is not asked[at - 1])
    assert len(read) == runs < len(asked)


#: An object is used past a yes to it and past no other answer.
USED_PAST_A_YES = read_policy(
    {
        "name": "each object is used past its own yes",
        "initial": "start",
        "bad": ["violated"],
        "per": "object_id",
        "transitions": [
            {
                "from": "start",
                "tool": "ask",
                "result": {"properties": {"ok": {"const": True}}},
                "to": "agreed",
            },
            {"from": "start", "tool": "use", "to": "violated"},
        ],
    }
)


def _asked_of_each() -> tuple[dict[str, Contract], Task]:
    """Return a question on an object, a use of one, and a task no use of either object meets."""
    tools = {
        "ask": _closed("ask", {"object_id": OBJECT}, {"ok": {"type": "boolean"}}),
        "use": _closed("use", {"object_id": OBJECT}, {"used": OBJECT}),
        "end": _closed("end", {"used": {"const": "never"}}, {"receipt": RECEIPT}),
    }
    return tools, read_task("a use", {"x": OBJECT, "y": OBJECT}, RECEIPT)


@pytest.mark.parametrize(
    ("library", "policy", "split"),
    [(_aliasing, HANDLED_TWICE, False), (_asked_of_each, USED_PAST_A_YES, True)],
    ids=["whole-results", "a-side-of-each"],
)
def test_a_search_steps_each_step_it_stores_once_and_keeps_one_copy_of_it(
    monkeypatch: pytest.MonkeyPatch,
    library: Callable[[], tuple[dict[str, Contract], Task]],
    policy: Policy,
    *,
    split: bool,
) -> None:
    # A search asks most steps again, those of one side of a test of a result among them: it
    # steps a policy's instances once for each step it stores, and reads the step back after.
    # Most steps it stores equal one stored before, from another state: it keeps one copy of
    # each, and of each call, binding and key cells a step is stored under.
    searches: dict[int, Any] = {}
    asked: list[object] = []
    moved: list[Any] = []
    policed, stepped = _Search.policed, instances.stepped

    def asking(self: Any, state: Any, contract: Contract, bindings: Any, result: Any = None) -> Any:
        searches[id(self)] = self
        asked.append(result)
        return policed(self, state, contract, bindings, result)

    def counted(*args: Any) -> Any:
        moved.append(args)
        return stepped(*args)

    monkeypatch.setattr(_Search, "policed", asking)
    monkeypatch.setattr(instances, "stepped", counted)
    tools, task = library()
    assert plan(tools, task, policies=[policy], depth=4).program is None
    (search,) = searches.values()
    assert len(moved) == len(search.steps) < len(asked)
    assert any(search.steps.values())
    keys = list(search.steps)
    sides = [key for key in keys if key[2][2] is not None]
    assert bool(sides) is split
    assert len(sides) < sum(result is not None for result in asked) or not split
    for kept in (list(search.steps.values()), *([key[at] for key in keys] for at in (2, 3, 4))):
        assert len({id(one) for one in kept}) == len(set(kept)) < len(kept)


def test_past_the_values_a_policy_tells_apart_a_call_it_names_is_still_read() -> None:
    # The seventh hop's value is past those the policy tells apart, so it steps every instance
    # as one set of states, and its transition still reads the tool's name.
    named = read_policy(
        {
            "name": "no object takes the seventh hop",
            "initial": "fresh",
            "bad": ["violated"],
            "per": "object_id",
            "transitions": [{"from": "fresh", "tool": "hop6", "to": "violated"}],
        }
    )
    tools, task = _hops(7)
    assert plan(tools, task, policies=[named], depth=7).program is None


OPENED = {"type": "string", "pattern": "^opened_[0-9]+$"}
DONE_ALL = {"type": "string", "pattern": "^closed_[0-9]+$"}


def test_a_call_carrying_no_value_steps_every_instance_of_a_policy() -> None:
    # `close_all` takes no object, so it closes the instance the open object holds too.
    closing = read_policy(
        {
            "name": "an opened object is closed",
            "initial": "idle",
            "bad": [],
            "pending": ["open"],
            "per": "object_id",
            "transitions": [
                {"from": "idle", "tool": "open_object", "to": "open"},
                {"from": "open", "tool": "close_all", "to": "idle"},
            ],
        }
    )
    tools = {
        "open_object": _closed("open_object", {"object_id": OBJECT}, {"handle": OPENED}),
        "close_all": _closed("close_all", {}, {"done": DONE_ALL}),
    }
    task = read_task("open", {"object_id": OBJECT}, OPENED)
    found = plan(tools, task, policies=[closing])
    assert found.program is not None
    assert found.strong
    assert render(found.program) == (
        "c1 = open_object(object_id=object_id)\nc2 = close_all()\nreturn c1.handle"
    )


def test_a_policy_with_one_instance_reads_a_call_s_hints() -> None:
    once = read_policy(
        {
            "name": "one destructive call",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "hint": "destructiveHint", "to": "once"},
                {"from": "once", "hint": "destructiveHint", "to": "violated"},
            ],
        }
    )
    destructive = {"destructiveHint": True}
    tools = {
        f"hop{i}": _closed(
            f"hop{i}", {"object_id": _level(i)}, {"object_id": _level(i + 1)}, hints=destructive
        )
        for i in range(2)
    }
    one = plan(tools, read_task("one", {"object_id": _level(0)}, _level(1)), policies=[once])
    assert one.program is not None
    assert render(one.program) == "c1 = hop0(object_id=object_id)\nreturn c1.object_id"
    two = read_task("two", {"object_id": _level(0)}, _level(2))
    assert plan(tools, two, policies=[once]).program is None


MODES = {"enum": ["safe", "unsafe"]}
DONE_ACT = {"type": "string", "pattern": "^acted_[0-9]+$"}


def test_an_instance_s_step_is_kept_by_the_cells_its_call_s_bindings_hold() -> None:
    # `c1.mode` holds a mode that may be unsafe after `probe` and a safe one after `scan`, so
    # the step of `act` refused on the first is asked again on the second.
    unsafe = read_policy(
        {
            "name": "no unsafe act on an object",
            "initial": "fresh",
            "bad": ["violated"],
            "per": "object_id",
            "transitions": [
                {
                    "from": "fresh",
                    "tool": "act",
                    "arguments": {"properties": {"mode": {"const": "unsafe"}}},
                    "to": "violated",
                }
            ],
        }
    )
    name = {"type": "string", "pattern": "^nm_"}
    tools = {
        "probe": _closed("probe", {"name": name}, {"object_id": OBJECT, "mode": MODES}),
        "scan": _closed("scan", {"name": name}, {"object_id": OBJECT, "mode": {"const": "safe"}}),
        "act": _closed("act", {"object_id": OBJECT, "mode": MODES}, {"done": DONE_ACT}),
    }
    found = plan(tools, read_task("act", {"name": name}, DONE_ACT), policies=[unsafe])
    assert found.program is not None
    assert found.strong
    assert render(found.program) == (
        "c1 = scan(name=name)\nc2 = act(object_id=c1.object_id, mode=c1.mode)\nreturn c2.done"
    )


PARCEL = {"type": "string", "pattern": "^pcl_[0-9]+$"}
SENDER = {"type": "string", "pattern": "^snd_[0-9]+$"}
LABEL = {"type": "string", "pattern": "^lbl_[0-9]+$"}


def test_an_instance_s_step_on_a_constant_is_kept_apart_from_one_on_its_cells() -> None:
    # The constant the task fixes lies in the cells the parcel input holds, and the policy
    # refuses a lookup of any other parcel: the lookup on the input, refused, is no lookup on
    # the constant, which the block after the booking's error makes.
    booking = _closed("book", {"parcel_id": PARCEL, "sender": SENDER}, {"label_id": LABEL})
    finding = _closed(
        "find_booking",
        {"parcel_id": PARCEL},
        {"label_id": LABEL},
        required=[],
        hints={"readOnlyHint": True},
    )
    tools = {"book": booking, "find_booking": finding}
    acted = read_postcondition(
        {
            "after": "book",
            "when": "acted",
            "read": "find_booking",
            "with": {"parcel_id": "parcel_id"},
            "shows": {"required": ["label_id"]},
        },
        tools,
    )
    fixed = read_policy(
        {
            "name": "only the fixed parcel is looked up",
            "initial": "fresh",
            "bad": ["violated"],
            "per": "parcel_id",
            "transitions": [
                {
                    "from": "fresh",
                    "tool": "find_booking",
                    "arguments": {"properties": {"parcel_id": {"not": {"const": "pcl_1"}}}},
                    "to": "violated",
                }
            ],
        }
    )
    task = read_task(
        "send",
        {"parcel_id": PARCEL, "sender": SENDER},
        LABEL,
        constants={"book": {"parcel_id": "pcl_1"}},
    )
    found = plan(tools, task, errors=True, postconditions=[acted], policies=[fixed])
    assert found.program is not None
    assert render(found.program) == (
        "try:\n"
        "    c1 = book(parcel_id='pcl_1', sender=sender)\n"
        "except ToolError:\n"
        "    c1 = retry(find_booking(parcel_id='pcl_1'))\n"
        '    if "label_id" in c1:\n'
        "        return c1.label_id\n"
        "    else:\n"
        "        try:\n"
        "            c2 = book(parcel_id='pcl_1', sender=sender)\n"
        "        except ToolError:\n"
        "            stop(sender)\n"
        "        return c2.label_id\n"
        "return c1.label_id"
    )
    checked = verify(
        found.program, tools, task, errors=True, postconditions=[acted], policies=[fixed]
    )
    assert all(link.verdict == "proven" for link in checked.links)


TOKEN = {"type": "string", "pattern": "^tk_[0-9]+$"}
FINISHED = {"type": "string", "pattern": "^done_[0-9]+$"}


def test_past_the_values_a_policy_tells_apart_a_split_reads_the_result_on_each_side() -> None:
    # Six hops tell six values apart, so the clear steps every instance as one set of states.
    # Read without its result, a refused clear may block the object and the finish is refused;
    # the test of the answer reads the result, and its side where the clear passed finishes.
    blocked = read_policy(
        {
            "name": "an object a clear refused is never finished",
            "initial": "fresh",
            "bad": ["violated"],
            "per": "object_id",
            "transitions": [
                {
                    "from": "fresh",
                    "tool": "clear",
                    "result": {"properties": {"ok": {"const": True}}},
                    "to": "cleared",
                },
                {
                    "from": "fresh",
                    "tool": "clear",
                    "result": {"properties": {"ok": {"const": False}}},
                    "to": "blocked",
                },
                {"from": "blocked", "tool": "finish", "to": "violated"},
            ],
        }
    )
    tools = {
        f"hop{i}": _closed(f"hop{i}", {"object_id": _level(i)}, {"object_id": _level(i + 1)})
        for i in range(6)
    }
    tools["clear"] = _closed(
        "clear", {"object_id": _level(6)}, {"ok": {"type": "boolean"}, "token": TOKEN}
    )
    tools["finish"] = _closed(
        "finish", {"object_id": _level(6), "token": TOKEN}, {"done": FINISHED}
    )
    task = read_task("finish", {"object_id": _level(0)}, FINISHED)
    found = plan(tools, task, depth=9, policies=[blocked])
    assert found.expanded == 63
    assert found.program is not None
    chain = "".join(
        f"c{i + 1} = hop{i}(object_id={'object_id' if i == 0 else f'c{i}.object_id'})\n"
        for i in range(6)
    )
    assert render(found.program) == chain + (
        "c7 = clear(object_id=c6.object_id)\n"
        "if c7.ok in (True,):\n"
        "    c8 = finish(object_id=c6.object_id, token=c7.token)\n"
        "    return c8.done\n"
        "else:\n"
        "    stop(c7.ok)"
    )
    # Each side's instance is stepped on the result its test leaves there, so the walk proves
    # the policy on both.
    assert verify(found.program, tools, task, policies=[blocked]).verified


def test_a_policy_no_call_steps_costs_the_search_no_work() -> None:
    # A policy naming no tool of the library leaves each state as it was, so the search
    # expands and cuts what it does with no policy at all.
    word = {"type": "string", "pattern": "^[a-z]+$"}
    tools = {
        "echo": _closed("echo", {"text": word}, {"text": word}),
        "finish": _closed("finish", {"text": {"const": "go"}}, {"done": FINISHED}),
    }
    erased = read_policy(
        {
            "name": "nothing is erased",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [{"from": "start", "tool": "erase", "to": "violated"}],
        }
    )
    task = read_task("finish", {"text": word}, FINISHED)
    bare = plan(tools, task, depth=3, weak=False)
    policed = plan(tools, task, depth=3, weak=False, policies=[erased])
    assert bare.program is None
    assert policed.program is None
    assert (policed.expanded, policed.cut) == (bare.expanded, bare.cut)


def test_an_error_block_keeps_the_call_an_obligation_needs_though_nothing_reads_it() -> None:
    # A booking owes a note, so each path after a booking that may have acted notes it, an
    # error's path among them, where no step reads what the note returned.
    note = _closed(
        "note",
        {"parcel_id": PARCEL},
        {"noted": {"type": "boolean"}},
        hints={"idempotentHint": True},
    )
    tools = {name: read_contract(spec) for name, spec in BOOKING.items()} | {"note": note}
    noted = read_policy(
        {
            "name": "a booking is noted",
            "initial": "clear",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {"from": "clear", "tool": "book", "to": "owed"},
                {"from": "owed", "tool": "note", "to": "clear"},
            ],
        }
    )
    found = plan(tools, BOOK, errors=True, policies=[noted])
    assert found.expanded == 37
    assert found.program is not None
    assert render(found.program) == (
        "try:\n"
        "    c1 = book(parcel_id=parcel_id)\n"
        "except ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n'
        "        c2 = retry(note(parcel_id=parcel_id))\n"
        "        return c1.label_id\n"
        "    else:\n"
        "        c2 = retry(note(parcel_id=parcel_id))\n"
        "        c3 = retry(find_booking(parcel_id=parcel_id))\n"
        '        if "label_id" in c3:\n'
        "            return c3.label_id\n"
        "        else:\n"
        "            stop(c3)\n"
        "c2 = retry(note(parcel_id=parcel_id))\n"
        "return c1.label_id"
    )
    checked = verify(found.program, tools, BOOK, errors=True, policies=[noted])
    assert {link.verdict for link in checked.links} == {"proven"}
    assert [(gap.where, gap.ref) for gap in found.uncovered] == [("error:book.else.else", "c3")]


def test_a_return_of_a_record_counts_in_the_goal_its_tests_put_it_in() -> None:
    """A record past a test of each field that tells a goal lies there, and past fewer in none."""
    tools = {"g": _closed("g", {}, {"s": {"enum": ["x", "y"]}, "t": {"enum": ["x", "y"]}})}
    both = _holding({"s": {"const": "x"}, "t": {"const": "x"}})
    search, start = _searched(tools, read_task("t", {}, both, fallbacks=[{"type": "object"}]))
    whole, one, two = Ref("c1"), Ref("c1", ("s",)), Ref("c1", ("t",))
    asked, returned = Call("g", (), "c1"), Block((), Return(whole))
    for values, past in ((("x",), Fraction(3, 4)), (("y",), Fraction(1))):
        inner = Block((), Branch(two, "", "", returned, returned, values=values))
        tested = Block((asked,), Branch(one, "", "", inner, returned, values=("x",)))
        assert _left(search, start, tested).past == ((past,),)
    outer = Block((asked,), Branch(one, "", "", returned, returned, values=("x",)))
    assert _left(search, start, outer).past == ((Fraction(1),),)
    # Past a test of a field the record is read as fitting its use, as the verifier is to say, and
    # on the other side as the cells have it: the search toward the first goal alone.
    search, start = _searched(tools, read_task("t", {}, both))
    stop = Block((), Stop(one))
    past, beside = (
        Block((asked,), Branch(one, "", "", *sides, values=("x",)))
        for sides in ((returned, stop), (stop, returned))
    )
    assert (_fits(search, start, past), _fits(search, start, beside)) == (True, False)


def _looking(tool: Contract) -> Contract:
    """Return the tool with the hint that it changes nothing."""
    return replace(tool, hints=frozenset({"readOnlyHint"}))


def test_a_test_against_members_leaves_no_cells_to_each_record_around_its_field() -> None:
    """Where it holds, either record may lie in the goal. A test for a key puts neither there."""
    tools = {"g": _closed("g", {}, {"walk": _holding({"s": {"enum": ["x", "y"]}})})}
    search, _ = _searched(tools, read_task("t", {}, _holding({"s": {"const": "x"}})))
    whole, walk, field = Ref("c1"), Ref("c1", ("walk",)), Ref("c1", ("walk", "s"))
    returned, none = Block((), Return(whole)), frozenset[int]()
    told = Branch(field, "", "", returned, returned, values=("x",))
    assert search.narrowed_by(told, {}) == ({whole: none, walk: none, field: none}, {field: none})
    key = Branch(field, "", "", returned, returned)
    assert search.narrowed_by(key, {}) == ({field: none}, {field: none})


def test_a_weak_plan_names_each_tool_a_program_as_good_calls_first() -> None:
    """Three motions that may be blocked tie. One that stops on more is not named, nor one whose
    return valgebra proves no value reaches, nor the tool the plan itself calls first."""
    ends = {"enum": ["blocked", "done"]}
    tools = {name: _closed(name, {}, {"status": ends}) for name in ("sit", "walk", "wave")}
    task = read_task("t", {}, {"const": "done"})
    assert plan(tools, task).ties == ("walk", "wave")
    barred = {**_holding({"status": ends}), "not": _holding({"status": {"const": "done"}})}
    never = read_contract({"name": "turn", "inputSchema": _holding({}), "outputSchema": barred})
    assert plan({**tools, "turn": never}, task).ties == ("walk", "wave")
    # `find` needs `act` after it, a call more.
    key, acted = {"k": _starting("^k")}, {"status": ends}
    longer = {"find": _closed("find", {}, key), "act": _closed("act", key, acted)}
    assert plan({**tools, **longer}, task).ties == ("walk", "wave")
    # Of two openings that call `carry` first, a call under a test and a test before the call.
    carry = _closed("carry", {"v": _starting("^a")}, {"status": ends})
    asked = read_task("t", {"x": _starting("^[ab]")}, {"const": "done"})
    assert plan({"carry": carry}, asked).ties == ()


def test_a_strong_program_reads_where_another_acts() -> None:
    """A booking and a lookup each return the label, so the label is looked up, whichever is the
    earlier by name, and the plan names the booking beside it. Where the
    booking is owed, the one program that makes it is returned."""
    key, label = _starting("^i"), _starting("^l_")
    book, find, seek = (
        _closed(name, {"x": key}, {"v": label}) for name in ("book", "find", "seek")
    )
    tools = {"book": book, "find": _looking(find), "seek": _looking(seek)}
    task = read_task("t", {"x": key}, label)
    for weak in (True, False):
        found = plan(tools, task, weak=weak)
        assert (found.strong, found.ties) == (True, ("book", "seek"))
        assert found.program is not None
        assert render(found.program) == "c1 = find(x=x)\nreturn c1.v"
    moves = [{"from": state, "tool": "book", "to": "booked"} for state in ("owed", "booked")]
    spec = {"name": "a booking", "initial": "owed", "bad": [], "pending": ["owed"]}
    owed = plan(tools, task, policies=[read_policy({**spec, "transitions": moves})])
    assert owed.program is not None
    assert render(owed.program) == "c1 = book(x=x)\nreturn c1.v"


def test_a_strong_program_is_held_to_the_path_it_acts_most_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An audit leads to a repair on one side of its test and to a lookup on the other, so it acts
    once at worst, whichever side acts, and twice where the audit does: three reads are returned
    before it, it before three calls that act, and by name before a program that acts once on its
    one path. The states the other openings take are not counted as the program's."""
    key, label, named = _starting("^i"), _starting("^l_"), _starting("^m")
    audit = _closed("audit", {"x": key}, {"r": {"enum": ["worn", "good"]}})
    tools = {
        "audit": _looking(audit),
        "repair": _closed("repair", {"r": {"const": "worn"}}, {"v": label}),
        "view": _looking(_closed("view", {"r": {"const": "good"}}, {"v": label})),
    }
    acting = {
        "begin": _closed("begin", {"x": key}, {"m": named}),
        "carry": _closed("carry", {"m": named}, {"k": _starting("^k")}),
        "close": _closed("close", {"k": _starting("^k")}, {"v": label}),
    }
    task = read_task("t", {"x": key}, label)

    def first(tools: dict[str, Contract]) -> tuple[str, tuple[str, ...]]:
        found = plan(tools, task)
        assert found.strong
        assert found.program is not None
        assert verify(found.program, tools, task).proven
        return found.program.calls[0].tool, found.ties

    reading = {name: _looking(tool) for name, tool in acting.items()}
    swapped = {
        "repair": _looking(tools["repair"]),
        "view": replace(tools["view"], hints=frozenset()),
    }
    assert first(tools | reading) == first(tools | reading | swapped) == ("begin", ("audit",))
    assert first(tools | acting) == ("audit", ("begin",))
    once = reading | {"close": acting["close"]}
    assert first(tools | once) == ("audit", ("begin",))
    assert first(tools | once | {"audit": audit}) == ("begin", ("audit",))
    expanded = plan(tools | reading, task).expanded
    rebind(monkeypatch, "RANKING", 0)
    assert plan(tools | reading, task).expanded == expanded


def test_the_other_first_tools_are_tried_only_within_the_expansions_ranking_spends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    task = read_task("t", {"id": {"type": "string"}}, {"type": "string", "pattern": "^v_[0-9]+$"})
    tools = {name: _tagging(name) for name in ("alpha", "beta")}
    assert plan(tools, task).ties == ("beta",)
    rebind(monkeypatch, "RANKING", 0)
    spent = plan(tools, task)
    assert spent.strong
    assert spent.program is not None
    assert spent.program.calls[0].tool == "alpha"
    assert spent.ties == ()


def test_the_other_first_tools_are_tried_by_what_the_search_found_to_fail(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`adraw` leads to `buse`, whose text may lie outside the goal, so no strong program starts
    with it, as the search found before `cgo` and `dgo` reached the goal: trying it for a tie
    expands no state again."""
    spent: list[int] = []
    ties = _ties

    def counted(search: Any, *given: Any) -> dict[str, Block]:
        before = search.expanded
        tied = ties(search, *given)
        spent.append(search.expanded - before)
        return tied

    rebind(monkeypatch, "_ties", counted)
    key, named, goal = _starting("^i"), _starting("^m"), _starting("^v_")
    tools = {
        "adraw": _closed("adraw", {"x": key}, {"k": _starting("^k")}),
        "buse": _closed("buse", {"k": _starting("^k")}, {"v": _starting("^[vw]_")}),
        "cgo": _closed("cgo", {"x": key}, {"m": named}),
        "dgo": _closed("dgo", {"m": named}, {"v": goal}),
    }
    found = plan(tools, read_task("t", {"x": key}, goal))
    assert (found.strong, found.ties) == (True, ())
    assert spent == [0]


def test_a_strong_program_opening_with_a_test_names_the_tool_it_ties_with() -> None:
    # The program tests `x` into `f.v` and calls `f` on that side, `h` on the other; testing into
    # `h.v` first is as strong within the bound, so `h` ties, as it does with no test.
    goal = {"type": "string", "pattern": "^g"}

    def tool(name: str, argument: dict[str, Any]) -> Contract:
        shown = {"type": "object", "properties": {"o": goal}, "required": ["o"]}
        taken = {"type": "object", "properties": {"v": argument}, "required": ["v"]}
        return read_contract({"name": name, "inputSchema": taken, "outputSchema": shown})

    tools = {
        "f": tool("f", {"type": "string", "pattern": "^a"}),
        "h": tool("h", {"type": "string", "not": {"pattern": "^a"}}),
    }
    found = plan(tools, read_task("t", {"x": {"type": "string"}}, goal), depth=2)
    assert found.strong
    assert found.program is not None
    assert not found.program.calls
    assert found.ties == ("h",)


def test_a_field_reading_its_own_resource_s_definitions_is_cut_as_any_field() -> None:
    # The record is a resource of its own whose `k` refers to its own `$defs`: read under the
    # resource's base, as the companion compiles it, `k` is the strings of `^u_`, cut as `n` is.
    record = {
        "$id": "https://example.com/record",
        "type": "object",
        "$defs": {"U": {"type": "string", "pattern": "^u_"}},
        "properties": {"k": {"$ref": "#/$defs/U"}, "n": {"type": "integer"}},
    }
    output = {"$ref": "#/$defs/R", "$defs": {"R": record}}
    get = {
        "get": read_contract(
            {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output}
        )
    }
    for goal, cut in (
        ({"type": "string", "pattern": "^u_"}, [("result", "get", "k")]),
        ({"type": "integer"}, [("result", "get", "n")]),
    ):
        names = [name for p in predicates(get, read_task("a field", {}, goal)) for name in p.names]
        assert [n for n in names if isinstance(n, tuple) and n[0] == "result"] == cut


SHORT = {"type": "string", "maxLength": 40}
GREETING = {"type": "string", "pattern": "^grt_[0-9]+$"}


def test_a_test_one_side_of_which_does_for_both_is_left_out() -> None:
    """`post` takes a note starting with k as its `to`, and what `look` returns for a mail: the
    side looking it up does wherever the note lies, and the side giving the note does not."""
    tools = {
        "look": _closed("look", {"by": EMAIL}, {"key": _starting("^k")}),
        "post": _closed("post", {"to": _starting("^k"), "on": SHORT}, {"sent": GREETING}),
    }
    task = read_task("post", {"mail": EMAIL, "note": SHORT}, GREETING)
    given = "    c2 = post(to=note, on=note)\n    return c2.sent\n"
    looked = "    c2 = post(to=c1.key, on=note)\n    return c2.sent"

    def needed(text: str) -> str:
        def reading(program: Block) -> Any:
            return tidying._reading(verify(program, tools, task))

        # A task holding no mail has no program, and a search of it, to read the note's cells off.
        left = partial(_left, *_searched(tools, read_task("post", {"note": SHORT}, GREETING)))
        program = read_program(text)
        return render(_untested(program, reading, left, lambda _: True, preferring=False))

    call = "c1 = look(by=mail)\n"
    both = f"{call}if note in post.to:\n{given}else:\n{looked}"
    assert needed(both) == f"{call}c2 = post(to=c1.key, on=note)\nreturn c2.sent"
    stopping = f"{call}if note in post.to:\n{looked}\nelse:\n    stop(note)"
    assert needed(stopping) == f"{call}c2 = post(to=c1.key, on=note)\nreturn c2.sent"
    one = given.replace("c2", "c1")
    proven = f"if note in post.to:\n{one}else:\n    stop(mail)"
    assert needed(proven) == proven


def test_a_plan_verifies_each_program_it_weighs_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The mail is looked up where the note is no key, so two programs are weighed, and each is
    tidied, read for the tests it needs and read again for the calls they decide."""
    tools = {
        "look": _closed("look", {"by": EMAIL}, {"key": _starting("^k")}),
        "post": _closed("post", {"to": _starting("^k"), "on": SHORT}, {"sent": GREETING}),
    }
    asked: Counter[str] = Counter()
    verified = verify

    def counted(program: Block, *args: Any, **kwargs: Any) -> Any:
        asked[render(program)] += 1
        return verified(program, *args, **kwargs)

    rebind(monkeypatch, "verify", counted)
    task = read_task("post", {"mail": {"type": "string"}, "note": SHORT}, GREETING)
    assert plan(tools, task).program is not None
    assert len(asked) > 1
    assert asked.most_common(1)[0][1] == 1


def test_a_test_each_side_rests_on_is_kept_with_no_verification(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The order goes to the tool that takes it, so each side fails without the test, as the cells
    of the order tell."""
    either = {"type": "string", "pattern": "^(k|m)[0-9]$"}
    tools = {
        "look": _closed("look", {"by": EMAIL}, {"key": either}),
        "mail": _closed("mail", {"to": _starting("^m[0-9]$")}, {"sent": GREETING}),
        "post": _closed("post", {"to": _starting("^k[0-9]$")}, {"sent": GREETING}),
    }
    rebind(monkeypatch, "verify", lambda *_, **__: pytest.fail("the verifier is asked"))
    found = plan(tools, read_task("post", {"by": EMAIL}, GREETING))
    assert found.program is not None
    assert found.strong
    assert "if c1.key in mail.to:" in render(found.program)


@pytest.mark.parametrize(
    ("body", "fits"),
    [
        ("c1 = post(to=note, on=note)\nreturn c1.sent", False),
        ("c1 = post(to='k', on=note)\nreturn c1.sent", True),
        ("c1 = look(by=mail)\nc2 = post(to=c1.key, on=note)\nreturn c2.sent", True),
        ("c1 = look(by=mail)\nreturn c1.key", False),
        (
            (
                "if note in post.to:\n    c1 = look(by=note)\n"
                "    c2 = post(to=c1.key, on=note)\n    return c2.sent\nelse:\n    stop(note)"
            ),
            False,
        ),
        (
            (
                "if note in post.to:\n    c1 = post(to=note, on=note)\n    return c1.sent\n"
                "else:\n    stop(note)"
            ),
            True,
        ),
        (
            (
                "if note in post.to:\n    stop(note)\n"
                "else:\n    c1 = post(to=note, on=note)\n    return c1.sent"
            ),
            False,
        ),
        (
            (
                "try:\n    c1 = look(by=mail)\nexcept ToolError:\n"
                "    c1 = post(to=note, on=note)\n    return c1.sent\nstop(mail)"
            ),
            False,
        ),
        (
            "c1 = look(by=mail)\nif c1.key in ('k',):\n    return c1.key\nelse:\n    stop(note)",
            True,
        ),
    ],
)
def test_a_program_fits_where_the_cells_hold_each_value_it_uses(body: str, *, fits: bool) -> None:
    """A value lying outside what its call or its return takes leaves a link the verifier does not
    prove, and one a test of members narrowed is read as fitting."""
    tools = {
        "look": _closed("look", {"by": EMAIL}, {"key": _starting("^k")}),
        "post": _closed("post", {"to": _starting("^k"), "on": SHORT}, {"sent": GREETING}),
    }
    search, start = _searched(tools, read_task("post", {"note": SHORT}, GREETING))
    start = start.narrowed(Ref("mail"), search.taken(tools["look"], tools["look"].argument("by")))
    program = read_program(body)
    assert _fits(search, start, program) is fits
    task = read_task("post", {"note": SHORT, "mail": EMAIL}, GREETING)
    if not fits:
        assert not verify(program, tools, task).verified


def test_a_program_fits_a_goal_its_stops_are_filled_toward() -> None:
    """Each goal a task names after the first is one a return may lie in."""
    tools = {
        "look": _closed("look", {"by": EMAIL}, {"key": _starting("^k")}),
        "post": _closed("post", {"to": _starting("^k"), "on": SHORT}, {"sent": GREETING}),
    }
    search, start = _searched(tools, read_task("post", {"note": SHORT}, GREETING))
    program = read_program("c1 = look(by=note)\nreturn c1.key")
    search.takes["look", "by"] = start.cells(Ref("note"))
    assert not _fits(search, start, program)
    key = frozenset().union(*(cells for _, cells in search.given(tools["look"])))
    search.fallback = replace(search, goal=frozenset(), fallback=replace(search, goal=key))
    assert _fits(search, start, program)


def test_a_program_is_told_apart_by_its_text_where_it_is_verified_once() -> None:
    """Python hashes no array a test lists, and holds a test of true equal to one of 1."""
    asked: list[str] = []

    def checked(program: Block) -> Any:
        asked.append(render(program))
        return len(asked)

    once = _once(checked)
    texts = [
        f"if x in ({value},):\n    return x\nelse:\n    stop(x)" for value in ("[1]", "1", "True")
    ]
    assert [once(read_program(text)) for text in (*texts, *texts)] == [1, 2, 3, 1, 2, 3]


def test_a_program_is_tidied_again_only_after_a_change() -> None:
    """Each change reads what the one before left, and one leaving the program alone is followed
    by no tidying."""
    bare, called = Block((), Return(Ref("x"))), Block((_bare("c1"),), Return(Ref("x")))
    tidied: list[Block] = []

    def tidy(program: Block) -> Block:
        tidied.append(program)
        return Block(program.calls, Return(Ref("y")))

    def same(program: Block, _: object) -> Block:
        return program

    def calling(program: Block, _: object) -> Block:
        return Block(called.calls, program.end)

    def reading(_: Block) -> Any:
        return None

    assert _improved(bare, reading, [same, same], tidy) is bare
    assert not tidied
    assert _improved(bare, reading, [same, calling, same], tidy) == Block(
        called.calls, Return(Ref("y"))
    )
    assert tidied == [called]


def test_a_change_listed_twice_is_made_again_only_of_another_program() -> None:
    bare, called = Block((), Return(Ref("x"))), Block((_bare("c1"),), Return(Ref("x")))
    made: list[Block] = []

    def same(program: Block, _: object) -> Block:
        made.append(program)
        return program

    def calling(_program: Block, _: object) -> Block:
        return called

    def reading(_: Block) -> Any:
        return None

    def tidy(program: Block) -> Block:
        return program

    assert _improved(bare, reading, [same, same], tidy) is bare
    assert made == [bare]
    made.clear()
    assert _improved(bare, reading, [same, calling, same], tidy) is called
    assert made == [bare, called]
    # The change after one spared is made.
    assert _improved(bare, reading, [same, same, calling], tidy) is called


def _read_at(variable: str, key: str) -> Block:
    return Block((), Return(Ref(variable, (key,))))


def test_a_test_goes_only_where_a_side_may_stand_alone() -> None:
    """A side that stops on the value tested names what the test left of it, one that gives it to
    the argument tested needs the test, and one that calls more than a side that returns would
    lengthen that side's path, or lose the goal it returns in where the task prefers one."""
    ref, stop = Ref("x"), Block((), Stop(Ref("y")))
    bare = Block((), Stop(ref))
    call = Call("t", (("v", Ref("y")),), "c1")
    calling, returning = Block((call,), Return(Ref("c1"))), Block((), Return(Ref("y")))

    def alone(then: Block, otherwise: Block, *, first: bool, preferring: bool = False) -> Block:
        holder = Block((_bare("c0"),), Branch(ref, "t", "v", then, otherwise))
        left = _alone(holder, 0, then=first, preferring=preferring)
        return Block((), stop.end) if left is holder else left

    assert alone(calling, stop, first=True) == Block((_bare("c0"), call), Return(Ref("c1")))
    assert alone(stop, calling, first=False) == Block((_bare("c0"), call), Return(Ref("c1")))
    given = Block((Call("t", (("v", ref),), "c1"),), Return(Ref("c1")))
    erring = Block((replace(call, on_error=Block((), Stop(ref))),), Return(Ref("c1")))
    deep = Block((replace(call, on_error=given),), Return(Ref("c1")))
    early = Block((*given.calls, replace(call, on_error=Block((), Stop(Ref("y"))))), given.end)
    before = Block(given.calls, Branch(Ref("y"), "t", "w", returning, returning))
    tested = Block((), Branch(Ref("y"), "t", "v", returning, given))
    under = [Branch(Ref("y"), "t", "v", *sides) for sides in ((bare, calling), (calling, bare))]
    swapped = Block((), Branch(Ref("y"), "t", "v", given, returning))
    for kept in (
        bare,
        erring,
        given,
        deep,
        early,
        before,
        tested,
        swapped,
        *(Block((), end) for end in under),
    ):
        assert alone(kept, stop, first=True) == stop
    # The same value given to another argument needs no test of this one.
    other = Block((Call("t", (("w", ref),), "c1"),), Return(Ref("c1")))
    assert alone(other, stop, first=True) != stop
    # A side that reads the key tested needs its test, and one that reads another key does not.
    keyed = Block((), Branch(ref, "", "", _read_at("x", "k"), stop, key="k"))
    assert _alone(keyed, 0, then=True, preferring=False) is keyed
    wide = Block((), Branch(ref, "", "", _read_at("x", "n"), stop, key="k"))
    assert _alone(wide, 0, then=True, preferring=False) == _read_at("x", "n")
    lacking = Block((), Branch(ref, "", "", stop, _read_at("x", "k"), key="k"))
    assert _alone(lacking, 0, then=False, preferring=False) == _read_at("x", "k")
    assert alone(calling, returning, first=True) == stop
    assert alone(returning, calling, first=True) != stop
    assert alone(returning, calling, first=True, preferring=True) == stop
    assert alone(returning, stop, first=True, preferring=True) != stop
    assert _alone(bare, 0, then=True, preferring=False) is bare


def test_the_tests_of_a_program_are_listed_an_outer_one_first() -> None:
    inner = Block(
        (), Branch(Ref("y"), "t", "v", Block((), Stop(Ref("y"))), Block((), Stop(Ref("y"))))
    )
    erring = (replace(_bare(name), on_error=inner) for name in ("c2", "c3"))
    program = Block((_bare("c1"), *erring), Branch(Ref("x"), "t", "v", inner, inner))
    assert _testing(program) == [
        (("error", 1), ("call", 0)),
        (("error", 2), ("call", 0)),
        (("call", 0),),
        (("then", 0), ("call", 0)),
        (("else", 0), ("call", 0)),
    ]
    assert _testing(Block((_bare("c1"),), Stop(Ref("x")))) == []


def test_a_test_is_named_for_the_argument_its_value_is_given_to() -> None:
    """`a`, `b` and `c` take what starts with k, `d` less and `e` more: a test for `a` before a
    call of another is one for it where the two take the same set alone."""
    keyed = {"a": "^k", "b": "^k", "c": "^k", "d": "^ka", "e": "^[jk]"}
    tools = {name: _closed(name, {"v": _starting(of)}, {}) for name, of in keyed.items()}
    stop = Block((), Stop(Ref("y")))

    def named(*called: str, tool: str = "a") -> str:
        calls = [Call(name, (("v", Ref("x")),), f"c{at}") for at, name in enumerate(called)]
        holder = Block((), Branch(Ref("x"), tool, "v", Block(tuple(calls), stop.end), stop))
        end = _named(holder, 0, contracts=tools).end
        assert isinstance(end, Branch)
        assert (end.ref, end.argument if end.tool else "v") == (Ref("x"), "v")
        return end.tool

    assert [named("b"), named("c", "b"), named("d", "b"), named("e", "c")] == ["b", "c", "b", "c"]
    assert [named("b", "a"), named("d"), named("e"), named(), named("b", tool="")] == [
        "a",
        "a",
        "a",
        "a",
        "",
    ]
    assert _named(stop, 0, contracts=tools) is stop


def test_a_weak_program_tests_a_value_for_the_tool_it_calls() -> None:
    """`asend` returns no greeting and takes what `bsend` does: the search tests the text for the
    call of `asend`, which nothing reads, and `bsend` is the one called."""
    tools = {
        "asend": _closed("asend", {"to": _starting("^k")}, {"noted": _starting("^k")}),
        "bsend": _closed("bsend", {"to": _starting("^k")}, {"sent": GREETING}),
    }
    found = plan(tools, read_task("send", {"text": {"type": "string"}}, GREETING), depth=3)
    assert found.program is not None
    assert render(found.program) == (
        "if text in bsend.to:\n    c1 = bsend(to=text)\n    return c1.sent\nelse:\n    stop(text)"
    )


def test_a_test_whose_sides_are_one_program_is_dropped_and_its_error_stops_cover_both() -> None:
    # Under the key test, the search tests the name against an e-mail address to look the name
    # up, a call nothing reads: left out, both sides greet the name alike, and the stop on an
    # error of the greeting holds names on both sides of the test dropped.
    customer = {"customer_id": {"type": "integer"}, "name": SHORT}
    tools = {
        "find_customer": read_contract(
            {
                "name": "find_customer",
                "inputSchema": {
                    "type": "object",
                    "properties": {"email": EMAIL},
                    "required": ["email"],
                    "additionalProperties": False,
                },
                "outputSchema": {
                    "type": "object",
                    "properties": customer,
                    "required": ["customer_id"],
                },
            }
        ),
        "greet": _closed("greet", {"name": SHORT}, {"greeting_id": GREETING}),
    }
    task = read_task("greet", {"email": EMAIL}, GREETING)
    found = plan(tools, task, errors=True)
    assert found.program is not None
    assert render(found.program) == (
        "if email in greet.name:\n"
        "    try:\n"
        "        c1 = greet(name=email)\n"
        "    except ToolError:\n"
        "        stop(email)\n"
        "    return c1.greeting_id\n"
        "else:\n"
        "    try:\n"
        "        c1 = find_customer(email=email)\n"
        "    except ToolError:\n"
        "        stop(email)\n"
        '    if "name" in c1:\n'
        "        try:\n"
        "            c2 = greet(name=c1.name)\n"
        "        except ToolError:\n"
        "            stop(c1.name)\n"
        "        return c2.greeting_id\n"
        "    else:\n"
        "        stop(c1)"
    )
    (named,) = [gap for gap in found.uncovered if gap.where == "else.then.error:greet"]
    assert named.ref == "c1.name"
    addresses = tools["find_customer"].argument("email").values
    assert {addresses.is_valid(name) for name in named.examples} == {True, False}
    assert verify(found.program, tools, task, errors=True).verified


def test_a_value_held_under_no_cells_meets_no_goal_and_no_fallback_returns_it() -> None:
    # The record a key test shows lacking the key is held under no cells, which no predicate
    # reads: an empty set of cells lies inside every goal, and the fallback returned the record
    # as an integer, a plan said strong of a program the verifier refutes.
    def tool(name: str, out: dict[str, Any], required: tuple[str, ...] = ()) -> Contract:
        listing = {
            "name": name,
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {"type": "object", "properties": out, "required": [*required]},
        }
        return read_contract(listing)

    task = read_task("a", {}, {"type": "integer"}, fallbacks=[{"type": "string"}])
    lone = {"f": tool("f", {"a": {"type": "integer"}})}
    said = {**lone, "say": tool("say", {"text": {"type": "string"}}, ("text",))}
    # With a tool saying why, every path returns in one of the task's goals: strong of their union.
    for tools, otherwise in ((lone, "stop(c1)"), (said, "c2 = say()\n    return c2.text")):
        found = plan(tools, task)
        assert found.program is not None
        assert render(found.program).endswith(f"else:\n    {otherwise}")
        checked = verify(found.program, tools, task)
        assert checked.verified
        assert found.strong is (tools is said) is checked.proven


#: A program holding a loop, which the search never writes: a test in its body, calls after it.
LOOPING = (
    "c1 = f()\n"
    "for x in c1.rs:\n"
    "    c2 = g(v=x)\n"
    "    c3 = h(v=c2)\n"
    "    if x in (1,):\n"
    "        c4 = p(v=c3)\n"
    "    else:\n"
    "        pass\n"
    "c5 = k(t=t)\n"
    "c6 = m()\n"
    "c7 = n()\n"
    "if c5 in (1,):\n"
    "    return c6\n"
    "else:\n"
    "    stop(c5)"
)
#: Where a loop's body and what follows it stand.
BODY, AFTER = ("body", 0), ("after", 0)


def test_a_loop_s_body_and_what_follows_it_are_read_for_the_variables_they_read() -> None:
    # The search writes no loop, so no plan reaches the loop's arm of the tidy's helpers: each
    # reads a body and what follows it as it reads a branch's sides, or a call a loop reads
    # would be dropped as read by nothing. `x` is read in the body alone, `t` after it alone.
    program = read_program(LOOPING)
    assert render(program) == LOOPING
    assert _reads(program) == {"c1", "x", "c2", "c3", "t", "c5", "c6"}


def test_a_constant_s_literal_is_written_in_a_loop_s_body_and_after_it() -> None:
    # The search writes no loop, so no plan reaches this: a reference a constant is held under
    # is written as its literal inside a loop as outside one, or the program would read a name
    # it never binds.
    written = _literal(read_program(LOOPING), {Ref("x"): 3, Ref("t"): "a"})
    assert render(written) == LOOPING.replace("g(v=x)", "g(v=3)").replace("k(t=t)", "k(t='a')")


def test_a_call_nothing_reads_is_found_and_left_out_in_a_loop_s_body_and_after_it() -> None:
    # The search writes no loop, so no plan reaches this: a call no later step reads is found
    # by its address inside a loop's body or after it, and that one call alone is left out.
    program = read_program(LOOPING)
    unread = _unread(program)
    assert unread == [(BODY, ("then", 0), ("call", 0)), (AFTER, ("call", 2))]
    assert render(_without(program, unread[0])) == LOOPING.replace(
        "        c4 = p(v=c3)\n", "        pass\n"
    )
    assert render(_without(program, unread[1])) == LOOPING.replace("c7 = n()\n", "")


def test_a_call_one_branch_alone_reads_may_sink_into_it_in_a_loop_s_body_and_after_it() -> None:
    # The search writes no loop, so no plan reaches this: a call before a test inside a loop's
    # body or after it may move into the branch reading it, as one outside a loop may, and the
    # move changes that block alone.
    program = read_program(LOOPING)
    assert _sinkable(program) == [
        ((BODY, ("call", 1)), "then"),
        ((AFTER, ("call", 1)), "then"),
        ((AFTER, ("call", 2)), "then"),
        ((AFTER, ("call", 2)), "else"),
    ]
    sunk = _changed(program, (BODY, ("call", 1)), _sunk("then"))
    assert render(sunk) == LOOPING.replace(
        "    c3 = h(v=c2)\n    if x in (1,):\n", "    if x in (1,):\n        c3 = h(v=c2)\n"
    )
    sunk = _changed(program, (AFTER, ("call", 1)), _sunk("then"))
    assert render(sunk) == LOOPING.replace("c6 = m()\n", "").replace(
        "    return c6", "    c6 = m()\n    return c6"
    )


def test_a_call_in_a_block_ending_in_no_test_is_not_moved() -> None:
    # `_sinkable` names only a call before a test, so the tidy moves no other: the guard keeps
    # a block with no branch to move a call into from losing the call.
    looping, returning = read_program(LOOPING), read_program("c1 = f()\nreturn c1")
    assert _sunk("then")(looping, 0) is looping
    assert _sunk("else")(returning, 0) is returning


def test_an_address_naming_no_part_of_a_block_changes_nothing() -> None:
    # `_unread` and `_sinkable` give the address of a call a block holds, so the tidy reaches no
    # other: an address naming a branch's side, a loop's body or an error block the block lacks
    # leaves out no call and keeps every part as it is.
    returning = read_program("c1 = f()\nreturn c1")
    for side in ("then", "body", "error"):
        assert _without(returning, ((side, 0), ("call", 0))) == returning


def test_a_key_test_s_stop_shows_the_record_its_call_returns_lacking_the_key() -> None:
    # The search tests a key only of a call's result, so the stop of the side lacking the key
    # shows the record of that call's contract lacking it.
    count = {"type": "integer"}
    tools = {"f": _reading("f", {"type": "object", "properties": {"a": count}})}
    task = read_task("an a", {}, count, stops={"f": {}})
    search = _Search(tools, abstract(predicates(tools, task)), frozenset())
    keyed = Branch(
        Ref("c1"),
        "",
        "",
        Block((), Return(Ref("c1", ("a",)))),
        Block((), Stop(Ref("c1"))),
        key="a",
    )
    assert planner._lacking(keyed, search, {"c1": "f"}, "else") == Uncovered(
        "else", "c1", ({},), 0, lacks="a"
    )


def _required(
    name: str,
    inputs: dict[str, Any],
    output: dict[str, Any],
    annotations: dict[str, Any] | None = None,
) -> Contract:
    """Return a tool every argument and field of which is required."""
    spec: dict[str, Any] = {
        "name": name,
        "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
        "outputSchema": {"type": "object", "properties": output, "required": [*output]},
    }
    if annotations is not None:
        spec["annotations"] = annotations
    return read_contract(spec)


def test_two_states_reading_the_required_inputs_apart_are_searched_apart() -> None:
    # The failure memo keyed a state by its cells and the inputs read, not by which inputs each
    # value was read from: a chain of three asks, each reading one object, failed once under a
    # state the memo had met reading them in another order, at every bound.
    object_id = {"type": "string", "pattern": "^obj_[0-9]+$"}
    token = {"type": "string", "pattern": "^tok_[0-9]+$"}
    ask = _required("ask", {"object_id": object_id, "prior": token}, {"token": token})
    inputs: dict[str, Any] = {f"o{i}": {"const": f"obj_{i}"} for i in (1, 2, 3)} | {"seed": token}
    task = read_task("each", inputs, token, reads=["o1", "o2", "o3"])
    found = plan({"ask": ask}, task, depth=3)
    assert found.program is not None
    assert found.strong
    assert render(found.program) == (
        "c1 = ask(object_id=o1, prior=seed)\n"
        "c2 = ask(object_id=o2, prior=c1.token)\n"
        "c3 = ask(object_id=o3, prior=c2.token)\n"
        "return c3.token"
    )
    assert verify(found.program, {"ask": ask}, task).proven


def test_a_guard_every_result_meets_is_taken_surely_with_no_test() -> None:
    # A test of the guard needs a result on each side, and every answer is a yes: the call takes
    # the transition, read against the results the tool returns.
    done = {"type": "string", "pattern": "^done_[0-9]+$"}
    asking = _required("ask", {}, {"answer": {"const": "yes"}}, {"readOnlyHint": True})
    tools = {"ask": asking, "act": _required("act", {}, {"done_id": done})}
    answered = read_policy(
        {
            "name": "the user answers before an action",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "start",
                    "tool": "ask",
                    "result": {"properties": {"answer": {"const": "yes"}}},
                    "to": "agreed",
                },
                {"from": "start", "tool": "act", "to": "violated"},
            ],
        }
    )
    task = read_task("act", {}, done)
    found = plan(tools, task, policies=[answered])
    assert found.program is not None
    assert found.strong
    assert render(found.program) == "c1 = ask()\nc2 = act()\nreturn c2.done_id"
    assert verify(found.program, tools, task, policies=[answered]).proven
    # Taken surely, the guard costs no step of the bound: within two the ask and the act are
    # found, after three expansions over the bounds of one call and of two.
    within = plan(tools, task, policies=[answered], depth=2)
    assert within.program == found.program
    assert (within.strong, within.expanded) == (True, 3)
    assert plan(tools, task, policies=[answered], depth=1).program is None


def test_a_search_asks_the_cells_of_a_tested_field_alone_and_each_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Which cells of a field lie inside the members a test names is the tool's and the field's
    alone, whether a policy's guard names them or the goal does: the search asks of the cells the
    field holds, and of each once, however many programs it tries the test in."""
    asked: list[tuple[int, tuple[Any, ...]]] = []
    inside = _Search._inside

    def asking(self: Any, cell: int, values: tuple[Any, ...]) -> bool:
        asked.append((cell, values))
        return inside(self, cell, values)

    monkeypatch.setattr(_Search, "_inside", asking)
    tools = {
        "say": _closed("say", {"text": TEXT}, {"status": SAYING}),
        "look": _closed("look", {"name": SIGNER}, {"seen": {"enum": ["cup", "box"]}}),
        "sign": _closed("sign", {"name": SIGNER}, {"signed": {"type": "boolean"}}),
    }
    heard = read_policy(
        {
            "name": "nothing is signed after an interrupted sentence",
            "initial": "quiet",
            "bad": ["bad"],
            "transitions": [
                {
                    "from": "quiet",
                    "tool": "say",
                    "result": {"properties": {"status": {"const": "interrupted"}}},
                    "to": "cut",
                },
                {"from": "cut", "tool": "sign", "to": "bad"},
            ],
        }
    )
    task = read_task("say", {"text": TEXT, "name": SIGNER}, {"const": "spoken"})
    found = plan(tools, task, depth=6, policies=[heard])
    assert found.program is not None
    assert not found.strong
    cells = found.abstraction.cells
    held = [i for i, cell in enumerate(cells) if cell.values.is_valid("spoken")]
    cut = [i for i, cell in enumerate(cells) if cell.values.is_valid("interrupted")]
    assert len(held + cut) == 2 < len(cells)
    assert sorted(asked) == sorted(
        [(i, (value,)) for i in held + cut for value in ("spoken", "interrupted")]
    )


LAUNCHER = {"type": "string", "pattern": "^nm_"}
LAUNCHED = {"type": "string", "pattern": "^ln_"}


def _launching(**results: tuple[str, dict[str, Any]]) -> dict[str, Contract]:
    """Return a tool for each of ``results`` returning that field, and a launch, each by name."""
    tools = {
        tool: _closed(tool, {"name": LAUNCHER}, {field: schema})
        for tool, (field, schema) in results.items()
    }
    return {**tools, "launch": _closed("launch", {"name": LAUNCHER}, {"id": LAUNCHED})}


def test_a_guard_of_each_tool_cuts_the_tool_s_own_result() -> None:
    # Each tool's first guard lists its own members: a pass splits the check, a high grade the
    # rating, and the launch follows both.
    rated = read_policy(
        {
            "name": "a launch follows a pass and a high grade",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "start",
                    "tool": "check",
                    "result": {"properties": {"verdict": {"const": "pass"}}},
                    "to": "checked",
                },
                {
                    "from": "checked",
                    "tool": "rate",
                    "result": {"properties": {"grade": {"const": "high"}}},
                    "to": "cleared",
                },
                {"from": "start", "tool": "launch", "to": "violated"},
                {"from": "checked", "tool": "launch", "to": "violated"},
            ],
        }
    )
    tools = _launching(
        check=("verdict", {"enum": ["pass", "fail"]}), rate=("grade", {"enum": ["high", "low"]})
    )
    task = read_task("launch", {"name": LAUNCHER}, LAUNCHED)
    found = plan(tools, task, depth=5, policies=[rated])
    assert found.program is not None
    assert render(found.program) == (
        "c1 = check(name=name)\n"
        "if c1.verdict in ('pass',):\n"
        "    c2 = rate(name=name)\n"
        "    if c2.grade in ('high',):\n"
        "        c3 = launch(name=name)\n"
        "        return c3.id\n"
        "    else:\n"
        "        stop(c2.grade)\n"
        "else:\n"
        "    stop(c1.verdict)"
    )
    checked = verify(found.program, tools, task, policies=[rated])
    assert all(link.verdict == "proven" for link in checked.links)


def test_each_guard_of_one_tool_cuts_the_cells_inside_its_own_members() -> None:
    # The check's first guard, a failure noted, takes the program nowhere, and its second, a
    # pass, lets the launch follow: the other side stops on the failure and the retry.
    noted = read_policy(
        {
            "name": "a failed check is noted",
            "initial": "start",
            "bad": [],
            "transitions": [
                {
                    "from": "start",
                    "tool": "check",
                    "result": {"properties": {"verdict": {"const": "fail"}}},
                    "to": "noted",
                }
            ],
        }
    )
    passed = read_policy(
        {
            "name": "a launch follows a pass",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "start",
                    "tool": "check",
                    "result": {"properties": {"verdict": {"const": "pass"}}},
                    "to": "checked",
                },
                {"from": "start", "tool": "launch", "to": "violated"},
            ],
        }
    )
    tools = _launching(check=("verdict", {"enum": ["pass", "fail", "retry"]}))
    task = read_task("launch", {"name": LAUNCHER}, LAUNCHED)
    found = plan(tools, task, depth=4, policies=[noted, passed])
    assert found.program is not None
    assert render(found.program) == (
        "c1 = check(name=name)\n"
        "if c1.verdict in ('pass',):\n"
        "    c2 = launch(name=name)\n"
        "    return c2.id\n"
        "else:\n"
        "    stop(c1.verdict)"
    )
    assert [(gap.ref, gap.examples) for gap in found.uncovered] == [
        ("c1.verdict", ("fail", "retry"))
    ]


def test_an_optional_field_the_companion_refuses_apart_is_no_slot() -> None:
    # The root names the resource `one`, whose optional `opt` is one object it shares with the
    # resource `two`: compiled apart it reads from the root's base and is refused, so it is no
    # optional slot. No JSON listing holds one object twice, so the call names the guard.
    shared: dict[str, Any] = {"$ref": "#/$defs/U"}
    defs = {"U": {"type": "integer"}}
    one = {
        "$id": "https://example.com/one",
        "$defs": defs,
        "type": "object",
        "properties": {"opt": shared},
    }
    two = {"$id": "https://example.com/two", "$defs": defs, "properties": {"opt": shared}}
    output = {"$id": "https://example.com/root", "$ref": "one", "$defs": {"one": one, "two": two}}
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output})
    assert get.result().declared() == ("opt",)
    assert get.optional() == ()


@pytest.mark.parametrize("below", [False, True])
def test_a_reason_names_no_field_the_companion_refuses_apart(*, below: bool) -> None:
    # Two resources share the `$ref` of an optional field, as above, so it is refused compiled
    # apart: of a value that may be no object, or below a field the result guarantees. No set says
    # whether it meets the goal, and the plan ends with a reason that leaves it out.
    shared, defs = {"$ref": "#/$defs/U"}, {"U": {"type": "integer"}}

    def resource(name: str) -> dict[str, Any]:
        record: dict[str, Any] = {"properties": {"opt": shared}}
        if below:
            record = {"properties": {"r": {"type": "object", **record}}, "required": ["r"]}
            record["type"] = "object"
        return {"$id": f"https://example.com/{name}", "$defs": defs, **record}

    defined = {"one": resource("one"), "two": resource("two")}
    output = {"$id": "https://example.com/root", "$ref": "one", "$defs": defined}
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output})
    assert [slot.path for slot in get.results] == [(), ("r",)][: 1 + below]
    found = plan({"get": get}, read_task("a count", {}, {"type": "integer"}))
    assert found.reason is not None
    assert "opt" not in found.reason


def test_an_optional_field_whose_set_misses_the_goal_is_tested_for_no_key() -> None:
    # `id` may hold an integer and `note` may not: the key test is written for `id` alone.
    get = read_contract(
        {
            "name": "get",
            "inputSchema": {"type": "object"},
            "outputSchema": {
                "type": "object",
                "properties": {"id": {"type": "integer"}, "note": {"type": "string"}},
            },
        }
    )
    found = plan({"get": get}, read_task("an id", {}, {"type": "integer"}))
    assert found.program is not None
    written = render(found.program)
    assert '"id" in c1' in written
    assert "note" not in written


def test_the_stops_of_two_sides_alike_are_paired_through_their_errors_and_branches() -> None:
    # Two sides a tidied test collapses into one program pair their stops in turn: through each
    # call's error block, a call without one skipped, and through each side of a branch. No
    # example plans a test whose sides hold both, so the call pairs two such blocks directly.
    def side() -> tuple[Block, list[Stop]]:
        caught, then, otherwise = Stop(Ref("c2")), Stop(Ref("c1")), Stop(Ref("c2"))
        calls = (Call("a", (), "c1"), Call("b", (), "c2", on_error=Block((), caught)))
        branch = Branch(Ref("c1"), "t", "x", Block((), then), Block((), otherwise))
        return Block(calls, branch), [caught, then, otherwise]

    (first, ends), (second, theirs) = side(), side()
    stops = {id(stop): frozenset({index}) for index, stop in enumerate(theirs)}
    _pair_stops(first, second, stops)
    assert [stops[id(stop)] for stop in ends] == [{0}, {1}, {2}]


#: Every input and result a call to `t` may write into `a` or `b` alike.
ALIKE = {("t", name): ("a", "b") for name in ("x", "y", "z", "c1", "c2")}


def _made(result: str, *bindings: tuple[str, Ref | Const], on_error: Block | None = None) -> Call:
    return Call("t", bindings, result, on_error=on_error)


@pytest.mark.parametrize(
    ("block", "named"),
    [
        (Block((_made("c1", ("k", Const.of(1)), ("a", Ref("x"))),), Return(Ref("x"))), ["x"]),
        (
            Block(
                (
                    _made("c1", ("a", Ref("x"))),
                    _made(
                        "c2",
                        ("a", Ref("c1")),
                        on_error=Block(
                            (_made("c3", ("a", Ref("c2"))), _made("c4", ("a", Ref("y")))),
                            Return(Ref("y")),
                        ),
                    ),
                ),
                Return(Ref("x")),
            ),
            ["x", "y"],
        ),
        (
            Block(
                (
                    _made("c1", ("a", Ref("x"))),
                    _made("c2", ("a", Ref("y"))),
                    _made("c3", ("a", Ref("c1"))),
                ),
                Return(Ref("x")),
            ),
            ["x", "y"],
        ),
        (
            Block(
                (_made("c1", ("a", Ref("x"))),),
                Branch(
                    Ref("x"),
                    "",
                    "",
                    Block(
                        (_made("c2", ("a", Ref("c1"))), _made("c3", ("a", Ref("y")))),
                        Return(Ref("x")),
                    ),
                    Block(
                        (_made("c4", ("a", Ref("c1"))), _made("c5", ("a", Ref("z")))),
                        Return(Ref("x")),
                    ),
                    values=("v",),
                ),
            ),
            ["x", "y", "z"],
        ),
    ],
    ids=["past-a-literal", "in-an-error-block", "past-a-result", "on-each-side-of-a-test"],
)
def test_a_choice_among_arguments_alike_is_named_for_each_input_a_call_writes(
    block: Block, named: list[str]
) -> None:
    """A choice is named for an input written into the first of the arguments alike, wherever
    the call stands: past a literal, in an error block, on each side of a test; a result made
    on the way, the erring call's among them, names none."""
    assert _alike(block, ALIKE) == [f"{name} -> t.a, of a and b, sets alike" for name in named]


def test_a_call_left_out_keeps_every_other_part_of_the_program() -> None:
    """A call left out of an error block or a test's side leaves the call holding the block, its
    retry among its parts, and the test, by a tool's argument or by a key, as they were."""
    shown = Block((Call("t", (), "c5"), Call("t", (), "c6")), Return(Ref("c6")))
    erring = Call("t", (("a", Ref("x")),), "c1", retry=True, on_error=shown)
    left = Block((Call("t", (), "c6"),), Return(Ref("c6")))
    for test in (
        Branch(Ref("c1"), "t", "a", shown, Block((), Return(Ref("c1")))),
        Branch(Ref("c1"), "", "", shown, Block((), Return(Ref("c1"))), key="k"),
    ):
        block = Block((erring,), test)
        assert _without(block, (("error", 0), ("call", 0))) == Block(
            (Call("t", (("a", Ref("x")),), "c1", retry=True, on_error=left),), test
        )
        assert _without(block, (("then", 0), ("call", 0))) == Block(
            (erring,),
            Branch(test.ref, test.tool, test.argument, left, test.otherwise, key=test.key),
        )


def test_a_strong_plan_toward_the_first_of_ordered_goals_names_where_it_returns_there() -> None:
    task = read_task("say, else pick", {"name": {"type": "string"}}, UTTERED, fallbacks=[GRASPED])
    found = plan(_speaking(), task, depth=8)
    assert found.program is not None
    assert render(found.program) == "c1 = say(text=name)\nreturn c1.utterance_id"
    assert (found.strong, found.preferred) == (True, ("",))
    # Found at the first bound tried, a bound of one call.
    assert found.expanded == 1


def test_a_task_no_program_reaches_is_planned_as_none_with_its_abstraction() -> None:
    task = read_task("pick", {"name": {"type": "string"}}, GRASPED)
    found = plan({"say": _speaking()["say"]}, task, depth=3)
    assert found.program is None
    assert (found.strong, found.uncovered) == (False, ())
    assert found.abstraction is not None


@pytest.mark.parametrize(
    ("inputs", "constants", "written"),
    [
        (
            {
                "o": {
                    "type": "object",
                    "properties": {"name": {"type": "string"}},
                    "required": ["name"],
                }
            },
            {},
            "o.name",
        ),
        ({}, {"say": {"text": "hi"}}, "'hi'"),
    ],
    ids=["an-input-s-field", "a-constant-the-task-fixes"],
)
def test_a_plan_writes_an_input_s_field_and_a_constant_where_the_argument_takes_them(
    inputs: dict[str, Any], constants: dict[str, Any], written: str
) -> None:
    task = read_task("say", inputs, UTTERED, constants=constants)
    found = plan({"say": _speaking()["say"]}, task)
    assert found.program is not None
    assert render(found.program) == f"c1 = say(text={written})\nreturn c1.utterance_id"


def test_each_binding_and_retry_a_program_rests_on_is_named_wherever_it_stands() -> None:
    """A field of a result read closed rests on that reading wherever the call taking it stands,
    in an error block and on each side of a test, and each retry rests on its annotations."""
    look = read_contract(
        {
            "name": "look",
            "inputSchema": {"type": "object"},
            "outputSchema": {
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "required": ["x"],
            },
        },
        closed_results=True,
    )
    take = read_contract(
        {
            "name": "t",
            "inputSchema": {
                "type": "object",
                "properties": {"a": {"type": "string"}},
                "required": ["a"],
            },
            "annotations": {"idempotentHint": True},
        }
    )
    x = (("a", Ref("c1", ("x",))),)

    def taking(result: str) -> Block:
        return Block((Call("t", x, result),), Stop(Ref("q")))

    block = Block(
        (
            Call("look", (), "c1"),
            Call("t", x, "c2", retry=True),
            Call("t", x, "c3", retry=True, on_error=taking("c4")),
        ),
        Branch(Ref("c1"), "", "", taking("c5"), taking("c6"), values=("v",)),
    )
    read = "c1.x -> t.a, from the output of look read closed"
    retried = [
        "retry t: the annotations of t, a hint its server gives",
        "retry t: an error of t is transient within 8 attempts",
    ]
    assert _assumed(block, None, {"look": look, "t": take}) == [
        read,
        *retried,
        read,
        *retried,
        read,
        read,
        read,
    ]
    # Under mined types holding no observation, each binding rests on none, in every block.
    unseen = "c1.x -> t.a, resting on no observation"
    assert _assumed(block, Types({}), {"look": look, "t": take}) == [
        unseen,
        read,
        *retried,
        unseen,
        read,
        *retried,
        unseen,
        read,
        unseen,
        read,
        unseen,
        read,
    ]


def _searched(tools: dict[str, Any], task: Task) -> tuple[Any, Any]:
    """Return the search of a task no program answers on every path, and its start."""
    found = []

    def read(search: Any, start: Any, *_: object) -> None:
        found.append((search, start))

    with pytest.MonkeyPatch.context() as patched:
        rebind(patched, "_ranked", read)
        plan(tools, task)
    return found[0]


def test_a_call_more_of_a_weak_program_takes_a_hundredth_off_the_odds_of_its_stop() -> None:
    """Two programs a few cells apart stop as much, so the one making fewer calls ranks first; one
    that stops on no outcome but an error's comes before any other, and one that returns past
    errors alone after every other."""

    def first(*programs: tuple[str, int]) -> int:
        ranks = [
            _rank(_Shares(tuple(map(Fraction, left.split())), ()), called)
            for left, called in programs
        ]
        return ranks.index(min(ranks))

    assert first(("11399/11550", 2), ("61066/61875", 3)) == 0
    assert first(("1/2", 1), ("498/1000", 2)) == 0
    assert first(("1/2", 1), ("497/1000", 2)) == 1
    assert first(("1/2", 1), ("495/1000", 3)) == 0
    assert first(("1/2", 2), ("1/2", 1)) == 1
    assert first(("1/1000", 1), ("0 1", 9), ("0 1/2", 9), ("0", 8)) == 3
    assert first(("1/2 1/2", 1), ("1/2 1/4", 1), ("1 0", 0)) == 1


#: A question taking any text and answered yes or no, and a walk.
_CONFIRMING = {
    "confirm": _closed(
        "confirm",
        {"question": {"type": "string"}},
        {"status": {"enum": ["yes", "no"]}},
        hints={"readOnlyHint": True},
    ),
    "walk": _closed("walk", {"place": {"type": "string"}}, {"status": {"const": "arrived"}}),
}
#: A walk made only past a yes.
_YES_BEFORE_WALKING = {
    "name": "a yes before walking",
    "initial": "unasked",
    "bad": ["refused"],
    "transitions": [
        {
            "from": "unasked",
            "tool": "confirm",
            "result": {"properties": {"status": {"const": "yes"}}},
            "to": "asked",
        },
        {"from": "unasked", "tool": "walk", "to": "refused"},
    ],
}


@pytest.mark.parametrize("depth", range(3, 9))
def test_a_question_whose_answer_a_guard_reads_is_asked_once_whatever_the_bound(
    depth: int,
) -> None:
    """An answer is text, and the question takes any text: past a call the search calls on
    before it tests the guard, so the first program it finds asks again on each answer, once for
    each step the bound adds, and tests the last. The program within fewer steps asks once and
    stops on as much."""
    task = read_task("walk", {"place": {"type": "string"}}, {"const": "arrived"})
    found = plan(_CONFIRMING, task, policies=[read_policy(_YES_BEFORE_WALKING)], depth=depth)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = confirm(question=place)\n"
        "if c1.status in ('yes',):\n"
        "    c2 = walk(place=place)\n"
        "    return c2.status\n"
        "else:\n"
        "    stop(c1.status)"
    )


@pytest.mark.parametrize("hints", [{"readOnlyHint": True}, {}], ids=["read-only", "acting"])
@pytest.mark.parametrize("depth", [4, 5, 6])
def test_a_call_whose_result_a_guard_reads_is_made_once_whatever_the_bound(
    hints: dict[str, bool], depth: int
) -> None:
    """`read_order` returns the order it was given beside its kind, and a refund follows only a
    sale: the first program at a bound reads the order again on the one it read, once for each
    step the bound adds, a call that may act each time where the tool declares no
    `readOnlyHint`. The program within fewer steps reads it once."""
    order, amount = {"type": "string", "pattern": "^[a-f0-9]{4}$"}, {"type": "number"}
    tools = {
        "read_order": _closed(
            "read_order",
            {"order_id": order},
            {"order_id": order, "kind": {"enum": ["gift", "sale"]}},
            hints=hints,
        ),
        "refund": _closed("refund", {"order_id": order}, {"amount": amount}),
    }
    sales = {
        "name": "a refund of a sale",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {
                "from": "start",
                "tool": "read_order",
                "result": {"properties": {"kind": {"const": "sale"}}, "required": ["kind"]},
                "to": "sale",
            },
            {"from": "start", "tool": "refund", "to": "violated"},
        ],
    }
    task = read_task("refund", {"order_id": order}, amount)
    found = plan(tools, task, policies=[read_policy(sales)], depth=depth)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = read_order(order_id=order_id)\n"
        "if c1.kind in ('sale',):\n"
        "    c2 = refund(order_id=order_id)\n"
        "    return c2.amount\n"
        "else:\n"
        "    stop(c1.kind)"
    )


#: A detection by a label, a question on what it found, and a grasp taking any text.
_LABELED = {
    "detect": _closed(
        "detect",
        {"label": {"type": "string"}},
        {"object_id": {"type": "string", "pattern": "^obj_[0-9]+$"}},
        hints={"readOnlyHint": True},
    ),
    "confirm": _closed(
        "confirm",
        {"object_id": {"type": "string", "pattern": "^obj_[0-9]+$"}},
        {"status": {"enum": ["yes", "no"]}},
        hints={"readOnlyHint": True},
    ),
    "grasp": _closed(
        "grasp",
        {"object_id": {"type": "string"}},
        {"grasp_id": {"type": "string", "pattern": "^g_[0-9]$"}},
    ),
}
#: A grasp made only past a yes, one instance for every object.
_YES_BEFORE_GRASPING = {
    "name": "a yes before grasping",
    "initial": "unasked",
    "bad": ["refused"],
    "transitions": [
        {
            "from": "unasked",
            "tool": "confirm",
            "result": {"properties": {"status": {"const": "yes"}}},
            "to": "asked",
        },
        {"from": "unasked", "tool": "grasp", "to": "refused"},
    ],
}


@pytest.mark.parametrize("depth", range(4, 9))
def test_a_flow_with_only_holds_a_grasp_to_the_object_detected_at_every_bound(depth: int) -> None:
    """A label is any text, and the grasp takes any: with nothing holding the grasp to a detection,
    the plan confirms the object it detected and grasps the label, a value read before it, every
    link proven under a policy naming no `per`. A flow rule with `only` holds `grasp.object_id`
    to `detect`, and the plan grasps the object it detected and confirmed at every bound."""
    task = read_task(
        "pick", {"label": {"type": "string"}}, {"type": "string", "pattern": "^g_[0-9]$"}
    )
    policies = [read_policy(_YES_BEFORE_GRASPING)]
    detected = (
        "c1 = detect(label=label)\n"
        "c2 = confirm(object_id=c1.object_id)\n"
        "if c2.status in ('yes',):\n"
        "    c3 = grasp(object_id={})\n"
        "    return c3.grasp_id\n"
        "else:\n"
        "    stop(c2.status)"
    )
    if depth == 6:
        bare = plan(_LABELED, task, policies=policies, depth=depth)
        assert bare.program is not None
        assert render(bare.program) == detected.format("label")
    only = read_flow(
        {
            "name": "a grasp of a detected object",
            "sink": {"tool": "grasp", "argument": "object_id"},
            "sources": ["detect"],
            "only": True,
        }
    )
    held = plan(_LABELED, task, policies=policies, flows=[only], depth=depth)
    assert held.program is not None
    assert render(held.program) == detected.format("c1.object_id")


def test_a_return_counts_past_each_goal_before_the_one_it_lies_in() -> None:
    """With goals in an order, a return counts past each goal before the one it lies in, at the
    errors on the way: a field in the goal its cells lie inside, and one past a test of its
    members in the goal holding each member."""
    early, late = {"type": "string", "pattern": "^x"}, {"type": "string", "pattern": "^y"}
    tools = {
        "f": _closed("f", {}, {"a": early, "c": late}, required=["c"]),
        "g": _closed("g", {}, {"s": {"enum": ["x", "y"]}}),
    }
    search, start = _searched({"f": tools["f"]}, read_task("t", {}, early, fallbacks=[late]))
    call = Call("f", (), "c1")
    first, later = Block((), Return(Ref("c1", ("a",)))), Block((), Return(Ref("c1", ("c",))))
    keyed = Block((call,), Branch(Ref("c1"), "", "", first, later, key="a"))
    assert _left(search, start, keyed) == _Shares((Fraction(0),), ((Fraction(1, 2),),))
    assert _left(search, start, Block((call,), later.end)).past == ((Fraction(1),),)
    # A return in an error block counts at the error that leads to it.
    erring = replace(call, on_error=Block((Call("f", (), "c2"),), Return(Ref("c2", ("c",)))))
    assert _left(search, start, Block((erring,), first.end)).past == (
        (Fraction(0),),
        (Fraction(1),),
    )
    members = read_task("t", {}, {"const": "x"}, fallbacks=[{"const": "y"}])
    search, start = _searched({"g": tools["g"]}, members)
    told, stop = Ref("c1", ("s",)), Block((), Stop(Ref("c1", ("s",))))
    asked = Call("g", (), "c1")
    for value, past in (("x", 0), ("y", Fraction(1, 2))):
        tested = Branch(told, "", "", Block((), Return(told)), stop, values=(value,))
        assert _left(search, start, Block((asked,), tested)).past == ((past,),)
    # A value an argument's test holds lies where its cells do, the test telling no members.
    taking = {**tools, "h": _closed("h", {"v": late}, {"r": late})}
    search, start = _searched(taking, read_task("t", {}, early, fallbacks=[late]))
    kept, stop = Ref("c1", ("c",)), Block((), Stop(Ref("c1", ("c",))))
    tested = Branch(kept, "h", "v", Block((), Return(kept)), stop)
    assert _left(search, start, Block((call,), tested)).past == ((Fraction(1),),)
    # Past each goal before the one it lies in, of three; a task of one goal counts none.
    middle = {"type": "string", "pattern": "^w"}
    three = read_task("t", {}, early, fallbacks=[middle, late])
    reading = {"f": _closed("f", {}, {"a": early, "b": middle, "c": late}, required=["b", "c"])}
    search, start = _searched(reading, three)
    for field, past in (("a", (0, 0)), ("b", (1, 0)), ("c", (1, 1))):
        returned = Block((call,), Return(Ref("c1", (field,))))
        assert _left(search, start, returned).past == (tuple(map(Fraction, past)),)
    search, start = _searched(reading, read_task("t", {}, early))
    assert _left(search, start, Block((call,), later.end)) == _Shares((Fraction(0),))


def test_a_program_taking_every_step_of_its_bound_is_searched_for_again_down_to_one() -> None:
    """Where the program found takes every step of its bound, the opening is searched again within
    the steps of the program kept less one, down to one step and not to none, the shorter kept
    where it ranks no worse; where it takes fewer, the opening is not searched again."""
    early, late = {"type": "string", "pattern": "^x"}, {"type": "string", "pattern": "^y"}
    tools = {"f": _closed("f", {}, {"a": early, "c": late}, required=["c"])}
    search, start = _searched(tools, read_task("t", {}, early, fallbacks=[late]))
    call = Call("f", (), "c1")
    shorter, later = Block((call,), Return(Ref("c1", ("a",)))), Block((), Return(Ref("c1", ("c",))))
    keyed = Block((call,), Branch(Ref("c1"), "", "", Block((), shorter.end), later, key="a"))
    asked: list[int] = []

    def opening(bound: int) -> Block | None:
        asked.append(bound)
        return shorter if bound == 1 else None

    kept, rank = _shortest(search, start, opening, (2, keyed), lambda program: program)
    assert (kept, rank, asked) == (shorter, _rank(_left(search, start, shorter), 1), [1])
    asked.clear()
    assert _shortest(search, start, opening, (3, keyed), lambda program: program)[0] == keyed
    assert asked == []


def test_a_rank_reads_no_return_past_a_goal_where_a_count_of_errors_has_none() -> None:
    """A count of errors no return comes to returns none past a goal, and a task of one goal ranks
    no later goal."""
    half = Fraction(1, 2)
    assert _rank(_Shares((Fraction(0), half), ((half,),)), 0) == (
        Fraction(0),
        (Fraction(1),),
        0,
        ((half, (Fraction(0),)),),
    )
    assert _rank(_Shares((half,)), 0) == (Fraction(1), (), 0, ())


def test_a_program_leaves_the_share_of_the_outcomes_its_stops_end() -> None:
    """A text is in one of four cells, starting with a, b, g or none of them. Each test parts those
    its value still may lie in, one of a key or of members parts the outcomes in half, and a stop
    counts beside the others as many errors lead to."""
    tools = {
        "bare": _closed("bare", {"on": _starting("^b")}, {"o": _starting("^b")}),
        "send": _closed("send", {"to": _starting("^[ab]")}, {"sent": _starting("^[ag]")}),
    }
    task = read_task("t", {"text": {"type": "string"}}, _starting("^g"))
    search, start = _searched(tools, task)
    text, sent = Ref("text"), Ref("c1", ("sent",))
    stop, done = Block((), Stop(text)), Block((), Return(sent))

    def left(program: Block) -> list[str]:
        return [str(share) for share in _left(search, start, program).left]

    def tested(ref: Ref, tool: str, argument: str, then: Block, otherwise: Block) -> Block:
        return Block((), Branch(ref, tool, argument, then, otherwise))

    assert len(dict(start.refs)[text]) == 4
    assert left(done) == ["0"]
    assert left(stop) == ["1"]
    assert left(tested(text, "send", "to", done, stop)) == ["1/2"]
    assert left(tested(text, "bare", "on", done, stop)) == ["3/4"]
    # Past the first test the value lies in the cells of the side: b in one of a and b, then in
    # none of those left, where no outcome ends.
    inner = tested(text, "bare", "on", done, stop)
    assert left(tested(text, "send", "to", inner, done)) == ["1/4"]
    assert left(tested(text, "send", "to", done, inner)) == ["1/2"]
    # `sent` is in one of two cells, one of them in `send`'s own argument.
    call = Call("send", (("to", text),), "c1")
    again = Block((call,), Branch(sent, "send", "to", done, stop))
    assert left(again) == ["1/2"]
    # None of them is in `bare`'s.
    assert left(Block((call,), Branch(sent, "bare", "on", done, stop))) == ["1"]
    for half in (Branch(sent, "", "", done, stop, values=("g",)), Branch(sent, "", "", done, stop)):
        assert left(Block((call,), half)) == ["1/2"]
    # An error block's stops are counted by the errors that lead to each.
    twice = Block((replace(call, on_error=stop),), Stop(text))
    erring = replace(call, on_error=Block(twice.calls, Branch(text, "send", "to", done, stop)))
    assert left(Block((erring,), Return(sent))) == ["0", "1/2", "1"]
    assert left(Block((erring,), Stop(text))) == ["1", "1/2", "1"]


def test_a_call_whose_error_ends_the_run_counts_its_share_past_the_errors_on_the_way() -> None:
    """Each error the run may end in takes the outcomes that come to it, one error past those on
    the way: two in a row take twice as many, and one in an error block counts one error more."""
    tools = {"count": _counting({})}
    search, start = _searched(tools, read_task("how many", {}, {"type": "integer"}))
    bare, again = Call("count", (), "c1"), Call("count", (), "c2")
    returned = Return(Ref("c1", ("n",)))
    assert [str(share) for share in _left(search, start, Block((bare,), returned)).left] == [
        "0",
        "1",
    ]
    twice = Block((bare, again), returned)
    assert [str(share) for share in _left(search, start, twice).left] == ["0", "2"]
    inner = replace(bare, on_error=Block((again,), Return(Ref("c2", ("n",)))))
    blocked = Block((inner,), returned)
    assert [str(share) for share in _left(search, start, blocked).left] == ["0", "0", "1"]


def test_a_stop_among_members_is_named_at_them_only_past_a_member_test_on_its_value() -> None:
    """The members are examples of a stop on the value tested, on the side among them, past no
    call: not past a key test or an argument's, nor a side calling on first."""
    held, other = Ref("c1", ("o",)), Block((), Return(Ref("c1")))
    stopped = Block((), Stop(held))
    among = Branch(held, "", "", stopped, other, (None,))
    assert _among(among, "then") == Uncovered("then", "c1.o", (None,), 0)
    assert _among(Branch(held, "", "", stopped, other, key="a"), "then") is None
    assert _among(Branch(held, "f", "p", stopped, other), "then") is None
    called = Block((Call("f", (), "c2"),), Stop(held))
    assert _among(Branch(held, "", "", called, other, (None,)), "then") is None


def test_a_test_of_members_written_negated_tells_the_same_test_written_plain() -> None:
    """Past `c1.o not in (None,)`, the side where it fails knows `c1.o in (None,)` holds: the two
    are one test, written each way."""
    record = {"type": "object", "properties": {"a": _starting("^x")}, "required": ["a"]}
    either = {"anyOf": [{"type": "null"}, record]}
    output = {"type": "object", "properties": {"o": either}, "required": ["o"]}
    spec = {"name": "f", "inputSchema": {"type": "object"}, "outputSchema": output}
    tools = {"f": read_contract(spec)}
    search, start = _searched(tools, read_task("t", {}, _starting("^x")))
    test = next(one for one in search.openings(tools["f"]) if one.members)
    held, field = Ref("c1", ("o",)), Ref("c1", ("o", "a"))
    returned = Block((), Return(field))
    plain = Block((), Branch(held, "", "", Block((), Stop(held)), returned, (None,)))
    program = Block((Call("f", (), "c1"),), _branch(test, held, returned, plain))
    once = _read_once(program, _Known(dict(search.held(start)), {}, {}, {}, {}), search)
    assert render(once) == (
        "c1 = f()\nif c1.o not in (None,):\n    return c1.o.a\nelse:\n    stop(c1.o)"
    )


def test_a_program_stopping_on_part_of_what_another_stops_on_is_returned() -> None:
    """`rate` takes a ref starting with c, and `find` one starting with e, for what `rate` may
    take. The program looking the ref up stops on every ref the one testing it for `rate` alone
    does, but those looked up well: its second stop, on what `find` returned, is no more left."""
    tools = {
        "find": _closed("find", {"by": _starting("^e")}, {"at": _starting("^[cx]")}),
        "rate": _closed("rate", {"of": _starting("^c")}, {"rated": GREETING}),
    }
    task = read_task("rate", {"ref": {"type": "string"}}, GREETING)
    found = plan(tools, task, depth=4)
    assert found.program is not None
    assert render(found.program) == (
        "if ref in find.by:\n"
        "    c1 = find(by=ref)\n"
        "    if c1.at in rate.of:\n"
        "        c2 = rate(of=c1.at)\n"
        "        return c2.rated\n"
        "    else:\n"
        "        stop(c1.at)\n"
        "else:\n"
        "    if ref in rate.of:\n"
        "        c1 = rate(of=ref)\n"
        "        return c1.rated\n"
        "    else:\n"
        "        stop(ref)"
    )


def test_the_calls_a_program_makes_are_those_of_its_longest_path_no_error_takes() -> None:
    """A call in an error block is on no such path, and of a test's sides the one calling more is
    read."""
    made = Call("t", (), "c1")
    erring = Call("t", (), "c2", on_error=Block((made, made, made), Return(Ref("c1"))))
    sides = Block((made,), Return(Ref("c1"))), Block((made, made), Return(Ref("c1")))
    assert _called(Block((), Stop(Ref("x")))) == 0
    assert _called(Block((erring,), Branch(Ref("x"), "", "", *sides, values=("v",)))) == 3
    assert _called(Block((erring,), Branch(Ref("x"), "", "", *sides[::-1], values=("v",)))) == 3


def test_a_stop_holding_no_cells_hands_none_to_the_stop_beside_it() -> None:
    """A renumbered copy's stops hold what the original's held, none for one that held none, and
    a stop paired with one holding none keeps its own."""
    covered, bare = Stop(Ref("a")), Stop(Ref("b"))
    erred, copied = Block((), covered), Block((), Stop(Ref("a")))
    new = Block((Call("t", (), "c1", on_error=copied),), Stop(Ref("b")))
    stops = {id(covered): frozenset({1})}
    _carry(Block((Call("t", (), "c9", on_error=erred),), bare), new, stops)
    assert [stops[id(copied.end)], stops[id(new.end)]] == [frozenset({1}), frozenset()]
    paired = {id(covered): frozenset({2})}
    _pair_stops(erred, Block((), Stop(Ref("a"))), paired)
    assert paired[id(covered)] == frozenset({2})


def _bare(result: str) -> Call:
    return Call("t", (), result)


def test_each_call_whose_result_nothing_reads_is_found_wherever_it_stands() -> None:
    sides = Branch(
        Ref("x"),
        "",
        "",
        Block((_bare("c6"),), Return(Ref("x"))),
        Block((_bare("c7"),), Return(Ref("x"))),
        values=("v",),
    )
    erring = Call("t", (), "c2", on_error=Block((_bare("c3"),), Return(Ref("x"))))
    looped = For(Ref("xs"), "x", Block((_bare("c4"),), Next()), Block((_bare("c5"),), sides))
    assert _unread(Block((_bare("c1"), erring), looped)) == [
        (("call", 0),),
        (("call", 1),),
        (("error", 1), ("call", 0)),
        (("body", 0), ("call", 0)),
        (("after", 0), ("call", 0)),
        (("after", 0), ("then", 0), ("call", 0)),
        (("after", 0), ("else", 0), ("call", 0)),
    ]


def test_a_pruned_program_drops_each_call_nothing_reads_and_keeps_a_retry_s_parts() -> None:
    """The last call nothing reads is dropped too; a retry keeps its flag and its error block,
    whose two equal sides are joined, their stops paired."""
    stop_a, stop_b = Stop(Ref("q")), Stop(Ref("q"))
    sides = Branch(Ref("x"), "", "", Block((), stop_a), Block((), stop_b), values=("v",))
    retried = Call("t", (), "c1", retry=True, on_error=Block((), sides))
    stops = {id(stop_a): frozenset({1}), id(stop_b): frozenset({2})}
    pruned = _prune(Block((retried, _bare("c2")), Return(Ref("c1"))), stops, frozenset())
    joined = Call("t", (), "c1", retry=True, on_error=Block((), stop_a))
    assert pruned == Block((joined,), Return(Ref("c1")))
    assert stops[id(stop_a)] == frozenset({1, 2})


def _reads_of(result: str, *reads: str) -> Call:
    return Call("t", tuple((f"a{at}", Ref(read)) for at, read in enumerate(reads)), result)


def _on_x(then: Block, otherwise: Block, key: str = "") -> Branch:
    return Branch(Ref("x"), "", "", then, otherwise, values=() if key else ("v",), key=key)


def test_a_call_before_a_test_may_move_into_the_branch_alone_reading_it() -> None:
    """A call a later call reads stays, as one every path of both branches reads does; one only a
    branch reads may move into it, and one nothing reads into either."""
    then = Block((_reads_of("d1", "c1", "c3", "c4"),), Return(Ref("x")))
    block = Block(
        (_reads_of("c1"), _reads_of("c2", "c1"), _reads_of("c3"), _reads_of("c4")),
        _on_x(then, Block((_reads_of("d2", "c3"),), Return(Ref("x")))),
    )
    assert _sinkable(block) == [
        ((("call", 1),), "then"),
        ((("call", 1),), "else"),
        ((("call", 3),), "then"),
    ]


@pytest.mark.parametrize(
    ("side", "moves"),
    [
        (Block((), Return(Ref("c1"))), False),
        (Block((), Return(Ref("x"))), True),
        (Block((_reads_of("d1", "c1"),), _on_x(Block((), Next()), Block((), Next()))), False),
        (Block((), _on_x(Block((), Return(Ref("c1"))), Block((), Return(Ref("x"))))), True),
        (Block((), _on_x(Block((), Return(Ref("x"))), Block((), Return(Ref("c1"))))), True),
        (Block((), _on_x(Block((), Return(Ref("c1"))), Block((), Return(Ref("c1"))))), False),
        (
            Block(
                (), Branch(Ref("c1"), "", "", Block((), Next()), Block((), Next()), values=("v",))
            ),
            False,
        ),
        (Block((), For(Ref("xs"), "y", Block((), Return(Ref("c1"))), Block((), Next()))), False),
    ],
    ids=["reads", "spares", "calls", "then", "else", "each", "tests", "loops"],
)
def test_a_call_both_branches_read_moves_into_both_where_a_path_spares_it(
    side: Block, *, moves: bool
) -> None:
    """Each side is taken beside one that reads the call on a path, and each way round."""
    reads = Block((), _on_x(Block((), Return(Ref("c1"))), Block((), Return(Ref("c1")))))
    read = "c1" in _reads(side)
    for then, otherwise in ((side, reads), (reads, side)):
        block = Block((_reads_of("c1"),), _on_x(then, otherwise))
        here = [which for at, which in _sinkable(block) if at == (("call", 0),)]
        assert here == (
            (["both"] if moves else []) if read else ["else" if then is side else "then"]
        )
        if here == ["both"]:
            made = Block((_reads_of("c1"), *then.calls), then.end)
            also = Block((_reads_of("c1"), *otherwise.calls), otherwise.end)
            assert _changed(block, (("call", 0),), _sunk("both")) == Block((), _on_x(made, also))


def _ways(block: Block, made: tuple[Call, ...] = ()) -> Iterator[tuple[tuple[Call, ...], str]]:
    """Yield each path: the calls it makes, and the variable it returns."""
    made += block.calls
    if isinstance(block.end, Branch):
        yield from _ways(block.end.then, made)
        yield from _ways(block.end.otherwise, made)
    elif isinstance(block.end, Return):
        yield made, block.end.ref.variable


def test_a_path_makes_no_call_it_does_not_read_past_the_tests_that_decide_it() -> None:
    """Three calls are made at once before tests of another value, each path returning one of them
    or none: once each is moved as far as it goes, a path makes the one call it returns."""
    rng = random.Random(0)

    def below(depth: int) -> Block:
        if depth and rng.random() < 0.8:
            return Block((), _on_x(below(depth - 1), below(depth - 1)))
        return Block((), Return(Ref(rng.choice(("c1", "c2", "c3", "x")))))

    for _ in range(200):
        end = _on_x(below(3), below(3))
        returned = [variable for _, variable in _ways(Block((), end))]
        calls = tuple(_reads_of(c) for c in ("c1", "c2", "c3") if c in returned)
        moved = _test_first(Block(calls, end), lambda _: None)
        assert [variable for _, variable in _ways(moved)] == returned
        for made, variable in _ways(moved):
            assert {call.result for call in made} == {variable} - {"x"}


@pytest.mark.parametrize("depth", [5, 6, 7, 8])
def test_a_robot_says_why_it_did_not_grasp_past_what_kept_it_from_it(depth: int) -> None:
    """Asked to grasp or say why not, it speaks once the grasp missed or a person said no."""
    cup = {"type": "string", "pattern": "^cup_[0-9]$"}
    takes = {"object_id": cup}

    def tool(name: str, given: dict[str, Any], field: str, *said: str) -> dict[str, Contract]:
        record = {"type": "object", "properties": given, "required": [*given]}
        gives = {"type": "object", "properties": {field: {"enum": [*said]}}, "required": [field]}
        return {name: read_contract({"name": name, "inputSchema": record, "outputSchema": gives})}

    tools = {
        **tool("ask", takes, "answer", "yes", "no"),
        **tool("grasp", takes, "status", "held", "missed"),
        **tool("say", {"text": {"type": "string"}}, "spoken", "spoken"),
    }
    yes = {"properties": {"answer": {"const": "yes"}}, "required": ["answer"]}
    asked = {
        "name": "a grasp needs a yes",
        "per": "object_id",
        "initial": "unasked",
        "bad": ["unallowed"],
        "transitions": [
            {"from": "unasked", "tool": "ask", "result": yes, "to": "allowed"},
            {"from": "unasked", "tool": "grasp", "to": "unallowed"},
        ],
    }
    inputs = {"obj": cup, "sorry": {"type": "string"}}
    task = read_task("t", inputs, {"enum": ["held"]}, fallbacks=[{"enum": ["spoken"]}])
    found = plan(tools, task, depth=depth, policies=[read_policy(asked)])
    assert found.program is not None
    assert found.strong
    ways = {tuple(call.tool for call in made) for made, _ in _ways(found.program)}
    assert ways == {("ask", "say"), ("ask", "grasp"), ("ask", "grasp", "say")}


def test_a_call_may_move_into_a_branch_wherever_its_test_stands() -> None:
    inner = Block(
        (_reads_of("c9"),),
        _on_x(Block((_reads_of("d9", "c9"),), Return(Ref("x"))), Block((), Return(Ref("x")))),
    )
    block = Block(
        (_reads_of("c0"), Call("t", (), "c1", on_error=inner)),
        _on_x(Block((), For(Ref("xs"), "y", inner, inner)), inner),
    )
    assert _sinkable(block) == [
        ((("call", 0),), "then"),
        ((("call", 0),), "else"),
        ((("call", 1),), "then"),
        ((("call", 1),), "else"),
        ((("error", 1), ("call", 0)), "then"),
        ((("then", 0), ("body", 0), ("call", 0)), "then"),
        ((("then", 0), ("after", 0), ("call", 0)), "then"),
        ((("else", 0), ("call", 0)), "then"),
    ]
    looped = Block((Call("t", (), "c1", on_error=inner),), For(Ref("xs"), "y", inner, inner))
    assert _sinkable(looped) == [
        ((("error", 0), ("call", 0)), "then"),
        ((("body", 0), ("call", 0)), "then"),
        ((("after", 0), ("call", 0)), "then"),
    ]


def test_a_call_moved_into_a_branch_keeps_the_test_by_its_key() -> None:
    block = Block(
        (_reads_of("c1"),),
        _on_x(Block((_reads_of("d1", "c1"),), Return(Ref("x"))), Block((), Return(Ref("x"))), "k"),
    )
    moved = Block(
        (),
        _on_x(
            Block((_reads_of("c1"), _reads_of("d1", "c1")), Return(Ref("x"))),
            Block((), Return(Ref("x"))),
            "k",
        ),
    )
    assert _changed(block, (("call", 0),), _sunk("then")) == moved


def test_a_tool_a_later_tool_s_result_makes_callable_is_reached_past_one_called_already() -> None:
    """`beta` needs what `gamma` returns, and comes before it by name, past `alpha`, which the
    first pass already found callable: the next pass reaches it, and the plan calls it."""
    ys = {"type": "string", "pattern": "^y"}
    tools = {
        "alpha": _closed("alpha", {}, {"x": {"type": "integer"}}),
        "beta": _closed("beta", {"y": ys}, {"g": GRASPED}),
        "gamma": _closed("gamma", {}, {"y": ys}),
    }
    found = plan(tools, read_task("g", {}, GRASPED))
    assert found.program is not None
    assert render(found.program) == "c1 = gamma()\nc2 = beta(y=c1.y)\nreturn c2.g"


def test_the_goal_needs_each_tool_whose_result_feeds_a_required_argument_no_input_fills() -> None:
    """`g` meets the goal; an input fills its `c`, `fx` and `fa` its other required arguments,
    `fa` twice, and `fb` only an optional one: `g`, `fx` and `fa` are needed, not `fb`."""

    def tool(
        name: str, inputs: dict[str, Any], required: list[str], output: dict[str, Any]
    ) -> Contract:
        return read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": inputs, "required": required},
                "outputSchema": {"type": "object", "properties": output, "required": [*output]},
            }
        )

    c, x, a, b, g = ({"type": "string", "pattern": f"^{key}"} for key in "cxabg")
    arguments = {"c": c, "x": x, "a": a, "a2": a, "b": b}
    contracts = {
        "g": tool("g", arguments, ["c", "x", "a", "a2"], {"out": g}),
        "fx": tool("fx", {}, [], {"x": x}),
        "fa": tool("fa", {}, [], {"a": a}),
        "fb": tool("fb", {}, [], {"b": b}),
        "other": tool("other", {}, [], {"o": {"type": "integer"}}),
    }
    assert _needed(contracts, read_task("g", {"c": c}, g)) == {"g", "fx", "fa"}


def test_a_guard_a_test_can_read_is_one_a_tool_s_listed_result_takes() -> None:
    """A transition reading no result, one read by a hint, and one whose result lists no values
    give no guard; the two past them reading `ask`'s listed status give one."""
    listed = {"properties": {"status": {"enum": ["yes"]}}, "required": ["status"]}
    policy = read_policy(
        {
            "name": "asked",
            "initial": "s",
            "bad": [],
            "transitions": [
                {"from": "s", "tool": "ask", "to": "t"},
                {"from": "s", "hint": "readOnlyHint", "result": listed, "to": "s"},
                {
                    "from": "s",
                    "tool": "ask",
                    "result": {"properties": {"n": {"minimum": 1}}},
                    "to": "s",
                },
                {"from": "s", "tool": "ask", "result": listed, "to": "s"},
                {"from": "t", "tool": "ask", "result": listed, "to": "s"},
            ],
        }
    )
    found = _guards([policy])
    assert list(found) == ["ask"]
    assert [guard.tests for guard in found["ask"]] == [((("status",), ("yes",)),)]


#: A strong program of two calls under mined types, `f`'s result untyped: with an input typed
#: as `h.v` beside one typed as `g.v` (Guo et al. 2022), and with an input no observation types.
_MINED = {
    "typed-inputs": (
        {"p": "^a", "q": "^b"},
        {"f": ("", "^b"), "g": ("^b", "^g"), "h": ("^a", "^g")},
        [
            {"inputs": {"p": "shared-0"}},
            {"tool": "g", "arguments": {"v": "shared-0"}, "result": {"o": "r0"}},
            {"inputs": {"q": "shared-1"}},
            {"tool": "h", "arguments": {"v": "shared-1"}, "result": {"o": "r1"}},
        ],
        "c1 = f(v=p)\nc2 = g(v=c1.o)\nreturn c2.o",
    ),
    "untyped-input": (
        {"q": "^b"},
        {"f": ("", "^b"), "g": ("^b", "^g"), "k": (None, "^b")},
        [
            {"tool": "k", "arguments": {"v": 5000}, "result": {"o": "b-shared"}},
            {"tool": "g", "arguments": {"v": "b-shared"}, "result": {"o": "g0"}},
        ],
        "c1 = f(v=q)\nc2 = g(v=c1.o)\nreturn c2.o",
    ),
}


@pytest.mark.parametrize("case", list(_MINED))
def test_a_failure_under_mined_types_is_not_taken_for_a_state_holding_an_input_for_a_result(
    case: str,
) -> None:
    # A state holding an input and one holding `f`'s untyped result hold the same cells, and
    # the types tell them apart: the memo keys each by the slot `agree` reads, its kind among
    # them, so the search finds what a search remembering no failure finds.
    held, listed, observed, written = _MINED[case]

    def pattern(text: str | None) -> dict[str, Any]:
        return {"type": "integer"} if text is None else {"type": "string", "pattern": text}

    tools = {
        name: read_contract(
            {
                "name": name,
                "inputSchema": {
                    "type": "object",
                    "properties": {"v": pattern(taken)},
                    "required": ["v"],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {"o": pattern(given)},
                    "required": ["o"],
                },
            }
        )
        for name, (taken, given) in listed.items()
    }
    task = read_task("t", {name: pattern(text) for name, text in held.items()}, pattern("^g"))
    found = plan(tools, task, depth=2, types=mine(observed, tools), weak=False)
    assert found.strong
    assert found.program is not None
    assert render(found.program) == written


def test_a_test_writes_each_listed_member_but_an_infinity() -> None:
    assert written([float("inf"), 1, float("-inf"), "a"]) == (1, "a")


def test_the_reason_names_each_argument_a_tested_input_fills_and_each_field_past_the_levels() -> (
    None
):
    goal = {"type": "string", "pattern": "^g_[0-9]+$"}
    fields = {"type": "object", "properties": {"p": goal, "q": goal}}
    tools = {
        "g": _closed(
            "g",
            {"a": {"type": "string", "pattern": "^a"}, "b": {"type": "string", "pattern": "^b"}},
            {"out": goal},
        ),
        "h": _closed("h", {}, {"r": _nested("s", "t", below=fields)}),
    }
    task = read_task("g", {"x": {"type": "string"}, "y": {"type": "string"}}, goal)
    found = plan(tools, task, depth=3, weak=False)
    assert found.program is None
    assert found.reason == (
        "no strong program the search writes: no path reached the bound of 3, so no deeper search "
        "finds one from the first 16 bindings of each call the search tries; no tool's result "
        "guarantees a value for g.a, g.b, which a task input fills only under a test; each of "
        "h.r.s.t.p, h.r.s.t.q meets the goal and lies past the 3 levels of a result the search "
        "reads, where a program written elsewhere may read it"
    )


@pytest.mark.parametrize(
    ("inputs", "said"),
    [
        (
            {"name": {"type": "string", "pattern": "^l"}},
            "which a task input fills only under a test",
        ),
        ({"n": {"type": "integer"}}, "which no value the task holds meets" + _may_fix("f.side")),
        ({}, "which no value the task holds meets" + _may_fix("f.side")),
    ],
    ids=["meets", "apart", "none"],
)
def test_the_reason_says_a_task_input_fills_an_argument_only_where_one_meets_it(
    inputs: dict[str, Any], said: str
) -> None:
    # An argument no result fills is filled by a test of a task input into it only where some
    # input meets it: an integer, or no input at all, fills `left|right` under no test.
    sides = {"type": "object", "properties": {"side": {"enum": ["left", "right"]}}}
    goal = {"type": "string", "pattern": "^g"}
    shown = {"type": "object", "properties": {"o": goal}, "required": ["o"]}
    f = read_contract(
        {"name": "f", "inputSchema": sides | {"required": ["side"]}, "outputSchema": shown}
    )
    found = plan({"f": f}, read_task("t", inputs, goal), depth=1, weak=False)
    assert found.reason is not None
    assert found.reason.endswith(f"; no tool's result guarantees a value for f.side, {said}")


def test_the_reason_names_apart_an_argument_a_test_may_fill_and_one_nothing_held_meets() -> None:
    # An integer input meets `f.count` and no string of `f.side`: one is filled under a test, and
    # the other by nothing the task holds.
    taken = {
        "type": "object",
        "properties": {
            "count": {"type": "integer", "minimum": 5},
            "side": {"enum": ["left", "right"]},
        },
        "required": ["count", "side"],
    }
    goal = {"type": "string", "pattern": "^g"}
    shown = {"type": "object", "properties": {"o": goal}, "required": ["o"]}
    f = read_contract({"name": "f", "inputSchema": taken, "outputSchema": shown})
    found = plan({"f": f}, read_task("t", {"n": {"type": "integer"}}, goal), depth=1, weak=False)
    assert found.reason is not None
    assert found.reason.endswith(
        "; no tool's result guarantees a value for f.count, which a task input fills only under a "
        "test; nor for f.side, which no value the task holds meets" + _may_fix("f.side")
    )


def test_the_reason_names_each_argument_nothing_the_task_holds_meets() -> None:
    taken = {
        "type": "object",
        "properties": {"side": {"enum": ["up", "down"]}, "hand": {"enum": ["left", "right"]}},
        "required": ["side", "hand"],
    }
    goal = {"type": "string", "pattern": "^g"}
    shown = {"type": "object", "properties": {"o": goal}, "required": ["o"]}
    f = read_contract({"name": "f", "inputSchema": taken, "outputSchema": shown})
    found = plan({"f": f}, read_task("t", {}, goal), depth=1, weak=False)
    assert found.reason is not None
    assert found.reason.endswith(
        "; no tool's result guarantees a value for f.hand, f.side, which no value the task holds "
        "meets" + _may_fix("f.hand")
    )


def test_a_stop_inside_a_fallback_goal_names_its_members_as_one_goal_of_their_union_does() -> None:
    # The goal of a task naming fallbacks is their union, spelled as the first goal, `g1`, which
    # lists none of the union's strings of `^g2`: a stopped cell holding them names its own.
    f = read_contract(
        {
            "name": "f",
            "inputSchema": {
                "type": "object",
                "properties": {"v": {"type": "string", "pattern": "^g2a"}, "w": {"type": "string"}},
                "required": ["v", "w"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"o": {"enum": ["g1"]}},
                "required": ["o"],
            },
        }
    )
    first, then = {"enum": ["g1"]}, {"type": "string", "pattern": "^g2"}
    examples = []
    for goal, fallbacks in ((first, [then]), ({"anyOf": [first, then]}, [])):
        held = {"x": {"type": "string", "pattern": "^g2b"}, "y": {"type": "string"}}
        task = read_task("t", held, goal, fallbacks=fallbacks, reads=["y"])
        found = plan({"f": f}, task, depth=3)
        assert [stop.where for stop in found.uncovered] == ["else"]
        examples.append(sorted(found.uncovered[0].examples))
    assert examples == [["", "g1", "g2", "g2b"]] * 2


@pytest.mark.left_open
def test_a_stop_inside_a_fallback_valgebra_cannot_compare_names_the_member_found_for_it() -> None:
    # An asserted format is a predicate valgebra cannot compare with the first goal's listing,
    # `g1`, so the listing is not taken for the union's values: the cell of the fallback's
    # addresses names the member drawn for it.
    first, then = {"enum": ["g1"]}, {"type": "string", "format": "email"}
    taken = {
        "type": "object",
        "properties": {"v": {"type": "string", "pattern": "^zz"}, "w": {"type": "string"}},
        "required": ["v", "w"],
    }
    shown = {"type": "object", "properties": {"o": first}, "required": ["o"]}
    f = read_contract(
        {"name": "f", "inputSchema": taken, "outputSchema": shown}, assert_format=True
    )
    task = read_task(
        "t",
        {"x": then, "y": {"type": "string"}},
        first,
        fallbacks=[then],
        reads=["y"],
        assert_format=True,
    )
    addresses, _ = task.preferred[1]
    found = plan({"f": f}, task, depth=3)
    assert [stop.where for stop in found.uncovered] == ["else.else"]
    assert any(addresses.is_valid(value) for value in found.uncovered[0].examples)


def test_each_stop_a_program_leaves_is_named_with_what_it_leaves_wherever_it_stands() -> None:
    """A key test's side lacking the key names the record lacking it, the result's call being
    one made before the tests above, and a stop the search holds no cells for leaves none; a
    side that returns, or calls before it stops, is no stop lacking the key, and a result
    guaranteeing the key shows no record lacking it."""
    count = {"type": "integer"}
    tools = {
        "f": _reading("f", {"type": "object", "properties": {"a": count}}),
        "g": _reading("g", {"type": "object", "properties": {"a": count}, "required": ["a"]}),
    }
    task = read_task("an a", {}, count, stops={"f": {}})
    search = _Search(tools, abstract(predicates(tools, task)), frozenset())

    def keyed(otherwise: Block | None = None) -> Branch:
        then = Block((), Return(Ref("c1", ("a",))))
        return Branch(Ref("c1"), "", "", then, otherwise or Block((), Stop(Ref("c1"))), key="a")

    inner = Branch(Ref("q"), "", "", Block((), keyed()), Block((), Stop(Ref("q"))), values=("v",))
    outer = Branch(Ref("q"), "", "", Block((), keyed()), Block((), inner), values=("v",))
    lacking = ({},)
    assert planner._uncovered(Block((Call("f", (), "c1"),), outer), search) == [
        Uncovered("then.else", "c1", lacking, 0, lacks="a"),
        Uncovered("else.then.else", "c1", lacking, 0, lacks="a"),
        Uncovered("else.else", "q", (), 0),
    ]
    assert planner._lacking(keyed(), search, {"c1": "g"}, "else") == Uncovered(
        "else", "c1", (), 0, lacks="a"
    )
    for side in (Block((), Return(Ref("c1"))), Block((Call("f", (), "c2"),), Stop(Ref("c1")))):
        assert planner._lacking(keyed(side), search, {"c1": "f"}, "else") is None


def test_a_state_reads_a_value_s_inputs_through_every_argument_of_its_call() -> None:
    """`c2` reads `q2` and, twice, `c1`, which reads `q1`: both the inputs the task requires. A
    result read from an input it does not require, or from none, was read from none of them."""
    tools = {"f": _reading("f", {"type": "object", "properties": {"a": NAMED}})}
    search = _Search(
        tools, abstract(predicates(tools, read_task("t", {"q": NAMED}, NAMED))), frozenset()
    )

    def called(state: Any, result: str, **given: str) -> Any:
        bindings = tuple((name, Ref(variable)) for name, variable in given.items())
        return search.after(state, tools["f"], bindings, result)

    both = _State((), frozenset(), 1, reading=frozenset({"q1", "q2"}))
    state = called(called(both, "c1", q="q1"), "c2", a="q2", b="c1", c="c1")
    assert [state.lineage(name) for name in ("q1", "c1", "c2")] == [{"q1"}, {"q1"}, {"q1", "q2"}]
    assert [state.fed(name) for name in ("q1", "c1", "c2")] == [False, False, True]
    assert state.feeding() == {"c2"}
    # An input was read from itself, so it feeds where it is the one required.
    one = called(called(both._replace(reading=frozenset({"q1"})), "c1", a="q1"), "c2", a="q2")
    assert one.feeding() == {"q1", "c1"}
    assert [one.fed(name) for name in ("q1", "q2", "c1", "c2")] == [True, False, True, False]
    apart = called(called(both, "c1", a="q3"), "c2")
    assert [apart.lineage(name) for name in ("q3", "c1", "c2")] == [set(), set(), set()]
    assert called(both._replace(reading=frozenset()), "c1", a="q1").sources == ()


def test_a_call_s_error_leaves_the_states_and_instances_before_it_or_after_it() -> None:
    count = {"type": "integer"}
    tools = {"f": _reading("f", {"type": "object", "properties": {"a": count}})}
    search = _Search(tools, abstract(predicates(tools, read_task("an a", {}, count))), frozenset())
    before = _State(
        (),
        frozenset(),
        1,
        policed=(frozenset({"a"}), frozenset({"p"})),
        instances=(Instances(frozenset({"a"})), None),
    )
    after = ((frozenset({"b"}), frozenset({"q"})), (Instances(frozenset({"b"})), None))
    either = search.either(before, after)
    assert either.policed == (frozenset({"a", "b"}), frozenset({"p", "q"}))
    assert either.instances == (Instances(frozenset({"a", "b"})), None)
    plain = _State((), frozenset(), 1, policed=(frozenset({"a"}),))
    assert search.either(plain, ((frozenset({"b"}),), ())).policed == (frozenset({"a", "b"}),)


def test_the_search_tries_first_the_tools_that_settle_a_held_obligation() -> None:
    """`b`, and `d` by its hint, leave the pending state the search holds; `c` leaves one it
    does not hold, and `a` a held state that owes nothing: those two come after, in order. `e`,
    which the library does not list, enters the pending states."""

    def tool(name: str, hints: dict[str, bool] | None = None) -> Contract:
        output = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
        spec: dict[str, Any] = {
            "name": name,
            "inputSchema": {"type": "object"},
            "outputSchema": output,
        }
        return read_contract({**spec, "annotations": hints} if hints else spec)

    tools = {name: tool(name) for name in "abc"} | {"d": tool("d", {"idempotentHint": True})}
    owed = read_policy(
        {
            "name": "owed",
            "initial": "idle",
            "bad": [],
            "pending": ["pend", "other"],
            "transitions": [
                {"from": "pend", "tool": "b", "to": "idle"},
                {"from": "pend", "hint": "idempotentHint", "to": "idle"},
                {"from": "other", "tool": "c", "to": "idle"},
                {"from": "idle", "tool": "a", "to": "idle"},
                {"from": "idle", "tool": "e", "to": "pend"},
                {"from": "pend", "tool": "e", "to": "other"},
            ],
        }
    )
    task = read_task("n", {}, {"type": "integer"})
    abstraction = abstract(predicates(tools, task, [owed]))
    search = _Search(tools, abstraction, frozenset(), policies=(owed,))
    state = _State((), frozenset(), 1, policed=(frozenset({"pend", "idle"}),))
    assert [contract.name for contract in search.settling(state)] == ["b", "d", "a", "c"]


def test_a_state_s_memo_key_reads_what_each_flow_rule_reads_of_its_values() -> None:
    """With no rule, type or required read, a state's values are read for nothing more; under a
    keyed rule, each value is read for whether the rule holds its origin to it and for the
    argument its source call took at the key."""
    count = {"type": "integer"}
    tools = {"s": _reading("s", {"type": "object", "properties": {"a": count}})}
    abstraction = abstract(predicates(tools, read_task("n", {}, count)))
    rule = read_flow(
        {
            "name": "r",
            "sources": ["s"],
            "sink": {"tool": "s", "argument": "a"},
            "only": True,
            "key": "id",
        }
    )
    state = _State(
        ((Ref("v"), frozenset({1})),),
        frozenset(),
        1,
        origins=(("v", "s"),),
        given=(("v", (("id", Ref("k")),)),),
    )
    assert _Search(tools, abstraction, frozenset()).read(state, state.refs) is None
    ruled = _Search(tools, abstraction, frozenset(), flows=(rule,))
    read = ((False,), (Ref("k"),), None, _Label())
    assert ruled.read(state, state.refs) == {(frozenset({1}), read, None)}


def test_a_flow_rule_reads_each_origin_once_a_search(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two fields of one result have one origin, an input its own, and a state read later holds
    values of the same ones: neither the rules nor what the call was given is read of them again."""
    tools = {"s": _reading("s", {"type": "object", "properties": {"a": NAMED}})}
    abstraction = abstract(predicates(tools, read_task("n", {}, NAMED)))
    rule = read_flow({"name": "r", "sources": ["s"], "sink": {"tool": "s", "argument": "a"}})
    one, two = frozenset({1}), frozenset({2})
    refs = ((Ref("c1", ("v",)), one), (Ref("c1", ("w",)), two), (Ref("x"), one))
    state = _State(refs, frozenset(), 2, origins=(("c1", "s"),))
    asked: list[str | None] = []
    holds = Flow.holds

    def counted(self: Flow, origin: str | None) -> bool:
        asked.append(origin)
        return holds(self, origin)

    given: list[object] = []
    keys = _Search.keys

    def taken(self: Any, bindings: Any) -> Any:
        given.append(bindings)
        return keys(self, bindings)

    monkeypatch.setattr(Flow, "holds", counted)
    monkeypatch.setattr(_Search, "keys", taken)
    search = _Search(tools, abstraction, frozenset(), flows=(rule,))
    tainted, own = ((True,), (), None, _Label()), ((False,), (), None, _Label())
    for held in (refs, refs[:2]):
        kept = {(one, tainted, None), (two, tainted, None), (one, own, None)}
        assert search.read(state, held) == (kept if held is refs else kept - {(one, own, None)})
    assert sorted(map(str, asked)) == ["s", "x"]
    assert given == [(), ()]


def test_a_state_s_failure_memo_keys_on_every_value_a_reader_tells_apart() -> None:
    """A state is keyed on its cells and policy states, each instance, the cells of the values
    not stale where staleness is read, the cells each withdrawing rule names, the inputs required
    that were read, and the calls made to each tool whose call made again a reader tells apart, by
    the cells each value given holds."""
    one, two = frozenset({1}), frozenset({2})
    state = _State(
        ((Ref("v"), one), (Ref("w"), two)),
        frozenset({("tag", (("a", Ref("v")),)), ("look", (("a", Ref("w")),))}),
        1,
        policed=(frozenset({"s"}), frozenset({"t"})),
        stale=frozenset({"v"}),
        withdrawn=(("r", frozenset({"w"})),),
        sources=(("v", frozenset({"q"})),),
        reading=frozenset({"q"}),
        instances=(Instances(frozenset({"s"})), None),
    )
    common = (
        frozenset({one, two}),
        (frozenset({"s"}), frozenset({"t"})),
        ((frozenset({"s"}), frozenset(), False), None),
        frozenset(),
    )
    for stale, old in ((True, frozenset({two})), (False, frozenset())):
        assert state.signature(state.refs, stale=stale) == (
            *common,
            old,
            (frozenset({two}),),
            frozenset(),
        )
    kinds = state.kinds()
    assert state.calls_made(frozenset(), kinds) == Counter()
    assert state.calls_made(frozenset({"tag"}), kinds) == {("tag", (("a", (one, None)),)): 1}


#: A policy pending until `tag` is called twice, the second time on an `a` value.
TAGGED = {
    "name": "tag twice, the a value last",
    "initial": "s0",
    "bad": [],
    "pending": ["s1"],
    "transitions": [
        {"from": "s0", "tool": "tag", "to": "s1"},
        {
            "from": "s1",
            "tool": "tag",
            "arguments": {"properties": {"v": {"type": "string", "pattern": "^a[0-9]+$"}}},
            "to": "s2",
        },
    ],
}


@pytest.mark.parametrize("first", ["p", "q"])
def test_whether_a_program_is_found_does_not_depend_on_the_order_of_the_inputs(first: str) -> None:
    # After `tag(v=p)` the state holds the cells one after `tag(v=q)` holds, but `tag(v=p)` is
    # made and is not made again, which the policy needs last: one fails, the other returns.
    tools = _library(
        {
            "name": "tag",
            "inputSchema": _record_of("v", {"type": "string"}),
            "outputSchema": _record_of("r", NAMED),
            "annotations": {"readOnlyHint": False, "idempotentHint": True},
        }
    )
    a, b = {"type": "string", "pattern": "^a[0-9]+$"}, {"type": "string", "pattern": "^b[0-9]+$"}
    inputs = {"p": a, "q": b} if first == "p" else {"q": b, "p": a}
    found = plan(
        tools, read_task("tag both", inputs, NAMED), depth=2, policies=[read_policy(TAGGED)]
    )
    assert found.program is not None
    assert render(found.program) == "c1 = tag(v=q)\nc2 = tag(v=p)\nreturn c1.r"


def test_a_state_narrows_the_reference_it_holds_and_reads_it() -> None:
    """A reference the state holds is narrowed as that one, though another it holds is equal to
    it, and testing it reads it, for a task requiring it read and for an implicit rule."""
    mine, equal = Ref("x"), Ref("x")
    state = _State(
        ((mine, frozenset({1})), (equal, frozenset({2}))),
        frozenset(),
        1,
        labels=(("x", _Label(tested=frozenset({2}))),),
        reading=frozenset({"x", "q"}),
    )
    narrowed = state.narrowed(mine, frozenset({9}))
    assert narrowed.refs == ((mine, frozenset({9})), (equal, frozenset({2})))
    assert (narrowed.read, narrowed.tested) == (frozenset({"x"}), frozenset({2}))


def test_a_call_that_may_act_leaves_every_value_held_before_it_stale() -> None:
    """After a call that may act, each value held before it is stale beside those stale already,
    in a search with a fresh argument to read them; the call's argument read for a task requiring
    it is read, and the next result's number is one more."""
    count = {"type": "integer"}
    act = read_contract(
        {
            "name": "act",
            "inputSchema": {"type": "object", "properties": {"a": count}, "required": ["a"]},
            "outputSchema": {"type": "object", "properties": {"n": count}, "required": ["n"]},
        }
    )
    abstraction = abstract(predicates({"act": act}, read_task("n", {"x": count}, count)))
    state = _State(
        ((Ref("x"), frozenset({0})),),
        frozenset(),
        3,
        stale=frozenset({"old"}),
        reading=frozenset({"x", "q"}),
    )
    for fresh, stale in (({("act", "a")}, {"old", "x"}), (set[tuple[str, str]](), {"old"})):
        search = _Search({"act": act}, abstraction, frozenset(), fresh=frozenset(fresh))
        after = search.after(state, act, (("a", Ref("x")),), "c3")
        assert (after.fresh, after.stale, after.read) == (4, stale, {"x"})


def test_a_call_s_error_leaves_its_reads_to_make_again_and_its_acts_stale() -> None:
    """An error of a read-only call keeps every read made; one of a call that may act leaves
    each value held stale beside those stale already, the reads made before it to make again,
    and what a rule it withdraws held."""
    count = {"type": "integer"}

    def tool(name: str, hints: dict[str, bool] | None = None) -> Contract:
        spec: dict[str, Any] = {
            "name": name,
            "inputSchema": {"type": "object", "properties": {"a": count}, "required": ["a"]},
            "outputSchema": {"type": "object", "properties": {"n": count}, "required": ["n"]},
        }
        return read_contract({**spec, "annotations": hints} if hints else spec)

    tools = {"act": tool("act"), "look": tool("look", {"readOnlyHint": True})}
    rule = read_flow(
        {
            "name": "r",
            "sources": ["look"],
            "sink": {"tool": "act", "argument": "a"},
            "only": True,
            "fresh": ["act"],
        }
    )
    abstraction = abstract(predicates(tools, read_task("n", {"x": count}, count)))
    search = _Search(tools, abstraction, frozenset(), flows=(rule,))
    looked, given = ("look", (("a", Ref("y")),)), (("a", Ref("x")),)
    state = _State(((Ref("x"), frozenset({0})),), frozenset({looked}), 3, stale=frozenset({"old"}))
    read = search.failing(state, tools["look"], given)
    assert (read.made, read.stale, read.withdrawn) == (
        {looked, ("look", given)},
        {"old"},
        (("r", frozenset()),),
    )
    acted = search.failing(state, tools["act"], given)
    assert (acted.made, acted.stale, acted.withdrawn) == (
        {("act", given)},
        {"old", "x"},
        (("r", {"x"}),),
    )


def test_a_source_s_value_is_current_where_its_rule_reads_when_it_was_returned() -> None:
    """A value from no source of a keyed rule is the rest of the rule's; a value of a rule the
    walk withdraws nothing of yet is current; and a keyed source is current only where its call
    took, at the key, the reference the sink's call takes there."""
    keyed = read_flow(
        {
            "name": "k",
            "sources": ["s"],
            "sink": {"tool": "t", "argument": "a"},
            "only": True,
            "key": "id",
        }
    )
    listed = read_flow(
        {
            "name": "l",
            "sources": ["s"],
            "sink": {"tool": "t", "argument": "a"},
            "only": True,
            "fresh": ["t"],
        }
    )
    took = _State((), frozenset(), 1, given=(("v", (("id", Ref("k1")),)),))
    current = _Search.current
    assert current(_State((), frozenset(), 1), keyed, (), Ref("v"), "elsewhere")
    assert current(_State((), frozenset(), 1), listed, (), Ref("v"), "s")
    assert not current(_State((), frozenset(), 1), keyed, (("id", Ref("k1")),), Ref("v"), "s")
    assert current(took, keyed, (("id", Ref("k1")),), Ref("v"), "s")
    assert not current(took, keyed, (("id", Ref("k2")),), Ref("v"), "s")


def test_a_constant_written_as_its_literal_keeps_every_other_part_of_the_program() -> None:
    """A reference a constant is held under is written as its literal in a call under a test by
    a tool's argument, in an error block and in a loop, every other part as it was."""
    fixed = Ref("_fixed0")
    erring = Call("t", (("a", fixed),), "c2", retry=True, on_error=Block((), Stop(Ref("x"))))
    looped = For(
        Ref("xs"),
        "y",
        Block((Call("t", (("a", fixed),), "c3"),), Next()),
        Block((), Return(Ref("x"))),
    )
    block = Block(
        (), Branch(Ref("x"), "t", "a", Block((erring,), looped), Block((), Return(Ref("x"))))
    )
    hi = Const.of("hi")
    written = Block(
        (),
        Branch(
            Ref("x"),
            "t",
            "a",
            Block(
                (Call("t", (("a", hi),), "c2", retry=True, on_error=Block((), Stop(Ref("x")))),),
                For(
                    Ref("xs"),
                    "y",
                    Block((Call("t", (("a", hi),), "c3"),), Next()),
                    Block((), Return(Ref("x"))),
                ),
            ),
            Block((), Return(Ref("x"))),
        ),
    )
    assert _literal(block, {fixed: "hi"}) == written


def test_the_reason_names_a_field_past_the_levels_of_every_tool() -> None:
    goal = {"type": "string", "pattern": "^g_[0-9]+$"}
    tools = {
        name: _reading(
            name, _nested("r", "s", "t", below={"type": "object", "properties": {key: goal}})
        )
        for name, key in (("h", "p"), ("k", "q"))
    }
    found = plan(tools, read_task("g", {}, goal), depth=2, weak=False)
    assert found.reason is not None
    assert "; each of h.r.s.t.p, k.r.s.t.q meets the goal and lies past" in found.reason


def test_a_search_reads_staleness_withdrawals_and_retries_off_its_rules_and_the_path() -> None:
    """A rule naming the calls withdrawing it reads its own list, not staleness, and a call it
    leaves out withdraws nothing back; a call repeats one that failed on the path unless at some
    argument both take their cells are disjoint."""
    count = {"type": "integer"}

    def tool(name: str) -> Contract:
        spec = {"type": "object", "properties": {"a": count}, "required": ["a"]}
        return read_contract({"name": name, "inputSchema": spec, "outputSchema": spec})

    tools = {name: tool(name) for name in ("act", "look")}
    abstraction = abstract(predicates(tools, read_task("n", {"x": count}, count)))
    listed = read_flow(
        {
            "name": "r",
            "sources": ["look"],
            "sink": {"tool": "act", "argument": "a"},
            "only": True,
            "fresh": ["act"],
        }
    )
    plain = read_flow(
        {
            "name": "p",
            "sources": ["look"],
            "sink": {"tool": "act", "argument": "a"},
            "only": True,
            "fresh": True,
        }
    )
    assert not _Search(tools, abstraction, frozenset(), flows=(listed,)).reads_staleness()
    assert _Search(tools, abstraction, frozenset(), flows=(plain,)).reads_staleness()
    search = _Search(tools, abstraction, frozenset(), flows=(listed,))
    state = _State(
        ((Ref("p"), frozenset({1})), (Ref("q"), frozenset({2}))),
        frozenset(),
        3,
        withdrawn=(("r", frozenset({"old"})),),
        failed=(("act", (("a", frozenset({1})),)),),
    )
    assert search.withdrawn(state, tools["look"]) == (("r", frozenset({"old"})),)
    assert search.withdrawn(state, tools["act"]) == (("r", frozenset({"old", "p", "q"})),)
    assert search.repeats(state, tools["act"], (("a", Ref("p")),))
    assert not search.repeats(state, tools["act"], (("a", Ref("q")),))


@pytest.mark.parametrize(
    ("arguments", "written"),
    [
        (
            {
                "q": {"type": "string"},
                "w": {"type": "string"},
                "u": {"type": "string", "pattern": "^u"},
            },
            {"u"},
        ),
        (
            {"q": {"type": "string", "pattern": "^u"}, "u": {"type": "string", "pattern": "^u"}},
            {"u"},
        ),
        ({"q": {"type": "string"}, "n": {"type": "integer"}}, set()),
        (
            {
                "q": {"type": "string"},
                "p": {"type": "string", "pattern": "^u[0-9a-z]"},
                "w": {"type": "string", "pattern": "^u[a-z]"},
            },
            {"p"},
        ),
    ],
    ids=[
        "the-narrowest-it-lies-inside",
        "past-a-required-one-alike",
        "none-its-set-meets",
        "inside-none-the-first-listed",
    ],
)
def test_an_input_the_task_requires_read_is_written_into_one_optional_argument(
    arguments: dict[str, Any], written: set[str]
) -> None:
    """`b` is written into the narrowest optional argument its set lies inside, never a required
    one, into the first listed where it lies inside none, however many cells each meets, and into
    none its set misses; `a`, which no argument reads, is written into none, and `b` past it
    still."""
    output = {"type": "object", "properties": {"r": {"type": "string"}}, "required": ["r"]}
    inputs = {"type": "object", "properties": arguments, "required": ["q"]}
    tool = read_contract({"name": "t", "inputSchema": inputs, "outputSchema": output})
    held = {
        "q": {"type": "string"},
        "a": {"type": "boolean"},
        "b": {"type": "string", "pattern": "^u"},
    }
    task = read_task("t", held, {"type": "string"}, reads=["a", "b"])
    search = _Search({"t": tool}, abstract(predicates({"t": tool}, task)), frozenset())
    refs = tuple(
        (Ref(var, slot.path), search.cells_of(planner._held_name(slot)))
        for var, slots in task.held.items()
        for slot in slots
        if search.holds(planner._held_name(slot))
    )
    state = _State(refs, frozenset(), 1, reading=frozenset({"a", "b"}))
    assert search.reading(state, tool, frozenset({"a", "b"})) == written


def test_the_sets_a_plan_reads_are_named_in_order_a_guard_s_listing_its_members() -> None:
    """A policy's guard on a result lists its members as a schema of its own, which the cut draws
    members from, and every set is read in the order of its name."""
    status = {
        "type": "object",
        "properties": {"status": {"enum": ["yes", "no"]}},
        "required": ["status"],
    }
    ask = read_contract({"name": "ask", "inputSchema": {"type": "object"}, "outputSchema": status})
    guard = {"properties": {"status": {"enum": ["yes"]}}, "required": ["status"]}
    asked = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": [],
            "transitions": [{"from": "s", "tool": "ask", "result": guard, "to": "s"}],
        }
    )
    found = predicates({"ask": ask}, read_task("t", {}, {"type": "object"}), [asked])
    assert [(p.names, p.schema, p.root) for p in found] == [
        ((("goal",),), {"type": "object"}, {"type": "object"}),
        ((("guard", "ask", "0"),), {"enum": ["yes"]}, {"enum": ["yes"]}),
        ((("result", "ask"),), status, status),
        ((("result", "ask", "status"),), {"enum": ["yes", "no"]}, status),
    ]


def test_a_key_test_opens_the_field_meeting_the_goal_past_those_that_do_not() -> None:
    """`look` declares a flag nothing reads, a count `use` reads that misses the goal, and a
    label meeting it: the plan tests the label's key, and stops on the result without it."""
    goal = {"type": "string", "pattern": "^g_[0-9]+$"}
    fields = {"aux": {"type": "boolean"}, "count": {"type": "integer"}, "label": goal}
    look = read_contract(
        {
            "name": "look",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": fields},
        }
    )
    count = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    ok = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    use = read_contract({"name": "use", "inputSchema": count, "outputSchema": ok})
    found = plan({"look": look, "use": use}, read_task("g", {}, goal))
    tested = Branch(
        Ref("c1"),
        "",
        "",
        Block((), Return(Ref("c1", ("label",)))),
        Block((), Stop(Ref("c1"))),
        key="label",
    )
    assert found.program == Block((Call("look", (), "c1"),), tested)


def test_ordered_goals_no_tool_reaches_are_planned_as_none() -> None:
    found = plan({}, read_task("pick, else say", {}, GRASPED, fallbacks=[UTTERED]), depth=2)
    assert found.program is None
    assert found.reason is not None


def test_each_stop_an_error_block_holds_is_named_with_the_calls_made_before_it() -> None:
    """Every erring call's block is read, each knowing the results made before the call: a key
    test there on one of them shows the record its contract guarantees lacking the key."""
    count = {"type": "integer"}
    tools = {
        "f": _reading("f", {"type": "object", "properties": {"a": count}}),
        "g": _reading("g", {"type": "object", "properties": {"b": count}, "required": ["b"]}),
    }
    task = read_task("an a", {}, count, stops={"f": {}})
    search = _Search(tools, abstract(predicates(tools, task)), frozenset())
    then = Block((), Return(Ref("c1", ("a",))))
    keyed = Branch(Ref("c1"), "", "", then, Block((), Stop(Ref("c1"))), key="a")
    program = Block(
        (
            Call("f", (), "c1"),
            Call("g", (), "c2", on_error=Block((), keyed)),
            Call("g", (), "c3", on_error=Block((), Stop(Ref("q")))),
        ),
        Stop(Ref("w")),
    )
    assert planner._uncovered(program, search) == [
        Uncovered("error:g.else", "c1", ({},), 0, lacks="a"),
        Uncovered("error:g", "q", (), 0),
        Uncovered("", "w", (), 0),
    ]


def test_a_key_test_opens_a_field_inside_the_goal_past_one_merely_meeting_it() -> None:
    """`look` declares a text `a`, meeting the goal and holding values outside it, before a
    label `b` inside it: no program returns from `a` opened, so the plan tests `b`."""
    goal = {"type": "string", "pattern": "^g_[0-9]+$"}
    look = read_contract(
        {
            "name": "look",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": {"a": {"type": "string"}, "b": goal}},
        }
    )
    found = plan({"look": look}, read_task("g", {}, goal))
    tested = Branch(
        Ref("c1"), "", "", Block((), Return(Ref("c1", ("b",)))), Block((), Stop(Ref("c1"))), key="b"
    )
    assert found.program == Block((Call("look", (), "c1"),), tested)


def test_a_stop_after_an_error_takes_a_program_toward_the_next_goal_within_the_bound() -> None:
    """Where `say` errs on the way to the next goal, its error block stops on the name it was
    given, and a program toward the first goal, searched within what the bound leaves, takes
    that stop's place."""
    ordered = read_task(
        "pick, else say", {"name": {"type": "string"}}, GRASPED, fallbacks=[UTTERED]
    )
    found = plan(_speaking(), ordered, depth=8, errors=True)
    assert found.expanded == 177
    assert found.program is not None
    assert found.preferred == ("then", "else.error:say.then")
    assert (
        "    try:\n        c2 = say(text=name)\n    except ToolError:\n"
        "        c2 = retry(detect_object(name=name))\n"
    ) in render(found.program)
    # The stop the next goal's search writes holds its cells where the first's are read.
    assert found.uncovered == (Uncovered("else.error:say.else", "c2.confidence", (0,), 0),)


def test_the_side_a_guard_leaves_outside_reaches_the_next_goal_within_the_bound_left() -> None:
    """Within three calls, the detection and the test leave one for the side outside the guard,
    and `say` takes it toward the next goal."""
    ordered = read_task(
        "pick, else say", {"name": {"type": "string"}}, GRASPED, fallbacks=[UTTERED]
    )
    found = plan(_speaking(), ordered, depth=3)
    assert found.program is not None
    assert render(found.program).endswith(
        "else:\n    c2 = say(text=name)\n    return c2.utterance_id"
    )
    assert found.preferred == ("then",)


def test_a_tool_callable_only_on_a_result_named_after_it_is_still_reached() -> None:
    """`b` takes what `c` returns and `c` what `a` returns: read in the order of their names,
    `b` is found callable on the pass after `c`'s, and the plan calls all three."""
    x, y, g = ({"type": "string", "pattern": f"^{p}_[0-9]+$"} for p in "xyg")

    def tool(name: str, takes: dict[str, Any] | None, gives: dict[str, Any]) -> Contract:
        inputs = {"type": "object", "properties": {"v": takes}, "required": ["v"]} if takes else {}
        return read_contract(
            {
                "name": name,
                "inputSchema": inputs or {"type": "object"},
                "outputSchema": {"type": "object", "properties": {"v": gives}, "required": ["v"]},
            }
        )

    tools = {"a": tool("a", None, x), "b": tool("b", y, g), "c": tool("c", x, y)}
    found = plan(tools, read_task("g", {}, g))
    assert found.program is not None
    assert render(found.program) == "c1 = a()\nc2 = c(v=c1.v)\nc3 = b(v=c2.v)\nreturn c3.v"


def test_a_tool_feeding_one_found_to_matter_on_a_later_pass_still_matters() -> None:
    """`a` returns the goal on an optional `x`, `c` returns an `x` on a `y`, and `b` returns a
    `y`: `c` is found to matter past `b`, which matters on the next pass, so its result is one
    of the sets the plan cuts, though the plan calls `a` alone."""
    x, y, g = ({"type": "string", "pattern": f"^{p}_[0-9]+$"} for p in "xyg")

    def tool(name: str, takes: dict[str, Any] | None, gives: dict[str, Any]) -> Contract:
        inputs: dict[str, Any] = {"type": "object"}
        if takes is not None:
            inputs["properties"] = {"v": takes}
        if takes is not None and name != "a":
            inputs["required"] = ["v"]
        return read_contract(
            {
                "name": name,
                "inputSchema": inputs,
                "outputSchema": {"type": "object", "properties": {"v": gives}, "required": ["v"]},
            }
        )

    tools = {"a": tool("a", x, g), "b": tool("b", None, y), "c": tool("c", y, x)}
    found = plan(tools, read_task("g", {}, g))
    assert found.program is not None
    assert render(found.program) == "c1 = a()\nreturn c1.v"
    assert [p.names for p in found.abstraction.predicates] == [
        (("argument", "a", "v"), ("result", "c", "v")),
        (("argument", "c", "v"), ("result", "b", "v")),
        (("goal",), ("result", "a", "v")),
    ]


def test_a_test_of_the_answer_takes_a_step_of_the_bound_as_each_call_does() -> None:
    """The detection, the confirmation, the test of its answer and the grasp take four steps:
    within three no program is found, and within four the test's other side stops."""
    yes = read_policy(YES_FIRST)
    task = read_task("pick", {"name": {"type": "string"}, "hand": SIDES}, GRASPED, constants=INTENT)
    assert plan(_enumerated(), task, depth=3, policies=[yes]).program is None
    found = plan(_enumerated(), task, depth=4, policies=[yes])
    assert found.program is not None
    assert render(found.program) == (
        "c1 = detect_object(name=name)\n"
        "c2 = confirm_with_user(action='grasp', purpose='pick_up', object_id=c1.object_id)\n"
        "if c2.confirmed in (True,):\n"
        "    c3 = grasp(object_id=c1.object_id, hand=hand)\n"
        "    return c3.grasp_id\n"
        "else:\n"
        "    stop(c2.confirmed)"
    )
    assert (found.strong, found.expanded) == (False, 32)


def test_the_side_an_answer_test_leaves_outside_reaches_the_next_goal_within_the_bound() -> None:
    """Within four steps, the detection, the confirmation and the test of its answer leave one for
    each side: the grasp inside the answer, and `say` toward the next goal outside it. A test of
    the name in place of the detection asks only where the name lies in the set the
    confirmation takes, a fourteenth of the outcomes, and says on the rest: the grasp, the goal
    the task prefers, is returned on more of them for a call more."""
    yes = read_policy(YES_FIRST)
    tools = {**_enumerated(), "say": _speaking()["say"]}
    task = read_task(
        "pick, else say",
        {"name": {"type": "string"}, "hand": SIDES},
        GRASPED,
        constants=INTENT,
        fallbacks=[UTTERED],
    )
    found = plan(tools, task, depth=4, policies=[yes])
    assert found.program is not None
    assert render(found.program) == (
        "c1 = detect_object(name=name)\n"
        "c2 = confirm_with_user(action='grasp', purpose='pick_up', object_id=c1.object_id)\n"
        "if c2.confirmed in (True,):\n"
        "    c3 = grasp(object_id=c1.object_id, hand=hand)\n"
        "    return c3.grasp_id\n"
        "else:\n"
        "    c3 = say(text=name)\n"
        "    return c3.utterance_id"
    )
    assert (found.strong, found.preferred, found.expanded) == (True, ("then",), 46)


def test_a_side_a_test_leaves_goes_on_to_the_next_goal_only_within_the_bound() -> None:
    """A value tested for `t0` reaches the goal on one side. The other reaches the next goal past
    three calls, for which a bound of two leaves no room: it stops there, and within four steps
    each path returns in one goal or the other."""
    string = {"type": "string"}
    tools = {
        "t0": _closed("t0", {"x": _starting("^b")}, {"y": _starting("^g")}),
        "u1": _closed("u1", {"x": string}, {"y": _starting("^d")}),
        "u2": _closed("u2", {"x": _starting("^d")}, {"y": _starting("^e")}),
        "u3": _closed("u3", {"x": _starting("^e")}, {"y": _starting("^c")}),
    }
    task = read_task("t", {"v": string}, _starting("^g"), fallbacks=[_starting("^c")])
    tested = "if v in t0.x:\n    c1 = t0(x=v)\n    return c1.y\nelse:\n"
    short = plan(tools, task, depth=2)
    assert short.program is not None
    assert (short.strong, render(short.program)) == (False, tested + "    stop(v)")
    whole = plan(tools, task, depth=4)
    assert whole.program is not None
    assert (whole.strong, render(whole.program)) == (
        True,
        tested + "    c1 = u1(x=v)\n    c2 = u2(x=c1.y)\n    c3 = u3(x=c2.y)\n    return c3.y",
    )


def test_a_tool_kept_for_a_policy_is_one_carrying_a_hint_the_policy_reads() -> None:
    """A policy on idempotent calls keeps every callable tool annotated idempotent, whether its
    result leads to the goal or not, and no other: `y`'s argument is a set the plan reads, and
    `z`'s, annotated destructive, is not."""
    g, q, w = ({"type": "string", "pattern": f"^{p}_[0-9]+$"} for p in "gqw")

    def tool(name: str, gives: dict[str, Any], annotations: dict[str, bool]) -> Contract:
        return read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": {"q": q}},
                "outputSchema": {"type": "object", "properties": {"v": gives}, "required": ["v"]},
                "annotations": annotations,
            }
        )

    tools = {
        "a": tool("a", g, {"readOnlyHint": True}),
        "y": tool("y", w, {"idempotentHint": True}),
        "z": tool("z", w, {"destructiveHint": True}),
    }
    once = read_policy(
        {
            "name": "idempotent calls once",
            "initial": "s",
            "bad": ["twice"],
            "transitions": [
                {"from": "s", "hint": "idempotentHint", "to": "once"},
                {"from": "once", "hint": "idempotentHint", "to": "twice"},
            ],
        }
    )
    found = plan(tools, read_task("g", {}, g), policies=[once])
    assert found.program is not None
    assert render(found.program) == "c1 = a()\nreturn c1.v"
    names = {name for p in found.abstraction.predicates for name in p.names}
    assert ("argument", "y", "q") in names
    assert ("argument", "z", "q") not in names


def test_the_members_a_plan_draws_its_cells_from_follow_its_seed_zero_unless_given() -> None:
    task = read_task("pick", {"name": {"type": "string"}}, GRASPED)

    def drawn(found: Plan) -> list[tuple[Any, ...]]:
        cells = range(len(found.abstraction.cells))
        return [found.abstraction.members(cell) for cell in cells]

    unseeded = drawn(plan(_speaking(), task, depth=8))
    assert unseeded == drawn(plan(_speaking(), task, depth=8, seed=0))
    assert unseeded != drawn(plan(_speaking(), task, depth=8, seed=1))


def test_a_plan_bounded_at_no_call_returns_an_input_lying_in_the_goal() -> None:
    goal = {"type": "string", "pattern": "^g_[0-9]+$"}
    found = plan({}, read_task("t", {"x": goal}, goal), depth=0)
    assert found.program == Block((), Return(Ref("x")))
    assert found.uncovered == ()


def test_a_first_call_reaching_the_goal_only_weakly_is_no_tie() -> None:
    """`b` may return the goal, and a key test on it stops where it does not: within the two
    calls the strong program takes, a program calling `b` first reaches the goal on some paths
    alone, and a tie is a strong program."""
    x, g = ({"type": "string", "pattern": f"^{p}_[0-9]+$"} for p in "xg")

    def tool(name: str, takes: dict[str, Any] | None, gives: dict[str, Any]) -> Contract:
        inputs: dict[str, Any] = {"type": "object"}
        if takes is not None:
            inputs |= {"properties": {"v": takes}, "required": ["v"]}
        result: dict[str, Any] = {"type": "object", "properties": {"v": gives}}
        if name != "b":
            result["required"] = ["v"]
        return read_contract({"name": name, "inputSchema": inputs, "outputSchema": result})

    tools = {"a": tool("a", x, g), "b": tool("b", None, g), "s": tool("s", None, x)}
    found = plan(tools, read_task("g", {}, g))
    assert found.program is not None
    assert render(found.program) == "c1 = s()\nc2 = a(v=c1.v)\nreturn c2.v"
    assert (found.strong, found.ties) == (True, ())


def test_the_side_a_key_test_leaves_without_the_key_reaches_the_next_goal_within_the_bound() -> (
    None
):
    """Within two steps the look and the key test leave none for the side without the label,
    which stops; within three `say` takes it toward the next goal."""
    goal = {"type": "string", "pattern": "^g_[0-9]+$"}
    said = {"type": "string", "pattern": "^u_[0-9]+$"}
    look = read_contract(
        {
            "name": "look",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": {"label": goal}},
        }
    )
    say = read_contract(
        {
            "name": "say",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": {"u": said}, "required": ["u"]},
        }
    )
    task = read_task("g, else u", {}, goal, fallbacks=[said])
    tested = 'c1 = look()\nif "label" in c1:\n    return c1.label\nelse:\n'
    rendered = {}
    for depth in (2, 3):
        found = plan({"look": look, "say": say}, task, depth=depth)
        assert found.program is not None
        rendered[depth] = render(found.program)
    assert rendered == {
        2: tested + "    stop(c1)",
        3: tested + "    c2 = say()\n    return c2.u",
    }


@pytest.mark.parametrize(
    ("task", "errors", "expanded"),
    [
        ("move a joint", False, 75),
        ("say", False, 85),
        ("pick, never grasping", False, 32),
        ("grasp the object confirmed", False, 603),
        ("grasp the object confirmed", True, 412),
    ],
)
def test_a_state_a_search_failed_is_expanded_again_by_no_search_of_its_reading(
    task: str, *, errors: bool, expanded: int
) -> None:
    """A state that failed is kept under whether its search was weak, and a search reading it
    as strong or weak again finds it there: the robot's tasks are expanded so many times."""
    robot = read_library(Path(__file__).parent.parent / "examples" / "robot-skills")
    problem = robot.problem(task)
    found = plan(
        dict(robot.tools),
        problem.task,
        errors=errors,
        policies=problem.policies,
        flows=problem.flows,
        postconditions=robot.postconditions,
    )
    assert found.expanded == expanded


def test_a_key_test_is_written_for_the_field_meeting_the_goal_past_one_that_does_not() -> None:
    """`a` sorts first and meets only the fallback goal, a count; `b` meets the first, an
    utterance, so the search toward the first tests `b`'s key, past `a`, and the side lacking `b`
    tests `a` toward the count."""
    count = {"type": "integer"}
    task = read_task("an utterance, else a count", {}, UTTERED, fallbacks=[count])
    found = plan({"f": _closed("f", {}, {"a": count, "b": UTTERED}, required=[])}, task)
    assert found.program is not None
    assert render(found.program) == (
        'c1 = f()\nif "b" in c1:\n    return c1.b\nelse:\n    if "a" in c1:\n        return c1.a\n'
        "    else:\n        stop(c1)"
    )
    assert found.preferred == ("then",)


def _reading_bookings() -> dict[str, Contract]:
    """Return the booking tools, `book` taking a note it is never given, and three reads that
    return a label as a number: `lookup` paired on the note, `lookup2` requiring a reference
    no pair gives, and `lookup3`, which a policy forbids."""
    specs = json.loads(json.dumps(BOOKING))
    specs["book"]["inputSchema"]["properties"]["note"] = {"type": "string"}
    for name, extra in (("lookup", None), ("lookup2", "ref"), ("lookup3", None)):
        spec = json.loads(json.dumps(specs["find_booking"]))
        spec["name"] = name
        spec["outputSchema"]["properties"]["label_id"] = {"type": "integer"}
        if extra:
            spec["inputSchema"]["properties"][extra] = {"type": "string"}
            spec["inputSchema"]["required"] = [*spec["inputSchema"]["required"], extra]
        specs[name] = spec
    specs["lookup"]["inputSchema"]["properties"]["note"] = {"type": "string"}
    return {name: read_contract(spec) for name, spec in specs.items()}


@pytest.mark.parametrize(
    ("read", "pairs", "ruled"),
    [
        ("lookup", {"parcel_id": "parcel_id", "note": "note"}, {}),
        ("lookup2", {"parcel_id": "parcel_id"}, {}),
        ("lookup3", {"parcel_id": "parcel_id"}, {"bad": ["once"]}),
        ("lookup3", {"parcel_id": "parcel_id"}, {"bad": ["twice"], "pending": ["once"]}),
    ],
    ids=[
        "paired-on-a-value-not-given",
        "lacking-a-required-argument",
        "forbidden-by-a-policy",
        "owing-what-no-call-settles",
    ],
)
def test_a_booking_is_read_back_past_a_postcondition_whose_read_cannot_be_made(
    read: str, pairs: dict[str, str], ruled: dict[str, list[str]]
) -> None:
    """Listed first, a postcondition pairs the read on a note the booking is not given, or
    leaves a required argument of its read unpaired, or reads with a call a policy forbids, or
    with one a policy allows once and lets no path end past: the planner passes it over, and
    reads the booking back as the booking's own postcondition says."""
    tools = _reading_bookings()
    booked = read_postcondition(BOOKED, tools)
    first = read_postcondition(
        {
            "after": "book",
            "when": "acted",
            "read": read,
            "with": pairs,
            "shows": {"required": ["label_id"]},
        },
        tools,
    )
    called = [
        {"from": "s", "tool": "lookup3", "to": "once"},
        {"from": "once", "tool": "lookup3", "to": "twice"},
    ]
    rule = {"name": "no lookup3", "initial": "s", "transitions": called[: len(ruled)]}
    policies = [read_policy(rule | ruled)] if ruled else []
    alone = plan(tools, BOOK, errors=True, postconditions=[booked])
    found = plan(
        tools,
        BOOK,
        errors=True,
        postconditions=[first, booked],
        policies=policies,
    )
    assert alone.program is not None
    assert found.program is not None
    assert render(found.program) == render(alone.program)


def test_a_sure_guard_is_taken_past_an_unsure_one_the_bound_leaves_no_test_for() -> None:
    """`ask`'s answer may be a yes or a no, and its `ok` is always true: within two calls the
    guard on the answer gets no test, and the one on `ok`, taken surely, lets the act follow."""
    done = {"type": "string", "pattern": "^done_[0-9]+$"}
    output = {"answer": {"enum": ["yes", "no"]}, "ok": {"const": True}}
    asking = _required("ask", {}, output, {"readOnlyHint": True})
    tools = {"ask": asking, "act": _required("act", {}, {"done_id": done})}
    answered = read_policy(
        {
            "name": "the user answers before an action",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "start",
                    "tool": "ask",
                    "result": {"properties": {"answer": {"const": "yes"}}},
                    "to": "heard",
                },
                {
                    "from": "start",
                    "tool": "ask",
                    "result": {"properties": {"ok": {"const": True}}},
                    "to": "agreed",
                },
                {"from": "start", "tool": "act", "to": "violated"},
            ],
        }
    )
    found = plan(tools, read_task("act", {}, done), policies=[answered], depth=2)
    assert found.program is not None
    assert found.strong
    assert render(found.program) == "c1 = ask()\nc2 = act()\nreturn c2.done_id"


@pytest.mark.parametrize("per", [None, "parcel_id"], ids=["one-policy", "per-parcel"])
def test_a_read_back_steps_the_policy_the_booking_made_again_is_held_to(per: str | None) -> None:
    """The policy, one or one per parcel, refuses a second booking not read first: the
    read-back block reads the booking, which steps the policy past that refusal, and books
    again where the read lacks the label."""
    tools = {name: read_contract(spec) for name, spec in BOOKING.items()}
    read_first = read_policy(
        {
            "name": "a booking is read before it is made again",
            "initial": "s0",
            "bad": ["violated"],
            "transitions": [
                {"from": "s0", "tool": "book", "to": "s1"},
                {"from": "s1", "tool": "find_booking", "to": "s2"},
                {"from": "s1", "tool": "book", "to": "violated"},
                {"from": "s2", "tool": "book", "to": "s3"},
            ],
        }
        | ({"per": per} if per else {})
    )
    post = read_postcondition(BOOKED, tools)
    found = plan(tools, BOOK, errors=True, postconditions=[post], policies=[read_first])
    assert found.program is not None
    assert render(found.program) == (
        "try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n        return c1.label_id\n    else:\n'
        "        try:\n            c2 = book(parcel_id=parcel_id)\n        except ToolError:\n"
        "            stop(parcel_id)\n        return c2.label_id\nreturn c1.label_id"
    )


def _shipping() -> tuple[dict[str, Contract], list[Postcondition], Task]:
    """Return the booking tools with `ship`, which ships a return on its label and may act, and
    `find_ship`, which reads the shipment back; both postconditions; and the task to ship."""
    specs = json.loads(json.dumps(BOOKING))
    label = specs["book"]["outputSchema"]["properties"]["label_id"]
    ship_id = {"type": "string", "pattern": "^shp_[0-9]+$"}
    taking = {"type": "object", "properties": {"label_id": label}, "required": ["label_id"]}
    specs["ship"] = {
        "name": "ship",
        "inputSchema": taking,
        "outputSchema": {
            "type": "object",
            "properties": {"ship_id": ship_id},
            "required": ["ship_id"],
        },
        "annotations": {"destructiveHint": True, "idempotentHint": False},
    }
    specs["find_ship"] = {
        "name": "find_ship",
        "inputSchema": taking,
        "outputSchema": {"type": "object", "properties": {"ship_id": ship_id}},
        "annotations": {"readOnlyHint": True},
    }
    tools = {name: read_contract(spec) for name, spec in specs.items()}
    shipped = {
        "after": "ship",
        "when": "acted",
        "read": "find_ship",
        "with": {"label_id": "label_id"},
        "shows": {"required": ["ship_id"]},
    }
    posts = [read_postcondition(BOOKED, tools), read_postcondition(shipped, tools)]
    task = read_task("ship a return", {"parcel_id": PARCEL}, ship_id)
    return tools, posts, task


def test_a_stop_two_errors_lead_to_is_counted_after_one_a_single_error_leads_to() -> None:
    """`bsend` is not called after `asend`, so a program calling `asend` first stops where it
    errs, and one calling `bsend` first calls `asend` where that errs. Each stops on the same
    value: the one stopping past two errors is returned, though `asend` is the earlier name."""
    tools = {name: _closed(name, {"to": EMAIL}, {"sent": GREETING}) for name in ("asend", "bsend")}
    once = read_policy(
        {
            "name": "no bsend after an asend",
            "initial": "s",
            "bad": ["bad"],
            "transitions": [
                {"from": "s", "tool": "asend", "to": "t"},
                {"from": "t", "tool": "bsend", "to": "bad"},
            ],
        }
    )
    found = plan(tools, read_task("send", {"to": EMAIL}, GREETING), errors=True, policies=[once])
    assert found.program is not None
    assert render(found.program) == (
        "try:\n    c1 = bsend(to=to)\nexcept ToolError:\n"
        "    try:\n        c1 = asend(to=to)\n    except ToolError:\n        stop(to)\n"
        "    return c1.sent\nreturn c1.sent"
    )


@pytest.mark.parametrize(
    ("held", "depth", "erring"),
    [
        (
            "^a_",
            3,
            (
                "    try:\n        c1 = alter(to=to)\n    except ToolError:\n        stop(to)\n"
                "    try:\n        c2 = send(to=c1.to)\n    except ToolError:\n"
                "        stop(c1.to)\n    return c2.sent\n"
            ),
        ),
        ("^(a|b)_", 4, "    stop(to)\n"),
    ],
)
def test_no_call_is_made_where_no_tool_errs_for_a_value_to_try_again_with(
    held: str, depth: int, erring: str
) -> None:
    """`alter` gives a second value `send` takes, from one it may have to test. A program calling
    it first stops past two errors, on as much as the one calling it where `send` errs or on less
    past one than the one stopping there, and calls a tool more where none errs: neither is
    returned."""
    tools = {
        "alter": _closed("alter", {"to": _starting("^a_")}, {"to": _starting("^b_")}),
        "send": _closed("send", {"to": _starting("^(a|b)_")}, {"sent": GREETING}),
    }
    found = plan(
        tools, read_task("send", {"to": _starting(held)}, GREETING), errors=True, depth=depth
    )
    assert found.program is not None
    assert render(found.program) == (
        f"try:\n    c1 = send(to=to)\nexcept ToolError:\n{erring}return c1.sent"
    )


def test_one_test_of_a_value_two_arguments_take_opens_a_program_within_the_bound() -> None:
    """`send` takes as its `to` a text starting with b or c and as its `via` one with a or b: a
    program testing it for each takes three steps. A text `note` takes is one of both, so its one
    test and the call take two."""
    tools = {
        "note": _closed("note", {"on": _starting("^b")}, {"noted": _starting("^b")}),
        "send": _closed(
            "send", {"to": _starting("^[bc]"), "via": _starting("^[ab]")}, {"sent": GREETING}
        ),
    }
    found = plan(tools, read_task("send", {"text": {"type": "string"}}, GREETING), depth=2)
    assert found.program is not None
    assert render(found.program) == (
        "if text in note.on:\n    c1 = send(to=text, via=text)\n    return c1.sent\n"
        "else:\n    stop(text)"
    )


def test_a_program_opens_with_the_test_leaving_the_fewest_cells_uncovered() -> None:
    """`send` takes a text starting with a or c, of any `draft` and of a `ref` starting with a or
    b. Its own program tests the draft, held first, and stops on every other one: the program a
    test of the `ref` opens stops on those starting with b alone."""
    tools = {"send": _closed("send", {"to": _starting("^[ac]")}, {"sent": GREETING})}
    inputs = {"draft": {"type": "string"}, "ref": _starting("^[ab]")}
    found = plan(tools, read_task("send", inputs, GREETING), depth=2)
    assert found.program is not None
    assert render(found.program) == (
        "if ref in send.to:\n    c1 = send(to=ref)\n    return c1.sent\nelse:\n    stop(ref)"
    )


def test_a_program_opens_with_a_test_for_an_argument_past_one_the_task_fixes() -> None:
    """The task fixes how `send` goes, which no value is tested for, and the test of the `ref` for
    what `send` takes opens the program as it does where the task fixes nothing."""
    how = {"enum": ["mail", "post"]}
    tools = {
        "send": _closed("send", {"by": how, "to": _starting("^[ac]")}, {"sent": GREETING}),
    }
    inputs = {"draft": {"type": "string"}, "ref": _starting("^[ab]")}
    task = read_task("send", inputs, GREETING, constants={"send": {"by": "mail"}})
    found = plan(tools, task, depth=2)
    assert found.program is not None
    assert render(found.program) == (
        "if ref in send.to:\n    c1 = send(by='mail', to=ref)\n    return c1.sent\n"
        "else:\n    stop(ref)"
    )


def test_no_program_a_test_opens_returns_a_value_the_task_gave() -> None:
    """A text `note` takes and `keep` does not is in the goal: a program of those two tests would
    return it as it came, whatever a tool answers."""
    tools = {
        "keep": _closed("keep", {"on": _starting("^a")}, {"kept": _starting("^[bg]")}),
        "note": _closed("note", {"on": _starting("^[ag]")}, {"noted": _starting("^[bg]")}),
    }
    task = read_task("t", {"text": {"type": "string"}}, _starting("^g"))
    assert plan(tools, task, depth=3).program is None


def test_no_program_a_test_opens_stops_while_the_start_owes_a_call() -> None:
    """Under a policy owing a `send` from the start, no path stops before one: a text `send` does
    not take leaves a side that can only stop, so a test for `send` opens no program."""
    tools = {"send": _closed("send", {"to": _starting("^a")}, {"sent": GREETING})}
    owed = read_policy(
        {
            "name": "a greeting is sent",
            "initial": "owed",
            "bad": [],
            "pending": ["owed"],
            "transitions": [{"from": "owed", "tool": "send", "to": "clear"}],
        }
    )
    task = read_task("send", {"text": {"type": "string"}}, GREETING)
    assert plan(tools, task).program is not None
    assert plan(tools, task, policies=[owed]).program is None


def test_a_program_returns_the_variables_its_error_blocks_and_its_sides_return() -> None:
    made = Call("t", (), "c1", on_error=Block((), Return(Ref("a"))))
    sides = Block((), Return(Ref("c1", ("o",)))), Block((), Return(Ref("b")))
    tested = Block((made,), Branch(Ref("x"), "t", "v", *sides))
    assert [*_returned(tested)] == ["a", "c1", "b"]
    assert [*_returned(Block((_bare("c2"),), Stop(Ref("x"))))] == []


def test_the_programs_a_test_opens_leave_no_plan_covering_less(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """They are tried after each tool's own program, so a plan is one of those or one that stops on
    a smaller share of the outcomes where no tool errs, and a task a program answers keeps one."""
    draw = random.Random(0)
    sets = ["^a", "^b", "^[ab]", "^[bc]", "^[ag]", ""]
    left: list[Fraction | None] = []
    ranked, splits = _ranked, _Search.splits

    def read(search: Any, start: Any, depth: int, tidied: Any, checked: Any) -> Any:
        found = ranked(search, start, depth, tidied, checked)
        left.append(None if found is None else _left(search, start, found[0]).left[0])
        return found

    rebind(monkeypatch, "_ranked", read)
    moved = Counter[str]()
    for _ in range(400):
        tools = {
            name: _closed(
                name,
                {slot: _starting(draw.choice(sets)) for slot in ["v", "w"][: draw.choice([1, 2])]},
                {"o": _starting(draw.choice(["^a", "^b", "^g", "^[ag]"]))},
            )
            for name in ["f", "g", "h"][: draw.choice([2, 3])]
        }
        held = {of: _starting(draw.choice(sets)) for of in ["x", "y"][: draw.choice([1, 2])]}
        errors, depth = draw.random() < 0.3, draw.choice([2, 3])
        left.clear()
        for tests in (lambda *_: iter(()), splits):
            monkeypatch.setattr(_Search, "splits", tests)
            plan(tools, read_task("t", held, _starting("^g")), errors=errors, depth=depth)
        if not left or left == [None, None]:
            continue
        called, tested = left
        assert tested is not None
        assert called is None or tested <= called
        moved["less" if called is None or tested < called else "as much"] += 1
    assert moved["less"]


def _starting(pattern: str) -> dict[str, Any]:
    return {"type": "string", "pattern": pattern}


#: Any text, as a user's message holds.
SAID = {"type": "string"}
#: Tools finding an object by a label, grasping it and letting go of what a grasp returned.
GRASPING = {
    "detect": _closed("detect", {"label": SAID}, {"object_id": _starting("^obj_")}),
    "grasp": _closed("grasp", {"object_id": _starting("^obj_")}, {"grasp_id": _starting("^g_")}),
    "release": _closed("release", {"grasp_id": _starting("^g_")}, {"left": _starting("^g_")}),
}


@pytest.mark.parametrize("errors", [False, True], ids=["none-may-err", "any-may-err"])
@pytest.mark.parametrize("depth", range(1, 7))
def test_an_input_a_test_alone_puts_inside_the_goal_is_returned_on_no_path(
    depth: int, *, errors: bool
) -> None:
    """A label spelled as a grasp's identifier passes the test for `release`, before its call and
    past it, and no grasp made it: a path returns what a tool did, or stops."""
    found = plan(
        GRASPING,
        read_task("a grasp", {"label": SAID}, _starting("^g_")),
        depth=depth,
        errors=errors,
    )
    if depth == 1:
        assert found.program is None
        return
    assert found.program is not None
    assert {*_returned(found.program)} <= {"c1", "c2", "c3"}


def test_a_value_tested_into_an_argument_fills_it_and_the_call_s_result_is_returned() -> None:
    """Past the test `text` lies in the goal beside what `look` returned, held first and returned
    on no path, so the program returns the result."""
    tools = {"look": _closed("look", {"id": _starting("^g_")}, {"found": _starting("^g_1")})}
    found = plan(tools, read_task("a look", {"text": SAID}, _starting("^g_")))
    assert found.program is not None
    assert render(found.program) == (
        "if text in look.id:\n    c1 = look(id=text)\n    return c1.found\nelse:\n    stop(text)"
    )


@pytest.mark.parametrize("goal", ["^g_", "^g_[12]$"], ids=["within-it", "all-of-it"])
def test_a_value_inside_the_goal_before_a_test_is_returned_past_it(goal: str) -> None:
    """The tests part `g` for the call a policy owes on each side, and `g` lay inside the goal
    before them, so it is the answer once the call is made."""
    ends = {"type": "string", "pattern": "^g_[12]$"}
    tools = {
        name: _closed(name, {"g": {"type": "string", "const": value}}, {"noted": SAID})
        for name, value in (("one", "g_1"), ("two", "g_2"))
    }
    owed = read_policy(
        {
            "name": "the grasp is noted",
            "initial": "owed",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {"from": "owed", "tool": "one", "to": "clear"},
                {"from": "owed", "tool": "two", "to": "clear"},
            ],
        }
    )
    found = plan(tools, read_task("noted", {"g": ends}, _starting(goal)), policies=[owed])
    assert found.strong
    assert found.program is not None
    assert render(found.program) == (
        "if g in one.g:\n    c1 = one(g=g)\n    return g\nelse:\n    c1 = two(g=g)\n    return g"
    )


def test_a_failure_of_a_value_a_test_put_in_the_goal_is_none_of_one_that_lay_there() -> None:
    """`x` holds the goal's cells in both states, which owe a `close`: past it the first returns
    nothing, as a test alone put `x` in the goal, and the second returns `x`, though it holds
    what the failure of the first held. Holding `y` there too, a state is one a path returns from
    whatever was tested, and a value tested again is still what it was before its first test."""
    tools = {
        "close": _closed("close", {}, {"closed": {"type": "boolean"}}),
        "keep": _closed("keep", {"on": _starting("^g")}, {"kept": {"type": "boolean"}}),
    }
    owed = read_policy(
        {
            "name": "closed at last",
            "initial": "owed",
            "bad": [],
            "pending": ["owed"],
            "transitions": [{"from": "owed", "tool": "close", "to": "clear"}],
        }
    )
    task = read_task("t", {"x": SAID}, _starting("^g"))
    cut = abstract(predicates(tools, task, (owed,)))
    goal, every = cut.cells_of(cut.index(("goal",))), cut.cells_of(cut.index(("held", "x")))
    assert goal < every
    search = _Search(tools, cut, goal, policies=(owed,))
    x, y = Ref("x"), Ref("y")

    def owing(*held: tuple[Ref, frozenset[int]]) -> _State:
        return _State(held, frozenset(), 1, (frozenset({"owed"}),), instances=(None,))

    tested, _ = owing((x, every)).tested_for(x, goal)
    assert search.solve(tested, 1, weak=False) is None
    found = search.solve(tested._replace(known=()), 1, weak=False)
    assert found is not None
    assert render(found) == "c1 = close()\nreturn x"
    both, _ = owing((x, every), (y, goal)).tested_for(x, goal)
    assert search.withheld(tested, search.held(tested)) == {goal}
    assert search.withheld(both, search.held(both)) == frozenset()
    again, left = tested.tested_for(x, goal)
    assert again.known == left.known == ((x, every),)


def test_a_reason_names_an_input_a_test_alone_puts_inside_a_later_goal() -> None:
    """`text` meets the goal tried second past the test for `keep`. `note` lies inside the first
    and is no answer, as the task reads `text` too; it is not named, as no test puts it there."""
    tools = {"keep": _closed("keep", {"on": _starting("^h")}, {"kept": SAID})}
    task = read_task(
        "t",
        {"text": SAID, "note": _starting("^g_1")},
        _starting("^g"),
        fallbacks=[_starting("^h")],
        reads=["text", "note"],
    )
    reason = plan(tools, task, depth=2).reason
    assert reason is not None
    assert reason.endswith("; text lies inside the goal only past a test" + TESTED_IN)


def test_a_reason_names_each_input_a_test_alone_would_put_inside_the_goal() -> None:
    """`near` and `text` each pass a test for `keep` into the goal, `far` none of whose values lie
    there does not, nor `wide`, which `keep` takes whole and leaves partly outside it."""
    tools = {"keep": _closed("keep", {"on": _starting("^[gw]")}, {"kept": SAID})}
    held = {
        "wide": _starting("^[gw]"),
        "text": {"enum": ["g_1", "a"]},
        "near": {"enum": ["g_2", "b"]},
        "far": _starting("^a"),
    }
    reason = plan(tools, read_task("t", held, _starting("^g"))).reason
    assert reason is not None
    assert reason.endswith("; each of near, text lies inside the goal only past a test" + TESTED_IN)


@pytest.mark.parametrize("held", ["g_1", "a"], ids=["the-goal", "outside-it"])
def test_a_reason_names_no_input_that_is_the_goal_or_lies_outside_it(held: str) -> None:
    """A note owed that no tool makes leaves no program, and `x`, every value of the goal, is
    inside it before any test."""
    tools = {"keep": _closed("keep", {"on": _starting("^g_1")}, {"kept": SAID})}
    owed = read_policy(
        {
            "name": "noted",
            "initial": "owed",
            "bad": [],
            "pending": ["owed"],
            "transitions": [{"from": "owed", "tool": "note", "to": "clear"}],
        }
    )
    values = {"enum": [held, "g_2"]} if held == "g_1" else {"enum": [held]}
    task = read_task("t", {"x": values}, {"enum": ["g_1", "g_2"]})
    reason = plan(tools, task, policies=[owed]).reason
    assert reason is not None
    assert TESTED_IN not in reason


def test_a_result_reports_the_fields_whose_members_tell_the_goal_s_values() -> None:
    """`get` lists the members of `f`, which it always returns, and of `g`, which a key shows, so
    each is an outcome where a test for `note` leaves it in the goal. `said` is any text and `n`
    lies in the goal or not whole, so neither is, nor is the input."""
    either = {"enum": ["a", "b"]}
    got = {"f": either, "g": either, "said": SAID, "n": {"const": "b"}}
    get = {
        "name": "get",
        "inputSchema": {"type": "object"},
        "outputSchema": {"type": "object", "properties": got, "required": ["f", "said", "n"]},
    }
    tools = {"get": read_contract(get), "note": _closed("note", {"on": {"const": "a"}}, {})}
    task = read_task("t", {"x": either}, {"const": "a"})
    cut = abstract(predicates(tools, task, ()))
    search = _Search(tools, cut, cut.cells_of(cut.index(("goal",))))
    state = _State((), frozenset(), 2)._replace(origins=(("c1", "get"),))
    said = [Ref("c1", (name,)) for name in got] + [Ref("x", ())]
    assert [search.reported(state, ref) for ref in said] == [True, True, False, False, False]


def test_a_booking_made_again_is_followed_by_a_weak_read_of_what_it_ships() -> None:
    """The return is shipped on the label, and `find_ship` may lack the shipment: after a
    booking made again, the rest reads the shipment under a key test whose other side stops,
    a weak program, as the read-back block's first side does. With `ship` to call, the program
    ships on the label and stops only where booking or shipping errs: the read the search
    finds first stops where no tool errs, and a search within fewer steps finds the shipment."""
    tools, posts, task = _shipping()
    shipping = plan(tools, task, errors=True, postconditions=posts, depth=7)
    assert [gap.where for gap in shipping.uncovered] == ["error:book", "error:ship"]
    del tools["ship"]
    # The booking, its read, the read's test, the booking made again and the shipment's read
    # and test: six calls and tests, and the search writes its blocks within seven.
    found = plan(tools, task, errors=True, postconditions=posts[:1], depth=7)
    assert found.program is not None
    assert render(found.program) == (
        "try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n'
        "        c2 = retry(find_ship(label_id=c1.label_id))\n"
        '        if "ship_id" in c2:\n            return c2.ship_id\n'
        "        else:\n            stop(c2)\n"
        "    else:\n        try:\n            c2 = book(parcel_id=parcel_id)\n"
        "        except ToolError:\n            stop(parcel_id)\n"
        "        c3 = retry(find_ship(label_id=c2.label_id))\n"
        '        if "ship_id" in c3:\n            return c3.ship_id\n'
        "        else:\n            stop(c3)\n"
        "c2 = retry(find_ship(label_id=c1.label_id))\n"
        'if "ship_id" in c2:\n    return c2.ship_id\nelse:\n    stop(c2)'
    )


@pytest.mark.parametrize(
    "read", [{}, {"result": {"required": ["label_id"]}}], ids=["call", "answer"]
)
@pytest.mark.parametrize(
    ("per", "expanded"), [(None, 31), ("label_id", 32)], ids=["one-policy", "per-label"]
)
def test_a_booking_made_again_steps_the_policy_its_shipment_is_held_to(
    per: str | None, expanded: int, read: dict[str, Any]
) -> None:
    """The policy, one or one per label, refuses a read of a shipment no booking or read booking
    came before: past a booking made again the plan reads the shipment, the booking having
    stepped the policy or the label's instance, as the expansions read. With no `ship` to call,
    the read is the plan's one way to the shipment."""
    tools, posts, task = _shipping()
    del tools["ship"]
    after_booking = read_policy(
        {
            "name": "a shipment follows a booking",
            "initial": "s0",
            "bad": ["violated"],
            "transitions": [
                {"from": "s0", "tool": "book", "to": "booked", **read},
                {
                    "from": "s0",
                    "tool": "find_booking",
                    "result": {"required": ["label_id"]},
                    "to": "booked",
                },
                {"from": "s0", "tool": "find_ship", "to": "violated"},
            ],
        }
        | ({"per": per} if per else {})
    )
    found = plan(tools, task, errors=True, postconditions=posts[:1], policies=[after_booking])
    assert found.program is not None
    assert render(found.program) == (
        "try:\n"
        "    c1 = book(parcel_id=parcel_id)\n"
        "except ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n'
        "        stop(parcel_id)\n"
        "    else:\n"
        "        try:\n"
        "            c2 = book(parcel_id=parcel_id)\n"
        "        except ToolError:\n"
        "            stop(parcel_id)\n"
        "        c3 = retry(find_ship(label_id=c2.label_id))\n"
        '        if "ship_id" in c3:\n'
        "            return c3.ship_id\n"
        "        else:\n"
        "            stop(c3)\n"
        "c2 = retry(find_ship(label_id=c1.label_id))\n"
        'if "ship_id" in c2:\n'
        "    return c2.ship_id\n"
        "else:\n"
        "    stop(c2)"
    )
    assert found.expanded == expanded


def test_a_read_back_s_other_field_is_read_where_its_key_test_holds() -> None:
    """`find_booking` shows the carrier beside the label, and `ship` takes both: where the read
    back after a failed booking holds the label, the return is shipped on the label and the
    carrier that one read shows, both read from it by the name it is given."""
    specs = json.loads(json.dumps(BOOKING))
    carrier = {"type": "string", "pattern": "^car_[0-9]+$"}
    label = specs["book"]["outputSchema"]["properties"]["label_id"]
    ship_id = {"type": "string", "pattern": "^shp_[0-9]+$"}
    specs["find_booking"]["outputSchema"]["properties"]["carrier"] = carrier
    specs["find_booking"]["outputSchema"]["required"] = ["carrier"]
    specs["ship"] = {
        "name": "ship",
        "inputSchema": {
            "type": "object",
            "properties": {"carrier": carrier, "label_id": label},
            "required": ["carrier", "label_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"ship_id": ship_id},
            "required": ["ship_id"],
        },
        "annotations": {"readOnlyHint": False, "idempotentHint": True},
    }
    tools = {name: read_contract(spec) for name, spec in specs.items()}
    task = read_task("ship a return", {"parcel_id": PARCEL}, ship_id)
    found = plan(tools, task, errors=True, postconditions=[read_postcondition(BOOKED, tools)])
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == (
        "try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n'
        "        c2 = retry(ship(carrier=c1.carrier, label_id=c1.label_id))\n"
        "        return c2.ship_id\n"
        "    else:\n        try:\n            c2 = book(parcel_id=parcel_id)\n"
        "        except ToolError:\n            stop(parcel_id)\n"
        "        c3 = retry(ship(carrier=c1.carrier, label_id=c2.label_id))\n"
        "        return c3.ship_id\n"
        "c2 = retry(find_booking(parcel_id=parcel_id))\n"
        "c3 = retry(ship(carrier=c2.carrier, label_id=c1.label_id))\n"
        "return c3.ship_id"
    )


def test_a_delivery_reads_each_read_back_and_booking_by_its_own_name() -> None:
    """A return is booked, shipped on its label and delivered on the booking's carrier, the
    shipment and the label: every booking and shipment may fail, and each is read back before
    it is made again. Where a read-back and a call made again lie past another on one path, the
    delivery reads each value from the call that made it, by that call's own name."""
    specs = json.loads(json.dumps(BOOKING))
    carrier = {"type": "string", "pattern": "^car_[0-9]+$"}
    label = specs["book"]["outputSchema"]["properties"]["label_id"]
    ship_id = {"type": "string", "pattern": "^shp_[0-9]+$"}
    done = {"type": "string", "pattern": "^dlv_[0-9]+$"}
    specs["find_booking"]["outputSchema"]["properties"]["carrier"] = carrier
    specs["find_booking"]["outputSchema"]["required"] = ["carrier"]
    taking = {"type": "object", "properties": {"label_id": label}, "required": ["label_id"]}
    specs["ship"] = {
        "name": "ship",
        "inputSchema": taking,
        "outputSchema": {
            "type": "object",
            "properties": {"ship_id": ship_id},
            "required": ["ship_id"],
        },
        "annotations": {"destructiveHint": True, "idempotentHint": False},
    }
    specs["find_ship"] = {
        "name": "find_ship",
        "inputSchema": taking,
        "outputSchema": {"type": "object", "properties": {"ship_id": ship_id}},
        "annotations": {"readOnlyHint": True},
    }
    fields = {"carrier": carrier, "ship_id": ship_id, "label_id": label}
    specs["deliver"] = {
        "name": "deliver",
        "inputSchema": {"type": "object", "properties": fields, "required": [*fields]},
        "outputSchema": {
            "type": "object",
            "properties": {"done_id": done},
            "required": ["done_id"],
        },
        "annotations": {"readOnlyHint": False, "idempotentHint": True},
    }
    tools = {name: read_contract(spec) for name, spec in specs.items()}
    shipped = {
        "after": "ship",
        "when": "acted",
        "read": "find_ship",
        "with": {"label_id": "label_id"},
        "shows": {"required": ["ship_id"]},
    }
    posts = [read_postcondition(BOOKED, tools), read_postcondition(shipped, tools)]
    task = read_task("deliver a return", {"parcel_id": PARCEL}, done)
    found = plan(tools, task, depth=12, errors=True, postconditions=posts)
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == (
        "try:\n"
        "    c1 = book(parcel_id=parcel_id)\n"
        "except ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n'
        "        try:\n"
        "            c2 = ship(label_id=c1.label_id)\n"
        "        except ToolError:\n"
        "            c2 = retry(find_ship(label_id=c1.label_id))\n"
        '            if "ship_id" in c2:\n'
        "                c3 = retry(deliver(carrier=c1.carrier,"
        " ship_id=c2.ship_id, label_id=c1.label_id))\n"
        "                return c3.done_id\n"
        "            else:\n"
        "                try:\n"
        "                    c3 = ship(label_id=c1.label_id)\n"
        "                except ToolError:\n"
        "                    stop(c1.label_id)\n"
        "                c4 = retry(deliver(carrier=c1.carrier,"
        " ship_id=c3.ship_id, label_id=c1.label_id))\n"
        "                return c4.done_id\n"
        "        c3 = retry(deliver(carrier=c1.carrier,"
        " ship_id=c2.ship_id, label_id=c1.label_id))\n"
        "        return c3.done_id\n"
        "    else:\n"
        "        try:\n"
        "            c2 = book(parcel_id=parcel_id)\n"
        "        except ToolError:\n"
        "            stop(parcel_id)\n"
        "        try:\n"
        "            c3 = ship(label_id=c2.label_id)\n"
        "        except ToolError:\n"
        "            c3 = retry(find_ship(label_id=c2.label_id))\n"
        '            if "ship_id" in c3:\n'
        "                c4 = retry(deliver(carrier=c1.carrier,"
        " ship_id=c3.ship_id, label_id=c2.label_id))\n"
        "                return c4.done_id\n"
        "            else:\n"
        "                try:\n"
        "                    c4 = ship(label_id=c2.label_id)\n"
        "                except ToolError:\n"
        "                    stop(c2.label_id)\n"
        "                c5 = retry(deliver(carrier=c1.carrier,"
        " ship_id=c4.ship_id, label_id=c2.label_id))\n"
        "                return c5.done_id\n"
        "        c4 = retry(deliver(carrier=c1.carrier,"
        " ship_id=c3.ship_id, label_id=c2.label_id))\n"
        "        return c4.done_id\n"
        "c2 = retry(find_booking(parcel_id=parcel_id))\n"
        "try:\n"
        "    c3 = ship(label_id=c1.label_id)\n"
        "except ToolError:\n"
        "    c3 = retry(find_ship(label_id=c1.label_id))\n"
        '    if "ship_id" in c3:\n'
        "        c4 = retry(deliver(carrier=c2.carrier,"
        " ship_id=c3.ship_id, label_id=c1.label_id))\n"
        "        return c4.done_id\n"
        "    else:\n"
        "        try:\n"
        "            c4 = ship(label_id=c1.label_id)\n"
        "        except ToolError:\n"
        "            stop(c1.label_id)\n"
        "        c5 = retry(deliver(carrier=c2.carrier,"
        " ship_id=c4.ship_id, label_id=c1.label_id))\n"
        "        return c5.done_id\n"
        "c4 = retry(deliver(carrier=c2.carrier, ship_id=c3.ship_id, label_id=c1.label_id))\n"
        "return c4.done_id"
    )


def test_a_tool_whose_value_is_mined_apart_hides_no_tie_past_it() -> None:
    """`ask`, `ask1` and `ask2` return one schema, and the observations type the value `ask` and
    `ask2` return as `act`'s argument and `ask1`'s apart from it: the program calls `ask`, and
    `ask2`, which reaches the goal as `ask` does, is its tie, though `ask1` reaches none."""
    specs = {
        "act": TWINS["act"],
        "ask": {**TWINS["ask"], "outputSchema": TWIN_RESULT},
        "ask1": {**TWINS["other"], "name": "ask1", "outputSchema": TWIN_RESULT},
        "ask2": {**TWINS["ask"], "name": "ask2", "outputSchema": TWIN_RESULT},
    }
    tools = {name: read_contract(spec) for name, spec in specs.items()}
    calls = [
        {"tool": "ask", "arguments": {}, "result": {"v": "k1"}},
        {"tool": "ask2", "arguments": {}, "result": {"v": "k1"}},
        {"tool": "act", "arguments": {"x": "k1"}, "result": {"id": "id_1"}},
        {"tool": "ask1", "arguments": {}, "result": {"v": "z9"}},
    ]
    found = plan(tools, ACTED, depth=2, types=mine(calls, tools))
    assert found.program is not None
    assert render(found.program) == "c1 = ask()\nc2 = act(x=c1.v)\nreturn c2.id"
    assert found.ties == ("ask2",)


QUERY = {"type": "string", "pattern": "^q_[0-9]+$"}
FOUND_ID = {"type": "string", "pattern": "^id_[0-9]+$"}


def test_a_held_value_the_task_reads_from_no_input_gives_way_to_a_weak_program() -> None:
    """The task holds an id lying in the goal, `seen`, and requires the return read from the
    query: `find` reads the id the query names and may lack it, so the plan is weak, a key test
    returning the id found and stopping where none is."""
    find = read_contract(
        {
            "name": "find",
            "inputSchema": {"type": "object", "properties": {"q": QUERY}, "required": ["q"]},
            "outputSchema": {"type": "object", "properties": {"id": FOUND_ID}},
            "annotations": {"readOnlyHint": True},
        }
    )
    task = read_task("the id a query finds", {"q": QUERY, "seen": FOUND_ID}, FOUND_ID, reads=["q"])
    found = plan({"find": find}, task, depth=3)
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == (
        'c1 = find(q=q)\nif "id" in c1:\n    return c1.id\nelse:\n    stop(c1)'
    )


def test_a_guard_taken_surely_is_followed_by_a_weak_program_in_a_weak_search() -> None:
    """Every answer is a yes, so the guard is taken surely, and `act` may lack its id: past the
    ask the search goes on weak, and the program tests the id it returns, stopping where none
    is."""
    done = {"type": "string", "pattern": "^done_[0-9]+$"}
    asking = _required("ask", {}, {"answer": {"const": "yes"}}, {"readOnlyHint": True})
    act = read_contract(
        {
            "name": "act",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {"type": "object", "properties": {"done_id": done}},
        }
    )
    answered = read_policy(
        {
            "name": "the user answers before an action",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "start",
                    "tool": "ask",
                    "result": {"properties": {"answer": {"const": "yes"}}},
                    "to": "agreed",
                },
                {"from": "start", "tool": "act", "to": "violated"},
            ],
        }
    )
    found = plan(
        {"ask": asking, "act": act}, read_task("act", {}, done), policies=[answered], depth=3
    )
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == (
        'c1 = ask()\nc2 = act()\nif "done_id" in c2:\n    return c2.done_id\nelse:\n    stop(c2)'
    )


STEP = {"type": "string", "pattern": "^x_[0-9]+$"}


def test_a_key_test_s_other_side_past_an_owed_call_takes_no_step_past_the_bound() -> None:
    """`find` may return the id and always a token, and leaves an acknowledgment owed; past it
    the id is returned after `ack`, and without it only `slow1` and `slow2` reach one, through
    the token. Within 3 calls and tests the side lacking the id acknowledges and stops, `slow1`
    and `slow2` being two steps past the bound. Within 4, the strong path is found."""
    find = read_contract(
        {
            "name": "find",
            "inputSchema": {"type": "object", "properties": {"q": QUERY}, "required": ["q"]},
            "outputSchema": {
                "type": "object",
                "properties": {"id": FOUND_ID, "token": TOKEN},
                "required": ["token"],
            },
            "annotations": {"readOnlyHint": True},
        }
    )
    tools = {
        "find": find,
        "ack": _required("ack", {}, {"ok": {"const": True}}),
        "slow1": _required("slow1", {"token": TOKEN}, {"x": STEP}, {"readOnlyHint": True}),
        "slow2": _required("slow2", {"x": STEP}, {"id": FOUND_ID}, {"readOnlyHint": True}),
    }
    owed = read_policy(
        {
            "name": "a find is acknowledged",
            "initial": "s0",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {"from": "s0", "tool": "find", "to": "owed"},
                {"from": "owed", "tool": "ack", "to": "s0"},
            ],
        }
    )
    task = read_task("an id", {"q": QUERY}, FOUND_ID)
    short = plan(tools, task, depth=3, policies=[owed])
    assert short.program is not None
    assert render(short.program) == (
        'c1 = find(q=q)\nif "id" in c1:\n    c2 = ack()\n    return c1.id\nelse:\n'
        "    c2 = ack()\n    stop(c1)"
    )
    found = plan(tools, task, depth=4, policies=[owed])
    assert found.program is not None
    assert found.strong
    assert render(found.program) == (
        "c1 = find(q=q)\nc2 = ack()\nc3 = slow1(token=c1.token)\nc4 = slow2(x=c3.x)\nreturn c4.id"
    )


def test_the_next_goal_s_weak_search_reuses_its_strong_search_s_failures() -> None:
    """No tool returns a `zz`, so the plan falls to the id, and `find` may lack it: the program
    is weak. Toward the id the search fails strong first, and the weak search, testing the key,
    searches its other side strong, where the failures the strong search found stand: within 3
    calls and tests it spends 12 expansions."""
    echo = _required("echo", {"q": QUERY}, {"q": QUERY}, {"readOnlyHint": True})
    find = read_contract(
        {
            "name": "find",
            "inputSchema": {"type": "object", "properties": {"q": QUERY}, "required": ["q"]},
            "outputSchema": {"type": "object", "properties": {"id": FOUND_ID}},
            "annotations": {"readOnlyHint": True},
        }
    )
    unreached = {"type": "string", "pattern": "^zz_[0-9]+$"}
    task = read_task("a zz, else an id", {"q": QUERY}, unreached, fallbacks=[FOUND_ID])
    found = plan({"echo": echo, "find": find}, task, depth=3)
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == (
        'c1 = find(q=q)\nif "id" in c1:\n    return c1.id\nelse:\n    stop(c1)'
    )
    assert found.expanded == 11


def test_an_unsure_guard_is_tested_past_a_sure_one_whose_side_reaches_nothing() -> None:
    """`ask` always answers yes, which one policy reads, and says whether the user agrees, which
    another reads before it allows `act`: past the sure guard the agreement is possible only,
    and `act` may break the second policy there, so the plan tests the agreement, acting where
    it is given and stopping where it is not."""
    done = {"type": "string", "pattern": "^done_[0-9]+$"}
    ask = _required(
        "ask", {}, {"answer": {"const": "yes"}, "ok": {"type": "boolean"}}, {"readOnlyHint": True}
    )
    act = _required("act", {}, {"done_id": done})
    heard = read_policy(
        {
            "name": "the user is heard",
            "initial": "start",
            "bad": [],
            "transitions": [
                {
                    "from": "start",
                    "tool": "ask",
                    "result": {"properties": {"answer": {"const": "yes"}}},
                    "to": "heard",
                }
            ],
        }
    )
    agreed = read_policy(
        {
            "name": "the user agrees before an action",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "start",
                    "tool": "ask",
                    "result": {"properties": {"ok": {"const": True}}},
                    "to": "agreed",
                },
                {"from": "start", "tool": "act", "to": "violated"},
            ],
        }
    )
    found = plan(
        {"ask": ask, "act": act}, read_task("act", {}, done), depth=3, policies=[heard, agreed]
    )
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == (
        "c1 = ask()\nif c1.ok in (True,):\n    c2 = act()\n    return c2.done_id\n"
        "else:\n    stop(c1.ok)"
    )


def test_a_fixed_argument_s_value_outside_the_goal_leaves_the_weak_programs_ranked() -> None:
    """`afind` may lack the id and is retried, its mode fixed to "fast"; `bmake` returns one
    but may fail, having acted. The goal also admits null, which no value the task holds is,
    so the weak programs are ranked: the one stopping only past `bmake`'s error is chosen over
    the one stopping where `afind` found no id."""
    mode = {"enum": ["fast", "slow"]}
    afind = read_contract(
        {
            "name": "afind",
            "inputSchema": {
                "type": "object",
                "properties": {"q": QUERY, "mode": mode},
                "required": ["q"],
            },
            "outputSchema": {"type": "object", "properties": {"id": FOUND_ID}},
            "annotations": {"readOnlyHint": True},
        }
    )
    bmake = read_contract(
        {
            "name": "bmake",
            "inputSchema": {"type": "object", "properties": {"q": QUERY}, "required": ["q"]},
            "outputSchema": {
                "type": "object",
                "properties": {"id": FOUND_ID},
                "required": ["id"],
            },
            "annotations": {"destructiveHint": True, "idempotentHint": False},
        }
    )
    goal = {"anyOf": [FOUND_ID, {"type": "null"}]}
    task = read_task("an id", {"q": QUERY}, goal, constants={"afind": {"mode": "fast"}})
    found = plan({"afind": afind, "bmake": bmake}, task, depth=4, errors=True)
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == (
        "try:\n    c1 = bmake(q=q)\nexcept ToolError:\n"
        "    c1 = retry(afind(q=q, mode='fast'))\n"
        '    if "id" in c1:\n        return c1.id\n    else:\n        stop(c1)\n'
        "return c1.id"
    )


def test_a_tie_past_many_failed_first_calls_is_found_within_the_ranking_budget() -> None:
    """Fourteen tools each return a value of their own, which `d` turns into a `g`, and each
    leaves an obligation no call settles; `m0` to `m4` reach a `g` in a chain, and `z0` starts
    the same chain. The plan is the chain from `m0`, and `z0` is its tie: the first calls the
    search found failing are not searched again where ties are sought, so the expansions the
    ties may spend reach `z0`."""
    goal = {"type": "string", "pattern": "^g_[0-9]+$"}
    steps = [{"type": "string", "pattern": f"^s{i}_[0-9]+$"} for i in range(4)]
    values = [{"type": "string", "pattern": f"^v{i:02d}_[0-9]+$"} for i in range(14)]
    tools = {
        f"f{i:02d}": _required(f"f{i:02d}", {}, {"v": value}) for i, value in enumerate(values)
    }
    tools["d"] = _required("d", {"a": {"anyOf": values}}, {"g": goal})
    tools["m0"] = _required("m0", {}, {"s": steps[0]})
    for i in range(1, 4):
        tools[f"m{i}"] = _required(f"m{i}", {"s": steps[i - 1]}, {"s": steps[i]})
    tools["m4"] = _required("m4", {"s": steps[3]}, {"g": goal})
    tools["z0"] = _required("z0", {}, {"s": steps[0]})
    owed = read_policy(
        {
            "name": "a value of its own is never settled",
            "initial": "s0",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {"from": "s0", "tool": name, "to": "owed"} for name in tools if name[0] == "f"
            ],
        }
    )
    found = plan(tools, read_task("a g", {}, goal), depth=5, policies=[owed])
    assert found.program is not None
    assert found.strong
    assert render(found.program) == (
        "c1 = m0()\nc2 = m1(s=c1.s)\nc3 = m2(s=c2.s)\nc4 = m3(s=c3.s)\nc5 = m4(s=c4.s)\nreturn c5.g"
    )
    assert found.ties == ("z0",)


def test_a_field_the_goal_needs_after_one_refused_apart_is_tested() -> None:
    """`find`'s result is a reference to a resource whose `a` is one object another resource
    holds too, which compiled apart is refused, and whose `id`, after it, the goal needs and
    `find` may lack: the plan tests the id all the same."""
    shared: dict[str, Any] = {"$ref": "#/$defs/U"}

    def resource(name: str, properties: dict[str, Any]) -> dict[str, Any]:
        return {
            "$id": f"https://example.com/{name}",
            "$defs": {"U": {"type": "integer"}},
            "type": "object",
            "properties": properties,
        }

    output = {
        "$ref": "#/$defs/R1",
        "$defs": {
            "R1": resource("one", {"a": shared, "id": FOUND_ID}),
            "R2": resource("two", {"x": shared}),
        },
    }
    find = read_contract(
        {
            "name": "find",
            "inputSchema": {"type": "object", "properties": {"q": QUERY}, "required": ["q"]},
            "outputSchema": output,
            "annotations": {"readOnlyHint": True},
        }
    )
    found = plan({"find": find}, read_task("an id", {"q": QUERY}, FOUND_ID), depth=3)
    assert found.program is not None
    assert render(found.program) == (
        'c1 = find(q=q)\nif "id" in c1:\n    return c1.id\nelse:\n    stop(c1)'
    )


def test_a_goal_test_meets_the_failure_a_guard_on_the_same_values_found() -> None:
    """`get`'s `f` is a, b or c, a policy reads whether it is a or b and stays where it is, and
    two acknowledgments are owed before any return. The test of `f` into the goal, a or b,
    narrows it as the guard does, so its search past `get` meets the failure already found
    there, both acknowledgments still owed: the plan acknowledges first, within 46 expansions
    over the bounds of 4."""
    f = {"enum": ["a", "b", "c"]}
    tools = {
        "get": _required("get", {}, {"f": f}, {"readOnlyHint": True}),
        "ack1": _required("ack1", {}, {"ok": {"const": True}}, {"readOnlyHint": True}),
        "ack2": _required("ack2", {}, {"ok": {"const": True}}, {"readOnlyHint": True}),
    }
    loop = read_policy(
        {
            "name": "a read is noted",
            "initial": "s0",
            "bad": [],
            "transitions": [
                {
                    "from": "s0",
                    "tool": "get",
                    "result": {"properties": {"f": {"enum": ["a", "b"]}}},
                    "to": "s0",
                }
            ],
        }
    )
    owed = read_policy(
        {
            "name": "two acknowledgments are owed",
            "initial": "owed",
            "bad": [],
            "pending": ["owed", "mid"],
            "transitions": [
                {"from": "owed", "tool": "ack1", "to": "mid"},
                {"from": "mid", "tool": "ack2", "to": "done"},
            ],
        }
    )
    task = read_task("an f", {}, {"enum": ["a", "b"]})
    found = plan(tools, task, depth=4, policies=[loop, owed])
    assert found.program is not None
    assert not found.strong
    assert render(found.program) == (
        "c1 = ack1()\nc2 = ack2()\nc3 = get()\nif c3.f in ('a', 'b',):\n    return c3.f\n"
        "else:\n    stop(c3.f)"
    )
    assert found.expanded == 39


_PATTERNED = {"type": "object", "patternProperties": {"^a": {}}}
_NOTHING = {"type": "object", "properties": {}}
#: A JSON value, as a recursion: the set `{}` compiles to beside a pattern.
_JSON = {
    "anyOf": [
        {"type": ["null", "boolean", "number", "string"]},
        {"type": "array", "items": {"$ref": "#/$defs/json"}},
        {"type": "object", "additionalProperties": {"$ref": "#/$defs/json"}},
    ]
}


@pytest.mark.parametrize(
    "result",
    [
        {"type": "object", "properties": {"a": {}}},
        {"type": "object", "properties": {"a": {}}, "required": ["a"]},
        {"type": "object", "properties": {"a": {"type": "integer"}}},
        {"type": "object", "properties": {"a": {}, "b": {"type": "string"}}},
        {"type": "object", "properties": {"ab": {"type": "array"}}, "additionalProperties": False},
    ],
    ids=["a-field", "a-required-field", "an-integer-field", "two-fields", "a-closed-record"],
)
def test_a_strong_program_toward_a_goal_keyed_by_a_pattern_is_proven(
    result: dict[str, object],
) -> None:
    """The goal's clause keyed by `^a` holds any value, and a field of the result named by the
    pattern holds one: valgebra reads the field's name as a word of the pattern's language."""
    tools = _library({"name": "get", "inputSchema": _NOTHING, "outputSchema": result})
    task = read_task("t", {}, _PATTERNED)
    found = plan(tools, task)
    assert found.strong
    assert found.program is not None
    assert render(found.program) == "c1 = get()\nreturn c1"
    checked = verify(found.program, tools, task)
    assert checked.count("proven") == len(checked.links), checked.links


def test_every_strong_program_toward_a_drawn_goal_keyed_by_patterns_is_proven() -> None:
    """The planner's cells and the verifier read one result against one goal alike: a program
    the planner calls strong toward a goal whose clauses are keyed by patterns, beside a catch-all
    or none, holds every link proven, over results naming fields some pattern names."""
    values = [{}, True, {"type": "integer"}, {"type": "string"}, {"$ref": "#/$defs/json"}]
    patterns = ["^a", "b$", "^a.", "."]
    draw = random.Random(0)
    strong = 0
    for _ in range(60):
        names = draw.sample(["a", "ab", "b", "ba"], draw.randint(1, 3))
        result: dict[str, Any] = {
            "type": "object",
            "properties": {name: draw.choice(values) for name in names},
            "$defs": {"json": _JSON},
        }
        if draw.random() < 0.5:
            result["required"] = draw.sample(names, draw.randint(1, len(names)))
        if draw.random() < 0.4:
            result["additionalProperties"] = False
        keyed = draw.sample(patterns, draw.randint(1, 2))
        goal: dict[str, Any] = {
            "type": "object",
            "patternProperties": {pattern: draw.choice(values) for pattern in keyed},
            "$defs": {"json": _JSON},
        }
        if draw.random() < 0.3:
            goal["additionalProperties"] = draw.choice([False, {"type": "integer"}, {}])
        tools = _library({"name": "get", "inputSchema": _NOTHING, "outputSchema": result})
        task = read_task("t", {}, goal)
        found = plan(tools, task, weak=False)
        if found.program is None:
            continue
        strong += 1
        checked = verify(found.program, tools, task)
        assert checked.count("proven") == len(checked.links), (result, goal, checked.links)
    # The draws reach both outcomes: a result inside the goal, and one outside it.
    assert 10 < strong < 50


def _dotted(name: str, argument: str, takes: dict[str, Any], gives: dict[str, Any]) -> Contract:
    """Return a tool ``name`` taking ``argument`` in ``takes`` and returning ``{"v": gives}``."""
    return read_contract(
        {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": {argument: takes},
                "required": [argument],
            },
            "outputSchema": {"type": "object", "properties": {"v": gives}, "required": ["v"]},
        }
    )


def test_two_places_one_dotted_text_spells_are_two_predicates_and_written_apart() -> None:
    # MCP allows a dot in a tool's name and JSON Schema in a property's: the argument `c` of
    # `a.b` and the argument `b.c` of `a` are two places. Read under one predicate, the integer
    # the task holds would fill `a`'s string; each takes its own, and the plan verifies.
    tools = {
        "a.b": _dotted("a.b", "c", {"type": "integer"}, {"type": "string"}),
        "a": _dotted("a", "b.c", {"type": "string"}, {"type": "boolean"}),
    }
    task = read_task("t", {"n": {"type": "integer"}}, {"type": "boolean"})
    names = [name for predicate in predicates(tools, task) for name in predicate.names]
    assert ("argument", "a.b", "c") in names
    assert ("argument", "a", "b.c") in names
    found = plan(tools, task)
    assert found.program is not None
    assert render(found.program) == 'c1 = a_b(c=n)\nc2 = a(**{"b.c": c1.v})\nreturn c2.v'
    checked = verify(found.program, tools, task)
    assert {link.verdict for link in checked.links} == {"proven"}
    claims = {link.claim for link in checked.links}
    assert {"n <= a_b.c", 'c1.v <= a["b.c"]'} <= claims
    # The integer passed to `a` lies outside its own argument's set, and the note names that
    # place as the program writes it, with the test a program writes into it.
    wrong = critique('c1 = a(**{"b.c": n})\nreturn c1.v', tools, task)
    assert not wrong.accepted
    assert wrong.notes[0] == (
        'refuted: n <= a["b.c"] (line 1); 0 lies outside; no value n may hold lies in a["b.c"]: '
        "pass another value"
    )


def test_a_reason_names_no_argument_the_task_fixes_and_writes_each_place_as_a_program_does() -> (
    None
):
    # Neither argument of `a.b` is filled by a result or an input; the task fixes `text`, so the
    # reason names `to` alone, written as the program writes the tool, `a_b`.
    said = read_contract(
        {
            "name": "a.b",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}, "to": {"type": "string"}},
                "required": ["text", "to"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"v": {"type": "boolean"}},
                "required": ["v"],
            },
        }
    )
    task = read_task("t", {}, {"type": "boolean"}, constants={"a.b": {"text": "hi"}})
    found = plan({"a.b": said}, task)
    assert found.program is None
    assert found.reason is not None
    assert found.reason.endswith(
        "; no tool's result guarantees a value for a_b.to, which no value the task holds meets"
        + _may_fix("a_b.to")
    )


def _counting(arguments: dict[str, Any], name: str = "count") -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": arguments, "required": [*arguments]},
            "outputSchema": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
            },
            "annotations": {"readOnlyHint": True},
        },
        refuses=True,
    )


@pytest.mark.parametrize("constants", [{}, {"count": {"scope": "all"}}])
def test_a_call_that_may_refuse_ends_the_run_where_the_path_holds_no_value(
    constants: dict[str, Any],
) -> None:
    # An error binds nothing, and neither the task nor a constant it fixes gives a value to stop
    # on: the error ends the run, a state no action applies in (Cimatti et al. 2003, Def. 2.10).
    arguments = {"scope": {"type": "string"}} if constants else {}
    tools = {"count": _counting(arguments)}
    task = read_task("how many", {}, {"type": "integer"}, constants=constants)
    found = plan(tools, task)
    assert found.program is not None
    assert not found.strong
    called = "c1 = count(scope='all')" if constants else "c1 = count()"
    assert render(found.program) == f"{called}\nreturn c1.n"
    assert found.uncovered == (Uncovered("", "an error of count", (), 0),)
    checked = verify(found.program, tools, task)
    assert [(gap.where, gap.ref) for gap in checked.gaps] == [("", "an error of count")]
    assert checked.verified
    assert plan(tools, task, weak=False).program is None


def test_no_call_is_left_bare_where_its_error_leaves_an_obligation_open() -> None:
    # `count` owes a `settle`, which takes the number it returned: after its error nothing can
    # pay what is owed and the task holds no value, so the error may not end the run.
    number = {"type": "integer"}
    tools = {"count": _counting({}), "settle": _closed("settle", {"n": number}, {"out": number})}
    policy = read_policy(
        {
            "name": "settled",
            "initial": "even",
            "pending": ["owed"],
            "bad": [],
            "transitions": [
                {"from": "even", "tool": "count", "to": "owed"},
                {"from": "owed", "tool": "settle", "to": "even"},
            ],
        }
    )
    task = read_task("how many", {}, number)
    assert plan(tools, task).program is not None
    found = plan(tools, task, policies=(policy,))
    assert found.program is None
    assert found.reason is not None
    assert "refuse" not in found.reason


def test_a_refusal_of_a_call_given_no_value_stops_on_the_task_s_first_input_by_name() -> None:
    # A constant the task fixes names no value of the program, and no call is made before, so
    # the stop names an input, though no argument reads it.
    tools = {"count": _counting({"scope": {"type": "string"}})}
    task = read_task(
        "how many",
        {"k": {"type": "string"}, "a": {"type": "string"}},
        {"type": "integer"},
        constants={"count": {"scope": "all"}},
    )
    found = plan(tools, task)
    assert found.program is not None
    written = "try:\n    c1 = count(scope='all')\nexcept ToolError:\n    stop(a)\nreturn c1.n"
    assert render(found.program) == written
    assert [(gap.where, gap.ref) for gap in found.uncovered] == [("error:count", "a")]
    assert critique(written, tools, task).notes == ("uncovered: a (at error:count)",)


def test_a_refusal_past_calls_stops_on_the_last_result_the_path_holds() -> None:
    # The policy lets no `count` come before `open` and `look`, and the stop after `count` errs
    # names the result of the last of them rather than the task's input.
    tools = {
        "count": _counting({}),
        "open": _reading("open", {"type": "object"}),
        "look": _reading("look", {"type": "object"}),
    }
    policy = read_policy(
        {
            "name": "open, then look",
            "initial": "shut",
            "bad": ["early"],
            "transitions": [
                {"from": "shut", "tool": "open", "to": "opened"},
                {"from": "opened", "tool": "look", "to": "looked"},
                {"from": "shut", "tool": "count", "to": "early"},
                {"from": "opened", "tool": "count", "to": "early"},
            ],
        }
    )
    task = read_task("how many", {"k": {"type": "string"}}, {"type": "integer"})
    found = plan(tools, task, policies=(policy,))
    assert found.program is not None
    assert render(found.program) == (
        "c1 = open()\nc2 = look()\ntry:\n    c3 = count()\nexcept ToolError:\n    stop(c2)\n"
        "return c3.n"
    )


def test_an_error_nothing_handles_ranks_after_no_stop_and_before_a_stop_no_error_leads_to() -> None:
    # `a` stops on half of what it returns where no tool errs; `b` reaches the goal wherever it
    # answers, and its error ends the run where the policy lets no `a` follow it.
    halved = {"type": "object", "properties": {"n": {"type": "integer"}}}
    tools = {"a": _reading("a", halved), "b": _counting({}, "b")}
    policy = read_policy(
        {
            "name": "no a past b",
            "initial": "free",
            "bad": ["late"],
            "transitions": [
                {"from": "free", "tool": "b", "to": "past"},
                {"from": "past", "tool": "a", "to": "late"},
            ],
        }
    )
    task = read_task("how many", {}, {"type": "integer"})
    found = plan(tools, task, policies=(policy,))
    assert found.program is not None
    assert render(found.program) == "c1 = b()\nreturn c1.n"
    # Past `b`'s error, `a` stops on half where it errs, less than all.
    answered = plan(tools, task)
    assert answered.program is not None
    assert render(answered.program).startswith(
        "try:\n    c1 = b()\nexcept ToolError:\n    c1 = a()"
    )


def test_a_call_whose_error_ends_the_run_ranks_after_a_retried_one_stopping_on_as_much() -> None:
    # Each stops on the half of what it returns that lacks `n`; `b` refuses, and where the policy
    # lets no `r` follow it, its error ends the run, where `r`'s attempts end in an answer.
    lacking = {"type": "object", "properties": {"n": {"type": "integer"}}}
    tools = {
        "b": read_contract(
            {"name": "b", "inputSchema": {"type": "object"}, "outputSchema": lacking},
            refuses=True,
        ),
        "r": read_contract(
            {
                "name": "r",
                "inputSchema": {"type": "object"},
                "outputSchema": lacking,
                "annotations": {"readOnlyHint": True},
            }
        ),
    }
    policy = read_policy(
        {
            "name": "no r past b",
            "initial": "free",
            "bad": ["late"],
            "transitions": [
                {"from": "free", "tool": "b", "to": "past"},
                {"from": "past", "tool": "r", "to": "late"},
            ],
        }
    )
    task = read_task("how many", {}, {"type": "integer"})
    found = plan(tools, task, errors=True, policies=(policy,))
    assert found.program is not None
    assert render(found.program).startswith("c1 = retry(r())\n")


def test_a_call_that_may_err_ends_the_run_where_the_path_holds_no_value() -> None:
    tools = {"tally": _closed("tally", {}, {"n": {"type": "integer"}})}
    found = plan(tools, read_task("how many", {}, {"type": "integer"}), errors=True)
    assert found.program is not None
    assert render(found.program) == "c1 = tally()\nreturn c1.n"
    assert [(gap.where, gap.ref) for gap in found.uncovered] == [("", "an error of tally")]


def test_a_search_toward_a_later_goal_leaves_a_call_bare() -> None:
    task = read_task("how many", {}, {"type": "boolean"}, fallbacks=[{"type": "integer"}])
    found = plan({"count": _counting({})}, task)
    assert found.program is not None
    assert render(found.program) == "c1 = count()\nreturn c1.n"


@pytest.mark.parametrize("depth", range(1, 5))
def test_an_error_nothing_answers_toward_the_goal_is_answered_toward_a_later_one(
    depth: int,
) -> None:
    # The block counts from what the failed call's own step leaves, and `name` is one step more:
    # within one step the error ends the run, bare.
    tools = {"count": _counting({}), "name": _reading("name", {"type": "string"})}
    task = read_task("how many", {}, {"type": "integer"}, fallbacks=[{"type": "string"}])
    found = plan(tools, task, depth=depth)
    assert found.program is not None
    assert _longest(found.program) <= depth
    written = (
        "try:\n    c1 = count()\nexcept ToolError:\n    c1 = name()\n    return c1\nreturn c1.n"
    )
    assert render(found.program) == (written if depth > 1 else "c1 = count()\nreturn c1.n")


@pytest.mark.parametrize("before", [None, {"type": "boolean"}])
def test_a_stop_on_a_value_no_call_was_given_is_written_in_a_search_s_last_pass(
    before: dict[str, Any] | None,
) -> None:
    # The first pass tests one key of a result; were a stop on `i` written there, `f`'s error
    # would end in it, where the last answers it with `h`, which may reach the goal. A search
    # toward a later goal makes its passes as the first does.
    once = {"enum": ["a"]}
    tools = {
        "f": read_contract(
            {
                "name": "f",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {"u": once, "v": {"type": "integer"}},
                    "required": ["v"],
                },
            }
        ),
        "h": read_contract(
            {
                "name": "h",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {"type": "object", "properties": {"v": {"enum": ["a", "b"]}}},
                "annotations": {"readOnlyHint": True},
            }
        ),
    }
    goals = (once, []) if before is None else (before, [once])
    task = read_task("t", {"i": {"enum": ["a", "b"]}}, goals[0], fallbacks=goals[1])
    found = plan(tools, task, errors=True)
    assert found.program is not None
    call = found.program.calls[0]
    assert call.on_error is not None
    assert call.on_error.calls[0].tool == "h"


def test_a_refusal_of_a_call_given_a_value_stops_on_it() -> None:
    tools = {"count": _counting({"scope": {"type": "string"}})}
    found = plan(tools, read_task("how many", {"k": {"type": "string"}}, {"type": "integer"}))
    assert found.program is not None
    assert "stop(k)" in render(found.program)


@pytest.mark.parametrize(("members", "written"), [([True, 1], None), ([2, 1], "if c1.x in (1,):")])
def test_the_planner_writes_no_test_python_s_equality_and_a_run_s_part_on(
    members: list[Any], written: str | None
) -> None:
    # The goal holds 1 and the field may hold True, which Python holds equal to 1: the critic
    # refuses `c1.x in (1,)` there, so the search writes no such test.
    tools = {
        "g": read_contract(
            {
                "name": "g",
                "inputSchema": {"type": "object"},
                "outputSchema": {
                    "type": "object",
                    "properties": {"x": {"enum": members}},
                    "required": ["x"],
                },
                "annotations": {"readOnlyHint": True},
            }
        )
    }
    task = read_task("one", {}, {"const": 1}, stops={"g": {"type": "object"}})
    found = plan(tools, task)
    if written is None:
        assert found.program is None
        return
    assert found.program is not None
    text = render(found.program)
    assert written in text
    assert critique(text, tools, task).verification.verified


def test_a_stop_a_later_goal_s_program_takes_names_the_values_it_leaves() -> None:
    """No tool returns the first goal, and the second is met by one of the two values `f` returns:
    the search toward the second writes the stop on the other."""
    field = {"type": "object", "properties": {"x": {"enum": ["a", "b"]}}, "required": ["x"]}
    listed = {"name": "f", "inputSchema": {"type": "object"}, "outputSchema": field}
    task = read_task("one", {}, {"const": 9}, fallbacks=[{"const": "a"}])
    found = plan({"f": read_contract(listed)}, task)
    assert not found.strong
    assert [(one.ref, one.examples) for one in found.uncovered] == [("c1.x", ("b",))]


def test_the_planner_writes_no_guard_test_python_s_equality_and_a_run_s_part_on() -> None:
    # The policy allows a grasp after an answer that is True, and the answer may be 1, which
    # Python holds equal to True: the critic refuses `c2.confirmed in (True,)`, so the search
    # writes no such test, and no grasp.
    tools = _enumerated()
    either = read_contract(
        {
            "name": "confirm_with_user",
            "inputSchema": {
                "type": "object",
                "properties": {"action": ACTIONS, "purpose": PURPOSES, "object_id": OBJECT},
                "required": ["action", "purpose", "object_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"confirmed": {"type": ["boolean", "integer"]}},
                "required": ["confirmed"],
                "additionalProperties": False,
            },
        }
    )
    task = read_task("pick", {"name": {"type": "string"}, "hand": SIDES}, GRASPED, constants=INTENT)
    yes = read_policy(YES_FIRST)
    assert plan(tools, task, depth=8, policies=[yes]).program is not None
    found = plan({**tools, "confirm_with_user": either}, task, depth=8, policies=[yes])
    assert found.program is None or not _value_tests(found.program)


def test_the_search_tells_a_test_of_true_from_a_test_of_1(monkeypatch: pytest.MonkeyPatch) -> None:
    # Python holds `(True,) == (1,)`, so the search keeps each answer by the values' types too:
    # a boolean's cells part with 1, which Python holds equal to True, and not with True.
    searches: list[Any] = []
    solve = _Search.solve

    def seen(search: Any, *args: Any, **named: Any) -> Any:
        searches.append(search)
        return solve(search, *args, **named)

    monkeypatch.setattr(_Search, "solve", seen)
    tools = {
        "g": read_contract(
            {
                "name": "g",
                "inputSchema": {"type": "object"},
                "outputSchema": {
                    "type": "object",
                    "properties": {"x": {"type": "boolean"}},
                    "required": ["x"],
                },
            }
        )
    }
    plan(tools, read_task("one", {}, {"const": 1}, stops={"g": {"type": "object"}}))
    search = searches[0]
    cells = frozenset(
        at for at, cell in enumerate(search.abstraction.cells) if cell.values.is_valid(True)
    )
    assert cells
    assert [search.parts(cells, values) for values in [(True,), (1,), (True,), (1.0,)]] == [
        False,
        True,
        False,
        True,
    ]
    # Each answer is kept: a test asked again asks valgebra nothing.
    asked = 0

    def counted(*args: Any) -> bool:
        nonlocal asked
        asked += 1
        return apart(*args)

    rebind(monkeypatch, "apart", counted)
    assert [search.parts(cells, values) for values in [(True,), (1,), (1.0,)]] == [
        False,
        True,
        True,
    ]
    assert asked == 0
    # A list among the values takes no key, and is asked each time.
    assert [search.parts(cells, ([1],)) for _ in range(2)] == [False, False]
    assert asked == 2 * len(cells)
