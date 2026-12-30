"""A plan is one the verifier proves: its search steps a policy as the verifier's walk does."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning._orders import Reading, Sent
from valgebra_planning._search import _Search
from valgebra_planning.contracts import Contract, compile_schema, read_contract, read_task
from valgebra_planning.flows import read_flow
from valgebra_planning.planner import plan
from valgebra_planning.policy import Monitor, Policy, read_policy
from valgebra_planning.program import render
from valgebra_planning.verify import verify

STATUSES = ("ok", "missed", "dropped", "held")
AN_ID = {"type": "string", "pattern": "^id_"}
READS, AGAIN = {"readOnlyHint": True}, {"idempotentHint": True}


def _record(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": [*properties]}


def _answers(name: str, statuses: Any, hints: Any = None, given: Any = None) -> Contract:
    """Return a tool answering one of ``statuses``."""
    return read_contract(
        {
            "name": name,
            "inputSchema": _record(given or {}),
            "outputSchema": _record({"status": {"enum": [*statuses]}}),
            "annotations": hints or {},
        }
    )


def _step(source: str, target: str, by: str, *answered: str) -> dict[str, Any]:
    """Return a transition on a call of ``by``, a tool or a hint, answering one of ``answered``."""
    read = {"hint" if by.endswith("Hint") else "tool": by}
    result = {"result": _record({"status": {"enum": [*answered]}})} if answered else {}
    return {"from": source, "to": target, **read, **result}


def _rule(steps: list[dict[str, Any]], *pending: str) -> Policy:
    """Return the policy of ``steps`` from `a`, `bad` bad, each state it does not reach left out."""
    reached = {"a"}
    while more := {step["to"] for step in steps if step["from"] in reached} - reached:
        reached |= more
    return read_policy(
        {
            "name": "rule",
            "initial": "a",
            "bad": [state for state in ("bad",) if state in reached],
            "pending": [state for state in pending if state in reached],
            "transitions": [step for step in steps if step["from"] in reached],
        }
    )


def _open(found: Any, tools: Any, task: Any, policy: Policy, *, errors: bool) -> list[Any]:
    """Return each link of a plan's proof the verifier does not prove."""
    checked = verify(found.program, tools, task, errors=errors, policies=[policy])
    return [(link.where, link.verdict) for link in checked.links if link.verdict != "proven"]


ONCE = "c1 = look()\nreturn c1.status"
RETRIED = "c1 = retry(look())\nreturn c1.status"
#: The steps of a policy, the state a path may not end in, the statuses `look` answers and its
#: hints, and the plan answering the first status where no call errs, and where one may.
PROVEN: dict[str, tuple[list[dict[str, Any]], str, list[str], Any, str, str]] = {
    "an answer its tool never gives breaks no policy": (
        [_step("a", "bad", "look", "held")],
        "",
        ["ok"],
        AGAIN,
        ONCE,
        RETRIED,
    ),
    "a call that moves no policy is made again as it was made": (
        [_step("a", "a", "look"), _step("a", "bad", "walk")],
        "",
        ["ok"],
        READS,
        ONCE,
        RETRIED,
    ),
    "a second attempt is a call from where the first may have left the policy": (
        [_step("a", "b", "look"), _step("b", "bad", "look")],
        "",
        ["ok"],
        READS,
        ONCE,
        ONCE,
    ),
    "a third attempt is one from where the second may have": (
        [_step("a", "c", "look"), _step("c", "b", "look"), _step("b", "bad", "look")],
        "",
        ["ok"],
        AGAIN,
        ONCE,
        ONCE,
    ),
    "an attempt whose answer was not read may have acted": (
        [_step("a", "c", "look"), _step("c", "b", "look", "ok"), _step("c", "bad", "look")],
        "",
        ["ok"],
        READS,
        ONCE,
        ONCE,
    ),
    "a path ends on an error in what the call may have left with no answer read": (
        [_step("a", "b", "look"), _step("b", "c", "look", "ok")],
        "b",
        ["ok"],
        None,
        ONCE,
        "",
    ),
    "a side of an answer is stepped from where the last attempt is made": (
        [_step("a", "c", "look", "held"), _step("c", "b", "look")],
        "b",
        ["ok", "held"],
        READS,
        "c1 = look()\nif c1.status in ('ok',):\n    return c1.status\nelse:\n    stop(c1.status)",
        "",
    ),
    "a call of a tool a hint alone reads steps the policy": (
        [_step("a", "bad", "destructiveHint")],
        "",
        ["ok"],
        None,
        "",
        "",
    ),
}


@pytest.mark.parametrize(
    ("steps", "pending", "statuses", "hints", "sure", "erring"), PROVEN.values(), ids=PROVEN
)
def test_a_plan_reads_a_call_s_attempts_error_and_answer_as_the_walk_does(
    steps: list[dict[str, Any]],
    pending: str,
    statuses: list[str],
    hints: Any,
    sure: str,
    erring: str,
) -> None:
    tools = {"look": _answers("look", statuses, hints)}
    task = read_task("t", {}, {"enum": statuses[:1]})
    policy = _rule(steps, *pending)
    rendered = {}
    for errors in (False, True):
        found = plan(tools, task, policies=[policy], errors=errors, depth=2)
        rendered[errors] = "" if found.program is None else render(found.program)
        assert found.program is None or not _open(found, tools, task, policy, errors=errors)
    assert rendered == {False: sure, True: erring}


@pytest.mark.parametrize(
    ("per", "keys"),
    [(None, 6), ("id", 6), ("id", 0)],
    ids=["one-policy", "per-object", "past the values told apart"],
)
def test_an_answer_not_read_is_one_of_its_tool_s_where_the_plan_goes_on(
    per: str | None, keys: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`look` never answers `held`, which would refuse the walk its error is answered by."""
    monkeypatch.setattr("valgebra_planning._instances.KEYS", keys)
    at = {"id": AN_ID}
    tools = {
        "look": _answers("look", ["ok"], given=at),
        "walk": _answers("walk", ["held"], AGAIN, at),
    }
    steps = [_step("a", "lost", "look", "held"), _step("lost", "bad", "walk")]
    spec = {"name": "p", "initial": "a", "bad": ["bad"], "transitions": steps}
    policy = read_policy(spec | ({"per": per} if per else {}))
    task = read_task("t", {"at": AN_ID}, {"enum": ["ok"]}, fallbacks=[{"enum": ["held"]}])
    found = plan(tools, task, policies=[policy], errors=True, depth=3)
    assert found.program is not None
    assert render(found.program) == (
        "try:\n    c1 = look(id=at)\nexcept ToolError:\n    c1 = retry(walk(id=at))\n"
        "    return c1.status\nreturn c1.status"
    )
    assert _open(found, tools, task, policy, errors=True) == []


def test_an_answered_call_leaves_what_an_answer_of_its_set_may() -> None:
    """With no set of answers a result is any, and with the one it lies in it is one of that."""
    policy = _rule([_step("a", "b", "look", "ok"), _step("a", "c", "look", "held")])
    call, sent = ("look", compile_schema({})), frozenset({"a"})
    look = _answers("look", ["ok"])
    assert policy.answered(sent, *call) == {"a", "b", "c"}
    assert policy.answered(sent, *call, answers=look.returns) == {"a", "b"}
    assert policy.answered(sent, *call, result=look.returns) == {"b"}


def test_an_attempt_that_withdraws_the_value_it_is_given_is_not_made_twice() -> None:
    """The rule names `look` itself, so a second attempt would be given a value the first one
    withdrew; and a tool that acts withdraws, where the rule names none, what was read before it."""
    at = {"at": AN_ID}
    find = read_contract(
        {
            "name": "find",
            "inputSchema": _record({}),
            "outputSchema": _record(at),
            "annotations": READS,
        }
    )
    task = read_task("t", {}, {"enum": ["ok"]})
    rule = {"name": "just found", "sources": ["find"], "only": True, "fresh": True}
    flow = rule | {"sink": {"tool": "look", "argument": "at"}}
    for hints, named, retried in (
        (READS, {"fresh": ["look"]}, False),
        (READS, {"fresh": ["walk"]}, True),
        (READS, {}, True),
        (AGAIN, {}, False),
    ):
        tools = {"find": find, "look": _answers("look", ["ok"], hints, at)}
        flows = [read_flow(flow | named)]
        found = plan(tools, task, flows=flows, errors=True)
        assert found.program is not None
        assert ("retry(look(" in render(found.program)) is retried
        links = verify(found.program, tools, task, flows=flows, errors=True).links
        assert {link.verdict for link in links} == {"proven"}


def test_a_search_steps_a_policy_only_on_a_call_that_may_move_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each policy is told apart by the object, and a call it does not read splits none of it."""
    per = {"initial": "a", "bad": ["bad"], "per": "id"}
    policies = [
        read_policy(
            per
            | {
                "name": f"one {name}",
                "transitions": [_step("a", "b", name), _step("b", "bad", name)],
            }
        )
        for name in ("look", "scan")
    ]
    at = {"id": AN_ID}
    tools = {
        "look": _answers("look", ["ok"], given=at),
        "scan": _answers("scan", ["held"], given=at),
    }
    stepped: set[tuple[str, str]] = set()
    policed, step, inside = _Search.policed, Policy.step, []

    def searching(*args: Any, **rules: Any) -> Any:
        inside.append(True)
        try:
            return policed(*args, **rules)
        finally:
            inside.pop()

    def counted(self: Policy, states: Any, tool: str, *args: Any, **rules: Any) -> Any:
        if inside:
            stepped.add((self.name, tool))
        return step(self, states, tool, *args, **rules)

    monkeypatch.setattr(_Search, "policed", searching)
    monkeypatch.setattr(Policy, "step", counted)
    task = read_task("t", at, {"enum": ["held"]}, fallbacks=[{"enum": ["ok"]}])
    assert plan(tools, task, policies=policies, errors=False).program is not None
    assert stepped == {("one look", "look"), ("one scan", "scan")}


@st.composite
def libraries(draw: st.DrawFn) -> tuple[dict[str, Contract], Any, Policy, bool, int]:
    """Draw a few tools answering a status, a policy reading them, and a task for a status."""
    statuses = st.lists(st.sampled_from(STATUSES), min_size=1, max_size=3, unique=True)
    names = draw(st.lists(st.sampled_from(["grasp", "look"]), min_size=1, unique=True))
    tools = {
        name: _answers(
            name,
            draw(statuses),
            draw(st.sampled_from([{}, READS, AGAIN])),
            draw(st.sampled_from([{}, {}, {"id": AN_ID}])),
        )
        for name in names
    }
    by = st.sampled_from([*names, *names, "destructiveHint", "readOnlyHint"])
    steps = [
        _step(
            draw(st.sampled_from("abc")),
            draw(st.sampled_from(["a", "b", "c", "bad"])),
            draw(by),
            *draw(st.one_of(st.just([]), statuses)),
        )
        for _ in range(draw(st.integers(1, 5)))
    ]
    given_id = {"at": AN_ID} if draw(st.booleans()) else {}
    task = read_task("t", given_id, {"enum": draw(statuses)})
    policy = _rule(steps, *draw(st.sampled_from(["", "b"])))
    return tools, task, policy, draw(st.booleans()), draw(st.integers(1, 4))


@settings(deadline=None, max_examples=300)
@given(libraries())
def test_the_verifier_leaves_no_link_of_a_plan_open(
    drawn: tuple[dict[str, Contract], Any, Policy, bool, int],
) -> None:
    """A search steps a policy by every state the walk may hold, so a plan it returns is proven."""
    tools, task, policy, errors, depth = drawn
    found = plan(tools, task, policies=[policy], errors=errors, depth=depth)
    assert found.program is None or not _open(found, tools, task, policy, errors=errors)


def test_a_transition_is_asked_of_no_call_it_does_not_read() -> None:
    """Those of a call are found by its tool, its hints and the state, and none leaves a bad one."""
    steps = [
        _step("a", "b", "look"),
        _step("a", "bad", "look", "held"),
        _step("b", "a", "readOnlyHint", "ok"),
        _step("bad", "a", "look"),
        _step("a", "c", "walk"),
    ]
    policy = _rule(steps)
    called, answered = policy.reading("look", frozenset({"readOnlyHint"}))
    assert {state: [at.target for at in read] for state, read in called.items()} == {"a": ["b"]}
    assert {state: [at.target for at in read] for state, read in answered.items()} == {
        "a": ["bad"],
        "b": ["a"],
    }
    assert policy.reading("scan", frozenset()) == ({}, {})
    held = frozenset({"a", "bad"})
    assert policy.step(held, "scan", compile_schema({})) is held


def test_instances_told_apart_no_longer_step_by_the_answer_a_test_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Past the bound on the values told apart one set of states stands for every instance, and a
    drop that missed moves it nowhere, so the grasp is planned on that side of a test alone."""
    monkeypatch.setattr("valgebra_planning._instances.KEYS", 0)
    drop = _answers("drop", ["ok", "missed"], given={"id": AN_ID})
    grasp = _answers("grasp", ["held"], given={"id": AN_ID, "status": {"enum": ["ok", "missed"]}})
    spec = {
        "name": "a dropped object is not grasped",
        "per": "id",
        "initial": "a",
        "bad": ["bad"],
        "transitions": [_step("a", "b", "drop", "ok"), _step("b", "bad", "grasp")],
    }
    tools, task = {"drop": drop, "grasp": grasp}, read_task("t", {"at": AN_ID}, {"enum": ["held"]})
    found = plan(tools, task, policies=[policy := read_policy(spec)])
    assert found.program is not None
    assert render(found.program) == (
        "c1 = drop(id=at)\nif c1.status in ('ok',):\n    stop(c1.status)\nelse:\n"
        "    c2 = grasp(id=at, status=c1.status)\n    return c2.status"
    )
    assert _open(found, tools, task, policy, errors=False) == []


def _reached(policy: Policy, tool: Contract, *, held: bool = True) -> frozenset[str]:
    """Return the states a policy may hold once a call of ``tool`` got no answer.

    ``held`` says whoever reads its answers holds each to its contract, as a run does.
    """
    monitor = Monitor(policy)
    monitor.unread(tool.name, {}, tool.hints, answers=tool.returns if held else None)
    return monitor.held()


def test_a_call_no_answer_came_for_reaches_what_an_answer_of_its_tool_leads_to() -> None:
    """Two tools one transition reads by their hint answer in two sets, each read in its own."""
    tools = _answers("look", ["ok"], READS), _answers("scan", ["held"], READS)
    look, scan = tools
    policy = _rule([_step("a", "b", "readOnlyHint", "held")])
    assert _reached(policy, look) == {"a"}
    assert _reached(policy, scan) == {"a", "b"}
    # A server may answer outside its schema, so a proxy reads any answer.
    assert _reached(policy, look, held=False) == {"a", "b"}
    # Beside another call out each is read so too, one reading kept for each set of answers.
    read = {
        tool.name: [
            Reading.of(policy, Sent(tool.name, {}, tool.hints, answers=answers)).targets
            for answers in (tool.returns, None)
        ]
        for tool in tools
    }
    assert read == {"look": [set(), {"b"}], "scan": [{"b"}, {"b"}]}
    assert len(policy.readings) == 3


def test_a_call_no_answer_came_for_reaches_no_state_an_earlier_transition_leaves_none_to() -> None:
    held, any_status = ["held"], ["ok", "held"]
    look = _answers("look", any_status)
    earlier = _rule([_step("a", "b", "look", *any_status), _step("a", "c", "look", *held)])
    assert _reached(earlier, look) == {"a", "b"}
    later = _rule([_step("a", "c", "look", *held), _step("a", "b", "look", *any_status)])
    assert _reached(later, look) == {"a", "b", "c"}
