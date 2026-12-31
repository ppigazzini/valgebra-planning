from __future__ import annotations

import functools
import inspect
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from open_sets import SPARSE
from reached_part import reached_part

from valgebra_planning import _orders
from valgebra_planning import policy as policy_module
from valgebra_planning import proxy as proxy_module
from valgebra_planning import run as run_module
from valgebra_planning._valgebra import Sampler, compile_schema, json_key
from valgebra_planning.contracts import Contract, inside, meet, read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.planner import plan
from valgebra_planning.policy import Monitor, Policy, check_policy, read_policy
from valgebra_planning.program import render
from valgebra_planning.proxy import Gate
from valgebra_planning.run import ToolError, blame, run
from valgebra_planning.verify import verify

EXAMPLE = Path(__file__).parent.parent / "examples" / "parcels"
TOOLS = {
    contract.name: contract
    for contract in map(
        read_contract, json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))["tools"]
    )
}
SETTLE = next(
    read_task(spec["name"], spec["inputs"], spec["goal"])
    for spec in json.loads((EXAMPLE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    if spec["name"] == "settle a parcel"
)
FREIGHT = read_policy(
    json.loads((EXAMPLE / "policies.json").read_text(encoding="utf-8"))["policies"][0]
)


def _policy_links(program: Any, policy: Any = FREIGHT) -> dict[str, str]:
    checked = verify(program, TOOLS, SETTLE, policies=[policy])
    return {link.where: link.verdict for link in checked.links if link.claim.startswith("policy")}


def test_the_monitor_reads_a_trace_call_by_call() -> None:
    approved = Monitor(FREIGHT)
    assert not approved.observe("approve_freight", {"parcel_id": "pcl_1"})
    assert not approved.observe("book_freight_return", {"parcel_id": "pcl_1"})
    unapproved = Monitor(FREIGHT)
    assert not unapproved.observe("find_parcel", {"tracking": "x"})
    assert unapproved.observe("book_freight_return", {"parcel_id": "pcl_1"})
    assert unapproved.violations == ["freight approved first: book_freight_return reached violated"]


def test_a_rule_about_one_parcel_reads_as_a_rule_about_any_two_calls() -> None:
    # A policy carries no value from one call to another: an approval of one parcel lets the
    # booking of another through, where a parametric monitor would keep one instance a parcel.
    monitor = Monitor(FREIGHT)
    assert not monitor.observe("approve_freight", {"parcel_id": "pcl_1"})
    assert not monitor.observe("book_freight_return", {"parcel_id": "pcl_2"})
    assert monitor.violations == []


def test_a_program_planned_without_the_policy_is_refuted_on_its_freight_path_alone() -> None:
    found = plan(TOOLS, SETTLE)
    assert found.program is not None
    verdicts = _policy_links(found.program)
    assert verdicts.pop("then.then") == "refuted"
    assert set(verdicts.values()) == {"proven"}


def test_a_program_planned_under_the_policy_approves_first_and_is_proven() -> None:
    found = plan(TOOLS, SETTLE, policies=[FREIGHT])
    assert found.strong
    assert found.program is not None
    text = render(found.program)
    assert text.index("approve_freight(") < text.index("book_freight_return(")
    assert text.count("approve_freight(") == 1
    assert set(_policy_links(found.program).values()) == {"proven"}


def test_a_guard_the_arguments_only_overlap_leaves_the_policy_undecided() -> None:
    heavy = read_policy(
        {
            "name": "no freight over 25 kg",
            "initial": "ok",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "ok",
                    "tool": "book_freight_return",
                    "arguments": {"properties": {"weight_g": {"minimum": 25001}}},
                    "to": "violated",
                }
            ],
        }
    )
    found = plan(TOOLS, SETTLE)
    assert found.program is not None
    verdicts = _policy_links(found.program, heavy)
    assert verdicts.pop("then.then") == "undecided"
    assert set(verdicts.values()) == {"proven"}
    assert plan(TOOLS, SETTLE, policies=[heavy], weak=False).program is None


def test_a_run_under_the_monitor_reports_what_the_static_check_refutes() -> None:
    plain = plan(TOOLS, SETTLE).program
    policed = plan(TOOLS, SETTLE, policies=[FREIGHT]).program
    assert plain is not None
    assert policed is not None
    rng = random.Random(4)

    def answer(name: str) -> Any:
        whole = TOOLS[name].result()
        return lambda **_: rng.choice(Sampler(whole.root, rng).draw(whole.schema, 8))

    tools = {name: answer(name) for name in TOOLS if TOOLS[name].returns is not None}
    tracking = SETTLE.held["tracking"][0]
    plain_broken, policed_broken = [], []
    for _ in range(80):
        inputs = {"tracking": rng.choice(Sampler(tracking.root, rng).draw(tracking.schema, 4))}
        plain_broken += run(plain, TOOLS, SETTLE, inputs, tools, policies=[FREIGHT]).broken
        policed_broken += run(policed, TOOLS, SETTLE, inputs, tools, policies=[FREIGHT]).broken
    assert plain_broken
    assert set(plain_broken) == {"freight approved first: book_freight_return reached violated"}
    assert policed_broken == []


def test_an_enforced_run_never_makes_the_call_a_policy_forbids() -> None:
    plain = plan(TOOLS, SETTLE).program
    assert plain is not None
    rng = random.Random(4)
    made: list[str] = []

    def answer(name: str) -> Any:
        whole = TOOLS[name].result()

        def tool(**_: Any) -> Any:
            made.append(name)
            return rng.choice(Sampler(whole.root, rng).draw(whole.schema, 8))

        return tool

    tools = {name: answer(name) for name in TOOLS if TOOLS[name].returns is not None}
    tracking = SETTLE.held["tracking"][0]
    refused = set()
    for _ in range(80):
        inputs = {"tracking": rng.choice(Sampler(tracking.root, rng).draw(tracking.schema, 4))}
        refused.add(run(plain, TOOLS, SETTLE, inputs, tools, policies=[FREIGHT]).refused)
    assert refused == {None, "freight approved first: book_freight_return reached violated"}
    assert "book_freight_return" not in made


#: Every booking is followed by a notice: a liveness rule, decided where each path ends.
NOTIFIED = read_policy(
    {
        "name": "returns are notified",
        "initial": "clear",
        "bad": [],
        "pending": ["owed"],
        "transitions": [
            {"from": "clear", "tool": "book_return", "to": "owed"},
            {"from": "clear", "tool": "book_freight_return", "to": "owed"},
            {"from": "owed", "tool": "notify", "to": "clear"},
        ],
    }
)
PARCEL = {
    "parcel_id": "pcl_1",
    "state": "delivered",
    "weight_g": 900,
    "country": "IT",
    "contact": "ann@shop.example",
}
TOOLS_ANSWERING = {
    "find_parcel": lambda **_: {"parcel": PARCEL},
    "book_return": lambda **_: {"label_id": "lbl_1"},
    "notify": lambda **_: {"notice_id": "ntc_1"},
}


def test_a_bad_state_is_never_left() -> None:
    left = read_policy(
        {
            "name": "contacts are never verified",
            "initial": "ok",
            "bad": ["verified"],
            "transitions": [
                {"from": "ok", "tool": "verify_contact", "to": "verified"},
                {"from": "verified", "tool": "notify", "to": "ok"},
            ],
        }
    )
    task = next(
        read_task(spec["name"], spec["inputs"], spec["goal"])
        for spec in json.loads((EXAMPLE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
        if spec["name"] == "notify a parcel's contact"
    )
    program = read_program(
        "c1 = find_parcel(tracking=tracking)\n"
        "c2 = verify_contact(email=c1.parcel.contact)\n"
        "c3 = notify(email=c2.email)\n"
        "return c3.notice_id\n"
    )
    checked = verify(program, TOOLS, task, policies=[left])
    assert [link.verdict for link in checked.links if link.claim.startswith("policy")] == [
        "refuted"
    ]
    monitor = Monitor(left)
    assert monitor.observe("verify_contact", {"email": "ann@shop.example"})
    assert not monitor.observe("notify", {"email": "ann@shop.example"})
    assert monitor.state == "verified"
    assert monitor.violations == ["contacts are never verified: verify_contact reached verified"]


def test_a_path_ending_with_an_obligation_open_is_refuted() -> None:
    plain = plan(TOOLS, SETTLE).program
    assert plain is not None
    verdicts = _policy_links(plain, NOTIFIED)
    assert verdicts.pop("then.then") == "refuted"
    assert verdicts.pop("then.else") == "refuted"
    assert set(verdicts.values()) == {"proven"}


#: What is opened is owed a shutting: an obligation a path may not end with open.
SHUT = {
    "name": "what is opened is shut",
    "initial": "closed",
    "bad": ["broken"],
    "pending": ["opened"],
    "transitions": [
        {"from": "closed", "tool": "open_box", "to": "opened"},
        {"from": "opened", "tool": "shut_box", "to": "closed"},
        {"from": "closed", "tool": "break_box", "to": "broken"},
    ],
}
#: A rule owing nothing, which takes no link at an error.
UNBROKEN = {**SHUT, "name": "no box is broken", "pending": []}
COUNT = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
    "additionalProperties": False,
}
BOX = {
    name: read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": COUNT,
            "annotations": {"readOnlyHint": name == "count_box"},
        },
        refuses=name == "count_box",
    )
    for name in ("open_box", "count_box", "shut_box", "break_box")
}
BOXED = read_task("a count", {"k": {"type": "integer"}}, COUNT)


def _ends(source: str, *, errors: bool = False, of: str = "is shut") -> list[tuple[str, str]]:
    """Return where each path ends, as the links of the policy ``of`` names say, and how."""
    policies = [read_policy(UNBROKEN), read_policy(SHUT)]
    checked = verify(read_program(source), BOX, BOXED, errors=errors, policies=policies)
    return [(link.where, link.verdict) for link in checked.links if of in link.claim]


def test_an_error_no_block_handles_ends_a_path_as_a_stop_there_does() -> None:
    # The run ends at the error with what it opened left open: the program is not verified.
    bare = "c1 = open_box()\nc2 = count_box()\nc3 = shut_box()\nreturn c2\n"
    stopped = (
        "c1 = open_box()\ntry:\n    c2 = count_box()\nexcept ToolError:\n    stop(k)\n"
        "c3 = shut_box()\nreturn c2\n"
    )
    assert _ends(bare) == _ends(stopped) == [("error:count_box", "refuted"), ("", "proven")]


@pytest.mark.parametrize(
    ("source", "errors", "ends"),
    [
        ("c1 = open_box()\nc2 = shut_box()\nreturn c1\n", False, [("", "proven")]),
        (
            "c1 = open_box()\nc2 = shut_box()\nreturn c1\n",
            True,
            [("error:open_box", "undecided"), ("error:shut_box", "undecided"), ("", "proven")],
        ),
        (
            "c1 = count_box()\nc2 = open_box()\nc3 = shut_box()\nreturn c1\n",
            False,
            [("", "proven")],
        ),
        ("c1 = break_box()\nc2 = count_box()\nreturn c2\n", True, [("", "refuted")]),
        (
            "c1 = open_box()\nc2 = retry(count_box())\nc3 = shut_box()\nreturn c2\n",
            False,
            [("", "proven")],
        ),
        (
            (
                "c1 = open_box()\nif c1.n in (0,):\n    c2 = count_box()\n    return c1\n"
                "c3 = shut_box()\nreturn c1\n"
            ),
            False,
            [("then.error:count_box", "refuted"), ("then", "refuted"), ("else", "proven")],
        ),
    ],
    ids=["no-error", "may-have-acted", "nothing-open", "bad-alone", "retried", "in-a-branch"],
)
def test_a_policy_is_asked_at_an_error_where_an_obligation_may_be_open(
    source: str, *, errors: bool, ends: list[tuple[str, str]]
) -> None:
    # The tool that answered with an error may have acted, so the states before its call and
    # after it are asked of. A bad state is never left, so the path's own end reports it.
    assert _ends(source, errors=errors) == ends
    unbroken = _ends(source, errors=errors, of="is broken")
    assert [where for where, _ in unbroken] == [where for where, _ in ends if "error" not in where]


def test_an_error_past_a_lapse_into_an_obligation_names_the_timing() -> None:
    # Ten seconds after the opening the box is owed a shutting: the error comes before it only
    # where the run is in time, which the link names as the return's does not need to.
    late = {
        **SHUT,
        "bad": [],
        "pending": ["overdue"],
        "transitions": [
            {"from": "closed", "tool": "open_box", "to": "opened"},
            {"from": "opened", "after_s": 10, "to": "overdue"},
            {"from": "opened", "tool": "shut_box", "to": "closed"},
            {"from": "overdue", "tool": "shut_box", "to": "closed"},
        ],
    }
    source = "c1 = open_box()\nc2 = count_box()\nc3 = shut_box()\nreturn c2\n"
    checked = verify(read_program(source), BOX, BOXED, policies=[read_policy(late)])
    links = {link.where: link for link in checked.links if link.claim.startswith("policy")}
    assert {where: link.verdict for where, link in links.items()} == {
        "error:count_box": "proven",
        "": "proven",
    }
    assert links["error:count_box"].assumed == ("the run ends within 10 s of entering opened",)
    assert links[""].assumed == ()


def _left_open(source: str, failing: tuple[bool, ...]) -> bool:
    """Return whether the run whose calls err as ``failing`` says, in order, may leave it open."""
    monitor = Monitor(read_policy(SHUT))
    made = itertools.count()

    def answer(name: str) -> Any:
        def tool(**_: Any) -> Any:
            monitor.observe(name, {})
            if failing[next(made)]:
                monitor.errored()
                raise ToolError(name)
            return {"n": 1}

        return tool

    run(read_program(source), BOX, BOXED, {"k": 1}, {name: answer(name) for name in BOX})
    return "opened" in monitor.held()


def test_a_policy_is_proven_at_every_end_where_no_run_leaves_an_obligation_open() -> None:
    written = {
        "bare": "c{at} = {tool}()\n",
        "stopped": "try:\n    c{at} = {tool}()\nexcept ToolError:\n    stop(k)\n",
        "passed": "try:\n    c{at} = {tool}()\nexcept ToolError:\n    pass\n",
    }
    steps = list(itertools.product(("open_box", "count_box", "shut_box"), written.values()))
    for drawn in itertools.product(steps, repeat=3):
        calls = "".join(text.format(at=at, tool=tool) for at, (tool, text) in enumerate(drawn))
        source = f"{calls}return k\n"
        runs = itertools.product((False, True), repeat=3)
        left = any(_left_open(source, failing) for failing in runs)
        proven = {verdict for _, verdict in _ends(source, errors=True)} == {"proven"}
        assert proven != left, source


def test_the_planner_settles_every_obligation_and_pads_no_path() -> None:
    found = plan(TOOLS, SETTLE, policies=[NOTIFIED, FREIGHT])
    assert found.strong
    assert found.program is not None
    text = render(found.program)
    assert text.count("notify(") == 2
    assert text.count("approve_freight(") == 1
    checked = verify(found.program, TOOLS, SETTLE, policies=[NOTIFIED, FREIGHT])
    assert checked.count("proven") == len(checked.links)


def test_a_run_ending_with_an_obligation_open_breaks() -> None:
    plain = plan(TOOLS, SETTLE).program
    notified = plan(TOOLS, SETTLE, policies=[NOTIFIED]).program
    assert plain is not None
    assert notified is not None
    inputs = {"tracking": "AB123456789IT"}
    ended = run(plain, TOOLS, SETTLE, inputs, TOOLS_ANSWERING, policies=[NOTIFIED])
    assert ended.refused == "returns are notified: the run ended in owed"
    assert ended.value is None
    assert blame(ended, TOOLS, proven=False) == "a policy no link of the program proves broke"
    settled = run(notified, TOOLS, SETTLE, inputs, TOOLS_ANSWERING, policies=[NOTIFIED])
    assert (settled.value, settled.broken) == ("lbl_1", ())


def test_a_call_that_answered_with_an_error_holds_the_policy_in_either_state() -> None:
    monitor = Monitor(FREIGHT)
    assert not monitor.observe("approve_freight", {"parcel_id": "pcl_1"})
    monitor.errored()
    assert monitor.held() == {"start", "approved"}
    assert monitor.observe("book_freight_return", {"parcel_id": "pcl_1"})
    assert monitor.violations == ["freight approved first: book_freight_return reached violated"]
    again = Monitor(FREIGHT)
    assert not again.observe("approve_freight", {"parcel_id": "pcl_1"})
    again.errored()
    assert not again.observe("approve_freight", {"parcel_id": "pcl_1"})
    assert again.held() == {"approved"}
    assert not again.observe("book_freight_return", {"parcel_id": "pcl_1"})


#: A call stepped when it is made, and two transitions reading its result: one from the state the
#: call leaves, and one, to a bad state, from the state before it.
READ_AFTER = read_policy(
    {
        "name": "a result read after the call",
        "initial": "idle",
        "bad": ["violated"],
        "transitions": [
            {"from": "idle", "tool": "approve_freight", "to": "asked"},
            {"from": "asked", "tool": "approve_freight", "result": True, "to": "granted"},
            {"from": "idle", "tool": "approve_freight", "result": True, "to": "violated"},
        ],
    }
)


def test_a_call_whose_outcome_is_not_read_holds_the_call_s_whole_image() -> None:
    monitor = Monitor(READ_AFTER)
    assert not monitor.observe("approve_freight", {"parcel_id": "pcl_1"})
    assert not monitor.unread("approve_freight", {"parcel_id": "pcl_1"}, frozenset())
    # The states before the call, the state it left, and the state a result reaches from there;
    # no result of the call is read from the state before it.
    assert monitor.held() == {"idle", "asked", "granted"}
    assert monitor.violations == []
    once = Monitor(FREIGHT)
    assert not once.observe("approve_freight", {"parcel_id": "pcl_1"})
    assert not once.unread("approve_freight", {"parcel_id": "pcl_1"}, frozenset())
    assert once.held() == {"start", "approved"}


BOOK = (
    "book_freight_return(parcel_id=c1.parcel.parcel_id, state=c1.parcel.state, "
    "weight_g=c1.parcel.weight_g)"
)
ERRORED_APPROVAL = f"""\
c1 = find_parcel(tracking=tracking)
try:
    c2 = approve_freight(parcel_id=c1.parcel.parcel_id)
except ToolError:
    c3 = {BOOK}
    return c3.label_id
c4 = {BOOK}
return c4.label_id
"""


def test_a_run_refuses_the_call_an_approval_that_answered_with_an_error_would_allow() -> None:
    program = read_program(ERRORED_APPROVAL)
    verdicts = _policy_links(program)
    assert verdicts.pop("error:approve_freight") == "undecided"
    made: list[str] = []

    def unanswered(**_: Any) -> Any:
        made.append("approve_freight")
        raise ToolError

    def book(**_: Any) -> Any:
        made.append("book_freight_return")
        return {"label_id": "lbl_1"}

    tools = {
        "find_parcel": lambda **_: {"parcel": {**PARCEL, "weight_g": 25000}},
        "approve_freight": unanswered,
        "book_freight_return": book,
    }
    ended = run(program, TOOLS, SETTLE, {"tracking": "AB123456789IT"}, tools, policies=[FREIGHT])
    assert ended.refused == "freight approved first: book_freight_return reached violated"
    assert made == ["approve_freight"]


def _transitions(*transitions: dict[str, Any]) -> dict[str, Any]:
    return {"name": "approved", "initial": "start", "bad": ["violated"], "transitions": transitions}


@pytest.mark.parametrize(
    ("spec", "match"),
    [
        (
            _transitions({"from": "start", "tool": "book", "argument": {}, "to": "violated"}),
            "'argument' is no key it reads",
        ),
        ({**_transitions(), "pending_states": ["owed"]}, "'pending_states' is no key it reads"),
        (
            _transitions({"from": "start", "tool": "book", "hint": "destructiveHint", "to": "ok"}),
            "names a tool or a hint, one of the two",
        ),
        (_transitions({"from": "start", "to": "ok"}), "names a tool or a hint, one of the two"),
    ],
    ids=["argument", "pending_states", "tool-and-hint", "neither"],
)
def test_a_policy_means_what_its_keys_say_or_is_refused(spec: dict[str, Any], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        read_policy(spec)


#: Robot skills: a policy names a confirmation and two motions, and the task needs one motion.
OBJECT_ID = {"type": "string", "pattern": "^obj_[0-9]+$"}
DISTANCE = {"unit": {"const": "m"}, "value": {"type": "number", "minimum": 0, "maximum": 20}}
SKILLS = {
    "detect_object": (
        {"name": {"type": "string"}},
        {
            "status": {"enum": ["found", "not_found"]},
            "object_id": OBJECT_ID,
            "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        },
        {"readOnlyHint": True},
    ),
    "estimate_pose": (
        {"object_id": OBJECT_ID},
        {
            "pose_status": {"enum": ["ok", "lost"]},
            "distance": {
                "type": "object",
                "properties": DISTANCE,
                "required": ["unit", "value"],
                "additionalProperties": False,
            },
        },
        {"readOnlyHint": True},
    ),
    "grasp": (
        {
            "object_id": OBJECT_ID,
            "distance": {
                "type": "object",
                "properties": {
                    **DISTANCE,
                    "value": {"type": "number", "minimum": 0.2, "maximum": 0.6},
                },
                "required": ["unit", "value"],
            },
        },
        {"grasp_id": {"type": "string", "pattern": "^grs_[0-9]+$"}},
        {"destructiveHint": True},
    ),
    "confirm_with_user": ({"question": {"type": "string"}}, {"confirmed": {"type": "boolean"}}, {}),
    "walk_to": (
        {"object_id": OBJECT_ID},
        {"arrived": {"type": "boolean"}},
        {"destructiveHint": True},
    ),
}
MOTION_CONFIRMED = read_policy(
    {
        "name": "motion confirmed first",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {"from": "start", "tool": "confirm_with_user", "to": "ok"},
            {"from": "start", "tool": "grasp", "to": "violated"},
            {"from": "start", "tool": "walk_to", "to": "violated"},
        ],
    }
)


def _skills(order: tuple[str, ...]) -> dict[str, Any]:
    def spec(name: str) -> dict[str, Any]:
        inputs, outputs, annotations = SKILLS[name]
        return {
            "name": name,
            "inputSchema": {"type": "object", "properties": inputs, "required": sorted(inputs)},
            # Closed results: an open one is any record, and the whole of it fills an argument.
            "outputSchema": {
                "type": "object",
                "properties": outputs,
                "required": sorted(outputs),
                "additionalProperties": False,
            },
            "annotations": annotations,
        }

    return {name: read_contract(spec(name)) for name in order}


def _most_on_a_path(block: Any, tool: str) -> int:
    here = sum(call.tool == tool for call in block.calls)
    end = block.end
    if hasattr(end, "then"):
        return here + max(_most_on_a_path(end.then, tool), _most_on_a_path(end.otherwise, tool))
    return here


@pytest.mark.parametrize(
    "order",
    [
        ("estimate_pose", "confirm_with_user", "detect_object", "grasp", "walk_to"),
        ("grasp", "walk_to", "confirm_with_user", "detect_object", "estimate_pose"),
    ],
)
def test_a_call_a_policy_names_and_nothing_reads_is_left_out_where_the_program_needs_none(
    order: tuple[str, ...],
) -> None:
    skills = _skills(order)
    task = read_task("pick", {"name": {"type": "string"}}, {"type": "string", "pattern": "^grs_"})
    found = plan(skills, task, depth=7, policies=[MOTION_CONFIRMED])
    assert found.program is not None
    assert _most_on_a_path(found.program, "confirm_with_user") == 1
    assert "walk_to(" not in render(found.program)
    checked = verify(found.program, skills, task, policies=[MOTION_CONFIRMED])
    assert checked.count("proven") == len(checked.links)


#: A motion follows a confirmation that answered yes: a transition reading the result.
ANSWERED_YES = read_policy(
    {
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
            {"from": "start", "tool": "walk_to", "to": "violated"},
            {"from": "start", "tool": "grasp", "to": "violated"},
        ],
    }
)


def test_a_transition_reading_the_result_is_taken_when_the_result_arrives() -> None:
    no = Monitor(ANSWERED_YES)
    assert not no.observe("confirm_with_user", {"question": "may I walk?"})
    assert not no.returned("confirm_with_user", {"question": "may I walk?"}, {"confirmed": False})
    assert no.observe("walk_to", {"object_id": "obj_1"})
    yes = Monitor(ANSWERED_YES)
    assert not yes.observe("confirm_with_user", {"question": "may I walk?"})
    assert not yes.returned("confirm_with_user", {"question": "may I walk?"}, {"confirmed": True})
    assert not yes.observe("walk_to", {"object_id": "obj_1"})
    # A call answering with an error returns nothing for the transition to read.
    errored = Monitor(ANSWERED_YES)
    assert not errored.observe("confirm_with_user", {"question": "may I walk?"})
    errored.errored()
    assert errored.observe("walk_to", {"object_id": "obj_1"})


IGNORED = (
    "c1 = detect_object(name=name)\n"
    "c2 = confirm_with_user(question=name)\n"
    "c3 = walk_to(object_id=c1.object_id)\n"
    "return c3.arrived\n"
)


@pytest.mark.parametrize("answer", [False, True])
def test_a_run_moves_only_after_the_answer_the_policy_reads(*, answer: bool) -> None:
    walked = answer
    skills = _skills(("detect_object", "confirm_with_user", "walk_to"))
    task = read_task("walk", {"name": {"type": "string"}}, {"type": "boolean"})
    made: list[str] = []
    tools = {
        "detect_object": lambda **_: {"status": "found", "object_id": "obj_1", "confidence": 0.9},
        "confirm_with_user": lambda **_: {"confirmed": answer},
        "walk_to": lambda **_: made.append("walk_to") or {"arrived": True},
    }
    ended = run(
        read_program(IGNORED), skills, task, {"name": "cup"}, tools, policies=[ANSWERED_YES]
    )
    assert (made == ["walk_to"]) is walked
    assert ended.ok is walked


def test_a_walk_splits_at_a_call_a_result_guard_reads_and_refutes_the_case_it_breaks() -> None:
    # One case holds the yes and walks under it; the other walks after a no.
    skills = _skills(("detect_object", "confirm_with_user", "walk_to"))
    task = read_task("walk", {"name": {"type": "string"}}, {"type": "boolean"})
    checked = verify(read_program(IGNORED), skills, task, policies=[ANSWERED_YES])
    verdicts = {
        link.where: link.verdict
        for link in checked.links
        if link.claim == "policy motion after a yes holds"
    }
    assert verdicts == {"case:c2:0": "proven", "case:c2:1": "refuted"}


GUARDED = (
    "c1 = detect_object(name=name)\n"
    "c2 = confirm_with_user(question=name)\n"
    "if c2.confirmed == True:\n"
    "    c3 = walk_to(object_id=c1.object_id)\n"
    "    return c3.arrived\n"
    "stop(c2.confirmed)\n"
)


def test_a_program_moving_only_under_the_answer_its_policy_reads_is_proven() -> None:
    skills = _skills(("detect_object", "confirm_with_user", "walk_to"))
    task = read_task("walk", {"name": {"type": "string"}}, {"type": "boolean"})
    checked = verify(read_program(GUARDED), skills, task, policies=[ANSWERED_YES])
    assert checked.verified
    # Each case reaches the one branch its answer meets, so the stop is the no's alone.
    assert [gap.where for gap in checked.gaps] == ["case:c2:1.else"]
    held = sorted(
        link.where for link in checked.links if link.claim == "policy motion after a yes holds"
    )
    assert held == ["case:c2:0.then", "case:c2:1.else"]


def _run_record(name: str, inputs: dict[str, Any], output: dict[str, Any]) -> Any:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
            "outputSchema": output,
            "annotations": {"readOnlyHint": True},
        }
    )


#: An order, which holds its refund where it has one, and the tool that reads a refund's lines.
REFUNDS = {
    "get_order": _run_record(
        "get_order",
        {"order_id": {"type": "string"}},
        {"type": "object", "properties": {"refund": {"type": "object"}}},
    ),
    "get_refund": _run_record(
        "get_refund",
        {"order_id": {"type": "string"}},
        {"type": "object", "properties": {"lines": {"type": "array"}}, "required": ["lines"]},
    ),
}
A_REFUND_FIRST = read_policy(
    {
        "name": "a refund's lines only of an order refunded",
        "initial": "unknown",
        "bad": ["violated"],
        "transitions": [
            {
                "from": "unknown",
                "tool": "get_order",
                "result": {"required": ["refund"]},
                "to": "refunded",
            },
            {"from": "unknown", "tool": "get_refund", "to": "violated"},
        ],
    }
)
KEY_TESTED = (
    "r = get_order(order_id=order_id)\n"
    'if "refund" in r:\n'
    "    t = get_refund(order_id=order_id)\n"
    "    return t.lines\n"
    "stop(r)\n"
)


#: A grasp needs a yes for its object, a walk is refused while an object is held, and a release
#: lets go: one instance for each object.
HELD_APART = read_policy(
    {
        "name": "a grasp needs a yes",
        "initial": "unasked",
        "bad": ["refused"],
        "per": "object_id",
        "transitions": [
            {
                "from": "unasked",
                "tool": "confirm",
                "result": {"properties": {"status": {"const": "yes"}}},
                "to": "asked",
            },
            {"from": "asked", "tool": "grasp", "to": "held"},
            {"from": "unasked", "tool": "grasp", "to": "refused"},
            {"from": "held", "tool": "walk", "to": "refused"},
            {"from": "held", "tool": "release", "to": "unasked"},
        ],
    }
)


def test_a_refusal_under_per_names_the_ways_out_of_its_own_instance() -> None:
    # A call carrying the per argument is an event of its value's instance alone, so the ways out
    # read are that instance's: the held mug is let go, and no yes asked helps it.
    monitor = Monitor(HELD_APART)
    mug = {"object_id": "mug"}
    monitor.observe("confirm", mug)
    monitor.returned("confirm", mug, {"status": "yes"})
    monitor.observe("grasp", mug)
    assert monitor.ways_out("walk", arguments=mug) == ["from held, release leads to unasked"]
    # A call carrying no object is an event of every instance, the root's own state among them.
    assert monitor.ways_out("walk") == [
        "from unasked, confirm with status 'yes' leads to asked",
        "from held, release leads to unasked",
    ]
    # An object no call has carried starts where the calls carrying none left the policy, and
    # naming its ways out makes no instance.
    cup = {"object_id": "cup"}
    assert monitor.ways_out("grasp", arguments=cup) == [
        "from unasked, confirm with status 'yes' leads to asked"
    ]
    assert list(monitor.instances) == [json_key("mug")]


def _object_tool(name: str, output: dict[str, Any]) -> Any:
    return read_contract(
        {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": {"object_id": {"type": "string"}},
                "required": ["object_id"],
            },
            "outputSchema": {"type": "object", "properties": output, "required": [*output]},
        }
    )


def test_a_gate_names_the_ways_out_of_the_refused_call_s_instance() -> None:
    contracts = {
        name: _object_tool(name, output)
        for name, output in (
            ("confirm", {"status": {"enum": ["yes", "no"]}}),
            ("grasp", {"held": {"type": "boolean"}}),
            ("walk", {"arrived": {"type": "boolean"}}),
            ("release", {"released": {"type": "boolean"}}),
        )
    }
    gate = Gate(contracts, [Monitor(HELD_APART)], [])
    mug = {"object_id": "mug"}
    assert gate.before("confirm", mug) is None
    assert gate.after("confirm", {"status": "yes"}, mug) is None
    assert gate.before("grasp", mug) is None
    assert gate.after("grasp", {"held": True}, mug) is None
    assert gate.before("walk", mug) == (
        'a grasp needs a yes for object_id "mug": walk reached refused; '
        "from held, release leads to unasked"
    )


def test_a_key_test_narrows_the_case_of_the_result_it_reads() -> None:
    # The split holds the result with the key in one case and without it in the other, and the
    # test on the key reaches its then side in the first case alone.
    task = read_task("lines", {"order_id": {"type": "string"}}, {"type": "array"})
    checked = verify(read_program(KEY_TESTED), REFUNDS, task, policies=[A_REFUND_FIRST])
    assert checked.verified
    held = sorted(
        link.where for link in checked.links if link.claim.startswith("policy a refund's")
    )
    assert held == ["case:r:0.then", "case:r:1.else"]
    assert [gap.where for gap in checked.gaps] == ["case:r:1.else"]


EACH_CONFIRMED = read_policy(
    {
        "name": "each object is confirmed before it is grasped",
        "initial": "start",
        "bad": ["violated"],
        "per": "object_id",
        "transitions": [
            {
                "from": "start",
                "tool": "confirm_with_user",
                "result": {"properties": {"confirmed": {"const": True}}},
                "to": "ok",
            },
            {"from": "start", "tool": "grasp", "to": "violated"},
            {"from": "ok", "tool": "reset", "to": "start"},
        ],
    }
)
YES = {"confirmed": True}


def test_a_policy_per_value_holds_an_instance_for_each_value_its_argument_takes() -> None:
    monitor = Monitor(EACH_CONFIRMED)
    asked = {"question": "may I grasp it?", "object_id": "obj_1"}
    assert not monitor.observe("confirm_with_user", asked)
    assert not monitor.returned("confirm_with_user", asked, YES)
    assert not monitor.observe("grasp", {"object_id": "obj_1"})
    assert monitor.observe("grasp", {"object_id": "obj_2"})
    assert monitor.violations == [
        f'{EACH_CONFIRMED.name} for object_id "obj_2": grasp reached violated'
    ]
    assert monitor.state == "start"


def test_a_call_carrying_no_value_steps_every_instance_and_the_ones_to_come() -> None:
    monitor = Monitor(EACH_CONFIRMED)
    asked = {"question": "may I grasp it?", "object_id": "obj_1"}
    monitor.observe("confirm_with_user", asked)
    monitor.returned("confirm_with_user", asked, YES)
    assert not monitor.observe("reset", {})
    assert monitor.observe("grasp", {"object_id": "obj_1"})


def test_a_refused_call_restores_every_instance() -> None:
    monitor = Monitor(EACH_CONFIRMED)
    asked = {"question": "may I grasp it?", "object_id": "obj_1"}
    monitor.observe("confirm_with_user", asked)
    monitor.returned("confirm_with_user", asked, YES)
    kept = monitor.snapshot()
    monitor.observe("grasp", {"object_id": "obj_2"})
    monitor.restore(kept)
    assert monitor.held() == frozenset({"start", "ok"})
    assert not monitor.observe("grasp", {"object_id": "obj_1"})


PERSONAL = {
    "confirm_with_user": read_contract(
        {
            "name": "confirm_with_user",
            "inputSchema": {
                "type": "object",
                "properties": {"question": {"type": "string"}, "object_id": OBJECT_ID},
                "required": ["question", "object_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"confirmed": {"type": "boolean"}},
                "required": ["confirmed"],
                "additionalProperties": False,
            },
        }
    ),
    "grasp": read_contract(
        {
            "name": "grasp",
            "inputSchema": {
                "type": "object",
                "properties": {"object_id": OBJECT_ID},
                "required": ["object_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"grasp_id": {"type": "string"}},
                "required": ["grasp_id"],
            },
        }
    ),
}
SWAPPED = (
    "c1 = confirm_with_user(question=question, object_id=first)\n"
    "c2 = grasp(object_id=second)\n"
    "return c2.grasp_id\n"
)


@pytest.mark.parametrize(("second", "refused"), [("obj_1", False), ("obj_2", True)])
def test_a_run_refuses_a_grasp_of_an_object_no_confirmation_was_for(
    second: str, *, refused: bool
) -> None:
    task = read_task(
        "grasp",
        {"question": {"type": "string"}, "first": OBJECT_ID, "second": OBJECT_ID},
        {"type": "string"},
    )
    made: list[str] = []
    tools = {
        "confirm_with_user": lambda **_: {"confirmed": True},
        "grasp": lambda object_id: made.append(object_id) or {"grasp_id": "grs_1"},
    }
    inputs = {"question": "may I?", "first": "obj_1", "second": second}
    ended = run(read_program(SWAPPED), PERSONAL, task, inputs, tools, policies=[EACH_CONFIRMED])
    assert (ended.outcome == "refused") is refused
    assert made == ([] if refused else ["obj_1"])
    # The walk tells the yes's object from the grasp's: where the answer is no, the grasp's
    # object surely had none; where it is yes, the second object may be the first, or not.
    checked = verify(read_program(SWAPPED), PERSONAL, task, policies=[EACH_CONFIRMED])
    verdicts = {
        link.where: link.verdict for link in checked.links if link.claim.startswith("policy")
    }
    assert verdicts == {"case:c1:0": "undecided", "case:c1:1": "refuted"}


#: The personal tools with a grasp whose id no input can be: a planned program must grasp.
GRASPING = {
    **PERSONAL,
    "grasp": read_contract(
        {
            "name": "grasp",
            "inputSchema": {
                "type": "object",
                "properties": {"object_id": OBJECT_ID},
                "required": ["object_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"grasp_id": {"type": "string", "pattern": "^grs_[0-9]+$"}},
                "required": ["grasp_id"],
            },
        }
    ),
}


def test_the_walk_and_the_planner_hold_a_per_policy_s_instances() -> None:
    # A grasp no yes came before is refuted, as every run refuses it, and the planner writes the
    # grasp of the object the yes was for, which the walk proves.
    inputs = {"question": {"type": "string"}, "first": OBJECT_ID}
    asks = read_task("ask", inputs, {"type": "boolean"})
    confirms = "c1 = confirm_with_user(question=question, object_id=first)\nreturn c1.confirmed\n"
    checked = verify(read_program(confirms), GRASPING, asks, policies=[EACH_CONFIRMED])
    assert {link.verdict for link in checked.links if link.claim.startswith("policy")} == {"proven"}
    grasps = read_task("grasp", inputs, {"type": "string", "pattern": "^grs_[0-9]+$"})
    unconfirmed = "c2 = grasp(object_id=first)\nreturn c2.grasp_id\n"
    checked = verify(read_program(unconfirmed), GRASPING, grasps, policies=[EACH_CONFIRMED])
    assert {link.verdict for link in checked.links if link.claim.startswith("policy")} == {
        "refuted"
    }
    for policy in (EACH_CONFIRMED, replace(EACH_CONFIRMED, per="")):
        found = plan(GRASPING, grasps, policies=[policy])
        assert found.program is not None
        written = render(found.program)
        assert written.index("confirm_with_user(") < written.index("grasp(")
        checked = verify(found.program, GRASPING, grasps, policies=[policy])
        assert "refuted" not in {link.verdict for link in checked.links}


@pytest.mark.parametrize(
    ("calls", "each", "one"),
    [
        (("grasp 1", "grasp 2", "release 1", "release 2"), None, "release 2"),
        (("grasp 1", "release 1", "release 1"), "release 1", "release 1"),
        (("release 1",), "release 1", "release 1"),
        # The grasp of the second is a call on every value, the first and one never held among them.
        (("grasp 1", "release 1", "grasp 2", "release 1"), None, None),
        (("grasp 1", "release 9"), None, None),
    ],
    ids=["two-held", "released-twice", "none-held", "released-before", "never-returned"],
)
def test_a_policy_per_a_value_a_call_returns_reads_the_call_returning_it_as_one_on_every_value(
    calls: tuple[str, ...], each: str | None, one: str | None
) -> None:
    spec: dict[str, Any] = {
        "name": "nothing is released that was not grasped",
        "initial": "empty",
        "bad": ["refused"],
        "transitions": [
            {"from": "empty", "tool": "release", "to": "refused"},
            {"from": "empty", "tool": "grasp", "result": {"required": ["grasp_id"]}, "to": "held"},
            {"from": "held", "tool": "release", "to": "empty"},
        ],
    }
    for per, refused in (("grasp_id", each), (None, one)):
        monitor = Monitor(read_policy({**spec, "per": per}))
        found = None
        for call in calls:
            tool, which = call.split()
            named = {"grasp_id": f"grs_{which}"}
            given = named if tool == "release" else {"object_id": f"obj_{which}"}
            if monitor.observe(tool, given):
                found = call
                break
            monitor.returned(tool, given, {} if tool == "release" else named)
        assert found == refused


def test_a_policy_whose_per_is_null_is_one_instance_as_one_naming_none() -> None:
    # A property of no parameter reads the whole trace: a yes on one object admits any grasp.
    stated = read_policy({**_LETTING_GO_SPEC, "per": None})
    silent = read_policy({key: v for key, v in _LETTING_GO_SPEC.items() if key != "per"})
    assert (stated.per, silent.per) == (None, "")
    assert replace(stated, per="") == silent
    calls = [("confirm", "mug", "yes"), ("grasp", "cup", None), ("walk", "cup", None)]
    said = []
    for policy in (stated, silent):
        monitor = Monitor(policy)
        for tool, name, status in calls:
            said.append(monitor.observe(tool, {"object_id": name}))
            if status is not None:
                said.append(monitor.returned(tool, {"object_id": name}, {"status": status}))
        assert not monitor.instances
    assert said[:4] == said[4:]
    assert [bool(one) for one in said[:4]] == [False, False, False, True]


def test_a_policy_names_its_per_argument_by_name() -> None:
    with pytest.raises(TypeError, match="'per' is an argument's name"):
        read_policy({"name": "p", "initial": "a", "bad": [], "transitions": [], "per": 1})


def _interval(low: int, width: int) -> dict[str, Any]:
    """Return the records whose ``d`` lies in ``[low, low + width]``."""
    return {
        "type": "object",
        "properties": {"d": {"type": "number", "minimum": low, "maximum": low + width}},
        "required": ["d"],
        "additionalProperties": False,
    }


INTERVALS = st.builds(_interval, st.integers(0, 5), st.integers(1, 3))
#: A transition from `s0` on `f`, reading the call's record, its result, or both.
TRANSITIONS = st.builds(
    lambda target, arguments, result: {
        "from": "s0",
        "tool": "f",
        "to": target,
        **({"arguments": arguments} if arguments else {}),
        **({"result": result} if result else {}),
    },
    st.sampled_from(["a", "b", "c"]),
    st.one_of(st.none(), INTERVALS),
    st.one_of(st.none(), INTERVALS),
)
POLICIES = st.lists(TRANSITIONS, min_size=2, max_size=4).map(
    lambda transitions: read_policy(
        reached_part({"name": "p", "initial": "s0", "bad": ["c"], "transitions": transitions})
    )
)
GRID = [0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 7, 8]


def _first_match(policy: Any, value: float, outcome: float) -> str:
    """Return the state the monitor takes ``s0`` to on ``f(d=value)`` returning ``outcome``."""
    monitor = Monitor(policy)
    made = monitor.stepped("s0", "f", {"d": value}, frozenset())
    return monitor.stepped(made, "f", {"d": value}, frozenset(), {"d": outcome})


@settings(max_examples=100, deadline=None)
@given(POLICIES, st.sampled_from(GRID), st.sampled_from(GRID))
def test_the_walk_on_one_value_holds_the_monitor_s_first_match_alone(
    policy: Any, value: float, outcome: float
) -> None:
    record = compile_schema({"const": {"d": value}})
    result = compile_schema({"const": {"d": outcome}})
    walked = policy.step(frozenset({"s0"}), "f", record, result=result)
    assert walked == {_first_match(policy, value, outcome)}


@settings(max_examples=100, deadline=None)
@given(POLICIES, INTERVALS, INTERVALS)
def test_the_walk_on_a_set_holds_every_state_the_monitor_takes_a_value_of_it_to(
    policy: Any, records: dict[str, Any], results: dict[str, Any]
) -> None:
    walked = policy.step(
        frozenset({"s0"}), "f", compile_schema(records), result=compile_schema(results)
    )
    bounds = [
        (schema["properties"]["d"]["minimum"], schema["properties"]["d"]["maximum"])
        for schema in (records, results)
    ]
    for value in [v for v in GRID if bounds[0][0] <= v <= bounds[0][1]]:
        for outcome in [w for w in GRID if bounds[1][0] <= w <= bounds[1][1]]:
            assert _first_match(policy, value, outcome) in walked


def _one_of(key: str, *members: Any) -> dict[str, Any]:
    """Return the records of ``key`` alone, holding one of ``members``."""
    return {
        "type": "object",
        "properties": {key: {"enum": list(members)}},
        "required": [key],
        "additionalProperties": False,
    }


_asked = functools.partial(_one_of, "mode")
_answered = functools.partial(_one_of, "ok")


def _asking(*moves: tuple[str, str, tuple[bool, ...]]) -> Policy:
    """Return a policy whose ``ask`` leads from `s` by the modes, a letter each, and the answers.

    `act` is refused in `s` and in `x`.
    """
    blocked = ["s", *({"x"} & {to for to, _, _ in moves})]
    return read_policy(
        {
            "name": "act past an answer",
            "initial": "s",
            "bad": ["refused"],
            "transitions": [
                *(
                    {"from": "s", "tool": "ask", "to": to}
                    | {"arguments": _asked(*modes), "result": _answered(*answers)}
                    for to, modes, answers in moves
                ),
                *({"from": at, "tool": "act", "to": "refused"} for at in blocked),
            ],
        }
    )


def test_a_call_the_earlier_guards_take_between_them_leads_nowhere_later() -> None:
    """An `a` and a `b` answered yes lead to `x`, so no yes is left to a call that is one of them.

    No earlier guard holds every such call, and each leaves some answer to some call: the pairs
    of a call and its answer are what they leave none of. A `c` is left, and is named.
    """
    yes, any_answer = (True,), (True, False)
    covered = _asking(("x", "a", yes), ("x", "b", yes), ("done", "ab", yes))
    assert Monitor(covered).ways_out("act") == []
    left = _asking(("x", "a", yes), ("x", "b", yes), ("done", "abc", yes))
    assert Monitor(left).ways_out("act") == [
        "from s, ask, by its arguments and result, leads to done"
    ]
    # A `d` no guard names stays, its answer known or not, and an `a` of no answer known may lead to
    # `x`, whose guard takes each yes of one.
    other, one = compile_schema(_asked("d")), compile_schema(_asked("a"))
    assert left.step(frozenset({"s"}), "ask", other) == {"s"}
    assert left.step(frozenset({"s"}), "ask", other, result=compile_schema(_answered(True))) == {
        "s"
    }
    assert left.step(frozenset({"s"}), "ask", one) == {"s", "x"}
    # A no is left where the earlier guards take the yes of both.
    no = _asking(("x", "a", yes), ("x", "b", yes), ("done", "ab", any_answer))
    walked = functools.partial(no.step, frozenset({"s"}), "ask", compile_schema(_asked("a", "b")))
    assert "done" not in walked(result=compile_schema(_answered(True)))
    assert walked(result=compile_schema(_answered(False))) == {"done"}
    assert "done" in walked(result=compile_schema(_answered(True, False)))


def test_a_guard_every_pair_left_meets_takes_the_call_out_of_its_state() -> None:
    """The last guard holds every call and answer, and the two before it took each of them.

    So the call leaves `s` for theirs alone. Under ``per`` it may be another value's event, and
    `s` is held beside them.
    """
    any_answer = (True, False)
    policy = _asking(("x", "a", any_answer), ("y", "b", any_answer), ("done", "abc", any_answer))
    event = (frozenset({"s"}), "ask", compile_schema(_asked("a", "b")))
    result = compile_schema(_answered(True))
    assert policy.step(*event, result=result) == {"x", "y"}
    slices = replace(policy, per="mode")
    assert slices.step(*event, result=result) == {"s", "x", "y"}
    assert slices.step(*event, result=result, instance=True) == {"x", "y"}


MODES = st.sets(st.sampled_from("abc"), min_size=1).map(sorted)
ANSWERS = st.sets(st.booleans(), min_size=1).map(sorted)


@settings(max_examples=200, deadline=None)
@given(st.lists(st.tuples(MODES, ANSWERS), min_size=1, max_size=4), MODES, ANSWERS)
def test_the_walk_on_a_call_and_its_answer_holds_the_states_the_monitor_takes_a_pair_of_them_to(
    guards: list[tuple[list[str], list[bool]]], modes: list[str], answers: list[bool]
) -> None:
    policy = _asking(*((f"t{at}", "".join(on), tuple(met)) for at, (on, met) in enumerate(guards)))
    taken = {
        next((f"t{at}" for at, (on, met) in enumerate(guards) if mode in on and answer in met), "s")
        for mode, answer in itertools.product(modes, answers)
    }
    call, result = compile_schema(_asked(*modes)), compile_schema(_answered(*answers))
    assert policy.step(frozenset({"s"}), "ask", call, result=result, instance=True) == taken


def test_a_result_of_null_takes_the_transition_whose_guard_holds_it() -> None:
    # A result may be any JSON value (MCP 2026-07-28), `null` among them: a set holding it alone
    # is no empty one, and it lies inside the guard, so the walk takes the transition surely,
    # as the monitor does on the value.
    settles = read_policy(
        {
            "name": "an empty answer settles",
            "initial": "s0",
            "bad": [],
            "transitions": [
                {"from": "s0", "tool": "f", "result": {"type": "null"}, "to": "settled"}
            ],
        }
    )
    record = compile_schema({"const": {"d": 1}})
    walked = settles.step(frozenset({"s0"}), "f", record, result=compile_schema({"const": None}))
    assert walked == {"settled"}
    assert Monitor(settles).stepped("s0", "f", {"d": 1}, frozenset(), None) == "settled"


#: A walk is allowed near the object alone, the rule written first-match: a pose within a
#: meter to `near`, any pose to `far`, and a walk from `far` a violation.
NEAR_FIRST = read_policy(
    {
        "name": "walk only when near",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {
                "from": "start",
                "tool": "estimate_pose",
                "result": {"properties": {"distance_m": {"maximum": 1}}},
                "to": "near",
            },
            {"from": "start", "tool": "estimate_pose", "result": True, "to": "far"},
            {"from": "far", "tool": "walk_to", "to": "violated"},
        ],
    }
)


def _robot_tool(name: str, inputs: dict[str, Any], outputs: dict[str, Any]) -> Any:
    return read_contract(
        {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": inputs,
                "required": sorted(inputs),
                "additionalProperties": False,
            },
            "outputSchema": {
                "type": "object",
                "properties": outputs,
                "required": sorted(outputs),
                "additionalProperties": False,
            },
        }
    )


def test_a_rule_written_first_match_is_proven_as_the_monitor_reads_it() -> None:
    object_id = {"type": "string", "pattern": "^obj_[0-9]+$"}
    reach = {"type": "number", "minimum": 0.2, "maximum": 0.6}
    tools = {
        "estimate_pose": _robot_tool(
            "estimate_pose",
            {"object_id": object_id},
            {"distance_m": {"type": "number", "minimum": 0, "maximum": 10}},
        ),
        "grasp": _robot_tool("grasp", {"object_id": object_id, "distance_m": reach}, {}),
        "walk_to": _robot_tool(
            "walk_to", {"object_id": object_id}, {"arrived": {"type": "boolean"}}
        ),
    }
    task = read_task(
        "walk near", {"o": object_id}, {"type": "boolean"}, stops={"estimate_pose": True}
    )
    source = (
        "c1 = estimate_pose(object_id=o)\n"
        "if c1.distance_m in grasp.distance_m:\n"
        "    c2 = walk_to(object_id=o)\n"
        "    return c2.arrived\n"
        "stop(c1.distance_m)\n"
    )
    checked = verify(read_program(source), tools, task, policies=[NEAR_FIRST])
    assert all(link.verdict == "proven" for link in checked.links), checked.links


def test_a_refusal_names_the_calls_that_move_the_policy_on() -> None:
    monitor = Monitor(FREIGHT)
    assert monitor.ways_out("book_freight_return") == [
        "from start, approve_freight leads to approved"
    ]
    # The refused call is no way out of the state it was refused in.
    assert monitor.ways_out("approve_freight") == []
    consent = read_policy(
        {
            "name": "a motion follows a yes",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "confirm", "result": {"const": True}, "to": "ok"},
                {"from": "start", "hint": "destructiveHint", "to": "violated"},
                {"from": "ok", "hint": "destructiveHint", "to": "start"},
            ],
        }
    )
    assert Monitor(consent).ways_out("walk_to", frozenset({"destructiveHint"})) == [
        "from start, confirm, by its result, leads to ok"
    ]


def test_a_policy_names_its_scope_shared_or_principal() -> None:
    spec = {"name": "p", "initial": "a", "bad": [], "transitions": []}
    assert read_policy(spec).scope == "shared"
    assert read_policy(spec | {"scope": "principal"}).scope == "principal"
    with pytest.raises(ValueError, match="'scope' is 'shared' or 'principal', not 'everyone'"):
        read_policy(spec | {"scope": "everyone"})


def test_a_way_out_names_its_result_as_a_test_and_leads_out() -> None:
    """A refused walk names the call that admits it, by the answer it needs.

    The confirmation's yes leads out and is named as the test a program writes; its no leads
    back to where the walk is refused, and is left out.
    """
    consent = read_policy(
        {
            "name": "a walk needs a yes",
            "initial": "unasked",
            "bad": ["refused"],
            "transitions": [
                {"from": "unasked", "tool": "walk", "to": "refused"},
                {
                    "from": "unasked",
                    "tool": "confirm",
                    "result": {"properties": {"status": {"const": "yes"}}},
                    "to": "yes",
                },
                {
                    "from": "unasked",
                    "tool": "confirm",
                    "result": {"properties": {"status": {"const": "no"}}},
                    "to": "unasked",
                },
            ],
        }
    )
    assert Monitor(consent).ways_out("walk") == [
        "from unasked, confirm with status 'yes' leads to yes"
    ]
    # Where no call leads out at once, each call that moves the policy on is named.
    twice = read_policy(
        {
            "name": "a walk needs two checks",
            "initial": "unchecked",
            "bad": ["refused"],
            "transitions": [
                {"from": "unchecked", "tool": "walk", "to": "refused"},
                {"from": "once", "tool": "walk", "to": "refused"},
                {"from": "unchecked", "tool": "check", "to": "once"},
                {"from": "once", "tool": "check", "to": "twice"},
            ],
        }
    )
    assert Monitor(twice).ways_out("walk") == ["from unchecked, check leads to once"]


def test_a_way_out_read_by_a_hint_and_an_answer_is_named_by_both() -> None:
    """Any call that only reads leads out once its answer says yes, whatever its tool."""
    looked = read_policy(
        {
            "name": "a walk needs a look that says yes",
            "initial": "blind",
            "bad": ["refused"],
            "transitions": [
                {"from": "blind", "tool": "walk", "to": "refused"},
                {
                    "from": "blind",
                    "hint": "readOnlyHint",
                    "result": {"properties": {"status": {"const": "yes"}}},
                    "to": "seen",
                },
            ],
        }
    )
    assert Monitor(looked).ways_out("walk") == [
        "from blind, a call setting readOnlyHint with status 'yes' leads to seen"
    ]


def test_a_result_no_value_is_in_leaves_no_execution_past_its_call() -> None:
    # The set is empty, so it splits into no case on the guard that reads it, and no execution
    # goes on past the call: it is refuted, and no policy link is read past it.
    specs: list[dict[str, Any]] = [
        {
            "name": "look",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": {"v": False}, "required": ["v"]},
        },
        {"name": "act", "inputSchema": {"type": "object"}, "outputSchema": {"type": "object"}},
    ]
    tools = {contract.name: contract for contract in map(read_contract, specs)}
    policy = read_policy(
        {
            "name": "looked",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "start",
                    "tool": "look",
                    "result": {"properties": {"v": {"const": 1}}},
                    "to": "seen",
                },
                {"from": "start", "tool": "act", "to": "violated"},
            ],
        }
    )
    for text in ("c0 = look()\nreturn c0\n", "c0 = look()\nc1 = act()\nreturn c1\n"):
        checked = verify(read_program(text), tools, read_task("t", {}, True), policies=[policy])
        assert [(link.claim, link.verdict) for link in checked.links] == [
            ("look returns a value", "refuted")
        ]
        assert [left.tool for left in checked.unreached] == ["look"]


class _Clock:
    """A clock a test sets."""

    def __init__(self, now: float = 0.0) -> None:
        self.now, self.read = now, 0

    def __call__(self) -> float:
        self.read += 1
        return self.now


def _lapsing(*transitions: dict[str, Any], **keys: Any) -> dict[str, Any]:
    """Return a policy's document: a yes is asked, lapses, and a walk without one is refused."""
    asked = {"from": "unasked", "tool": "confirm", "result": {"const": "yes"}, "to": "yes"}
    again = {"from": "yes", "tool": "confirm", "result": {"const": "yes"}, "to": "yes"}
    walk = {"from": "unasked", "tool": "walk", "to": "violated"}
    return {
        "name": "consent",
        "initial": "unasked",
        "bad": ["violated"],
        "transitions": [asked, again, walk, *transitions],
        **keys,
    }


#: A yes held for 120 seconds.
CONSENT = _lapsing({"from": "yes", "after_s": 120, "to": "unasked"})


def _consented(clock: _Clock, spec: dict[str, Any] = CONSENT, **arguments: Any) -> Monitor:
    """Return a monitor that read a yes at the clock's time."""
    monitor = Monitor(read_policy(spec), clock=clock)
    assert not monitor.observe("confirm", arguments)
    assert not monitor.returned("confirm", arguments, "yes")
    return monitor


@pytest.mark.parametrize(
    ("spec", "says"),
    [
        (_lapsing({"from": "yes", "after_s": 0, "to": "unasked"}), "positive number of seconds"),
        (_lapsing({"from": "yes", "after_s": -1, "to": "unasked"}), "positive number of seconds"),
        (_lapsing({"from": "yes", "after_s": True, "to": "unasked"}), "positive number of seconds"),
        (_lapsing({"from": "yes", "after_s": "120", "to": "no"}), "positive number of seconds"),
        (_lapsing({"from": "yes", "after_s": math.inf, "to": "no"}), "positive number of seconds"),
        (_lapsing({"from": "yes", "after_s": math.nan, "to": "no"}), "positive number of seconds"),
        (_lapsing({"from": "yes", "after_s": 1, "to": "no", "tool": "walk"}), "'tool' is no key"),
        (_lapsing({"from": "violated", "after_s": 1, "to": "no"}), "a bad state is never left"),
        (
            _lapsing({"from": "yse", "after_s": 1, "to": "unasked"}),
            "no path of its transitions from 'unasked' reaches 'yse' ('yes'?)",
        ),
        (_lapsing({"from": "yes", "after_s": 1, "to": "yes"}), "lead back, yes to yes"),
        (
            _lapsing(
                {"from": "yes", "after_s": 1, "to": "no"},
                {"from": "yes", "after_s": 2, "to": "old"},
            ),
            "a state lapses once, and it lapses to 'no'",
        ),
        (
            _lapsing(
                {"from": "yes", "after_s": 1, "to": "no"}, {"from": "no", "after_s": 2, "to": "yes"}
            ),
            "lead back, yes to no to yes",
        ),
    ],
)
def test_a_lapse_no_monitor_could_hold_is_refused(spec: dict[str, Any], says: str) -> None:
    with pytest.raises(ValueError, match="consent") as refused:
        read_policy(spec)
    assert says in str(refused.value)


@pytest.mark.parametrize(
    ("seconds", "held"), [(0, "yes"), (119, "yes"), (120, "violated"), (121, "violated")]
)
def test_a_yes_lapses_once_it_was_held_its_seconds(seconds: float, held: str) -> None:
    clock = _Clock(1000.0)
    monitor = _consented(clock)
    clock.now += seconds
    assert monitor.observe("walk", {}) == (held == "violated")
    assert monitor.held() == {held}


def _asked_each(*steps: tuple[str, str, str]) -> Policy:
    """Return a policy per value of `k` whose yes, asked for anywhere, is gone in ten seconds."""
    asks = [(one, "ask", "yes") for one in ("start", "yes", "gone")]
    return read_policy(
        {
            "name": "each asked",
            "initial": "start",
            "bad": ["bad"],
            "per": "k",
            "transitions": [
                *({"from": one, "tool": tool, "to": to} for one, tool, to in (*asks, *steps)),
                {"from": "yes", "after_s": 10, "to": "gone"},
            ],
        }
    )


def test_an_instance_lapses_from_its_first_entry_however_many_calls_were_of_others() -> None:
    """Asked at 0 s and at 5 s, the second ask answered with an error, `a` holds a yes of either
    time. The calls for `b` leave it unread, and at 12 s the first yes is gone."""
    clock = _Clock()
    monitor = Monitor(_asked_each(("gone", "walk", "bad")), clock=clock)
    for now, value in ((0, "a"), (5, "a"), (6, "b")):
        clock.now = now
        assert not monitor.observe("ask", {"k": value})
        if now == 5:
            monitor.errored()
    clock.now = 12
    assert monitor.observe("walk", {"k": "a"})


@pytest.mark.parametrize("listed", [("yes", "seen"), ("seen", "yes")])
def test_of_two_states_held_the_first_to_lapse_is_read_as_it_does(listed: tuple[str, str]) -> None:
    """A yes lasts 10 seconds and a view 50, and an ask no answer came for leaves both held."""
    lasts = {"yes": 10, "seen": 50}
    lapses = [{"from": one, "after_s": lasts[one], "to": "unasked"} for one in listed]
    look = {"from": "unasked", "tool": "look", "to": "seen"}
    clock = _Clock(1)
    monitor = Monitor(read_policy(_lapsing(look, *lapses)), clock=clock)
    monitor.hold("seen", {"seen": {(1, 1)}, "yes": {(1, 1)}})
    for now, held in ((10, {"yes", "seen"}), (11, {"unasked", "seen"}), (51, {"unasked"})):
        clock.now = now
        assert monitor.held() == held
    assert monitor.wakes == 11


def test_a_yes_lapses_from_its_first_entry_in_any_order_the_calls_out_acted_in() -> None:
    """The yes of 0 s is asked for again by two calls sent at 5 s. At 11 s it is gone where neither
    has acted, and held where one has."""
    clock = _Clock()
    monitor = Monitor(_asked_each(("gone", "walk", "bad")), clock=clock)
    for now in (0, 5, 5):
        clock.now = now
        call = _orders.Sent("ask", {}, frozenset(), monitors=(monitor,))
        assert _orders.sent(monitor, call, ordered=False)[0] is False
    for now, gone in ((9, False), (11, True)):
        clock.now = now
        assert ("gone" in monitor.held()) is gone


def test_a_refused_call_taken_back_leaves_a_yes_to_lapse_again() -> None:
    """The yes every value holds is gone at 12 s, where a walk for `a` is refused and taken back. A
    walk for `b` is refused too."""
    clock = _Clock()
    monitor = Monitor(_asked_each(("gone", "walk", "bad")), clock=clock)
    assert not monitor.observe("ask", {})
    clock.now = 12
    for value in ("a", "b"):
        before = monitor.snapshot({"k": value})
        assert monitor.observe("walk", {"k": value})
        monitor.undo({"k": value}, before)


def test_a_yes_given_again_is_held_from_the_last_one() -> None:
    clock = _Clock()
    monitor = _consented(clock)
    clock.now = 100
    monitor.observe("confirm", {})
    monitor.returned("confirm", {}, "yes")
    clock.now = 219
    assert monitor.held() == {"yes"}
    clock.now = 220
    assert monitor.held() == {"unasked"}


def test_a_chain_of_lapses_is_read_in_the_order_it_came_due() -> None:
    chain = _lapsing(
        {"from": "yes", "after_s": 10, "to": "stale"},
        {"from": "stale", "after_s": 5, "to": "unasked"},
    )
    for now, state in ((9, "yes"), (10, "stale"), (14, "stale"), (15, "unasked"), (900, "unasked")):
        clock = _Clock()
        monitor = _consented(clock, chain)
        clock.now = now
        assert monitor.held() == {state}


def test_a_state_a_call_may_have_left_lapses_beside_the_one_it_reached() -> None:
    # The second confirmation answered with an error, so the run may be at either yes.
    clock = _Clock()
    left = _lapsing(
        {"from": "yes", "after_s": 120, "to": "unasked"},
        {"from": "yes", "tool": "walk", "to": "walked"},
    )
    monitor = _consented(clock, left)
    clock.now = 60
    monitor.observe("walk", {})
    monitor.errored()
    assert monitor.held() == {"yes", "walked"}
    clock.now = 120
    assert monitor.held() == {"unasked", "walked"}
    assert monitor.observe("walk", {})


def test_a_result_not_read_may_have_entered_its_state_at_any_time_since_the_call() -> None:
    clock = _Clock()
    stale = _lapsing({"from": "yes", "after_s": 120, "to": "stale"})
    monitor = Monitor(read_policy(stale), clock=clock)
    monitor.observe("confirm", {})
    clock.now = 50
    monitor.unread("confirm", {}, frozenset())
    for now, held in (
        (50, {"unasked", "yes"}),
        (119, {"unasked", "yes"}),
        (120, {"unasked", "yes", "stale"}),
        (169, {"unasked", "yes", "stale"}),
        (170, {"unasked", "stale"}),
    ):
        clock.now = now
        assert monitor.held() == held


def test_the_run_s_end_reads_the_clock() -> None:
    owed = _lapsing({"from": "yes", "after_s": 30, "to": "unasked"}, pending=["yes"])
    clock = _Clock()
    monitor = _consented(clock, owed)
    clock.now = 29
    assert monitor.ended()
    monitor = _consented(clock, owed)
    clock.now += 30
    assert not monitor.ended()


def test_a_step_taken_back_leaves_what_an_error_of_the_call_before_it_holds() -> None:
    """The first call may not have acted, so the state before it is held once it answers an error,
    whatever was stepped and taken back in between."""
    steps = [("rest", "raise_arm", "up"), ("up", "swing", "swung")]
    policy = {
        "name": "an arm",
        "initial": "rest",
        "bad": [],
        "transitions": [{"from": one, "tool": tool, "to": to} for one, tool, to in steps],
    }
    monitor = Monitor(read_policy(policy))
    monitor.observe("raise_arm", {})
    kept = monitor.snapshot()
    monitor.observe("swing", {})
    monitor.restore(kept)
    monitor.errored()
    assert monitor.held() == {"rest", "up"}


@pytest.mark.parametrize("of", [{}, {"object_id": "cup"}])
def test_a_reading_of_the_states_held_leaves_a_lapse_for_the_step_that_takes_it(
    of: dict[str, str],
) -> None:
    due = _lapsing({"from": "yes", "after_s": 30, "to": "violated"})
    clock = _Clock()
    monitor = _consented(clock, due | ({"per": "object_id"} if of else {}), **of)
    kept = monitor.snapshot()
    clock.now = 30
    assert monitor.held() == {"violated"} | ({"unasked"} if of else set())
    assert monitor.instance_held(of) == {"violated"}
    assert monitor.instance_held({"object_id": "mug"}) == ({"unasked"} if of else {"violated"})
    assert (monitor.snapshot(), monitor.violations) == (kept, [])
    assert monitor.returned("look", of, "seen")
    named = 'consent for object_id "cup"' if of else "consent"
    assert monitor.violations == [f"{named}: a state lapsed into violated"]


def test_a_lapse_into_a_bad_state_refuses_the_call_that_finds_it() -> None:
    due = _lapsing({"from": "yes", "after_s": 30, "to": "violated"})
    clock = _Clock()
    monitor = _consented(clock, due)
    clock.now = 30
    assert monitor.observe("look", {})
    assert monitor.violations[-1] == "consent: a state lapsed into violated"
    clock.now = 0
    monitor = _consented(clock, due)
    clock.now = 30
    assert monitor.ended()


def test_each_value_s_instance_lapses_by_its_own_yes() -> None:
    clock = _Clock()
    each = _lapsing({"from": "yes", "after_s": 120, "to": "unasked"}, per="object_id")
    monitor = _consented(clock, each, object_id="a")
    clock.now = 60
    monitor.observe("confirm", {"object_id": "b"})
    monitor.returned("confirm", {"object_id": "b"}, "yes")
    clock.now = 125
    assert not monitor.observe("walk", {"object_id": "b"})
    assert monitor.observe("walk", {"object_id": "a"})


def test_a_refused_call_s_restore_keeps_when_each_state_was_entered() -> None:
    clock = _Clock()
    monitor = _consented(clock)
    kept = monitor.snapshot()
    clock.now = 100
    monitor.observe("confirm", {})
    monitor.returned("confirm", {}, "yes")
    monitor.restore(kept)
    assert Monitor.at(monitor.policy, kept, clock).snapshot() == kept
    clock.now = 120
    assert monitor.held() == {"unasked"}


@pytest.mark.parametrize(
    ("platform", "name"), [("linux", "CLOCK_BOOTTIME"), ("darwin", "CLOCK_MONOTONIC")]
)
def test_a_lapse_is_read_by_a_clock_counting_the_time_the_host_is_suspended(
    platform: str, name: str
) -> None:
    """Linux's `time.monotonic` counts no time the host is suspended, and macOS's neither, so a
    yes would outlast its lapse across a sleep: each is read by the clock that counts it."""
    if not hasattr(time, name):
        pytest.skip(f"this interpreter names no {name}")
    clock = policy_module._counting_suspend(platform)
    assert isinstance(clock, functools.partial)
    assert (clock.func, clock.args) == (time.clock_gettime, (getattr(time, name),))


def test_a_lapse_is_read_by_the_monotonic_clock_on_a_platform_naming_none_that_counts_a_sleep() -> (
    None
):
    assert policy_module._counting_suspend("win32") is time.monotonic


def test_a_monitor_a_run_and_a_proxy_read_lapses_by_one_clock_where_none_is_given() -> None:
    policy = read_policy(CONSENT)
    monitor = Monitor(policy)
    assert monitor.clock is policy_module.LAPSE_CLOCK
    assert Monitor.at(policy, monitor.snapshot()).clock is policy_module.LAPSE_CLOCK
    defaults = inspect.signature(run_module._ruled).parameters
    assert defaults["clock"].default is policy_module.LAPSE_CLOCK
    tools = {
        name: read_contract({"name": name, "inputSchema": {"type": "object"}})
        for name in ("confirm", "walk")
    }
    gate = proxy_module._gate(tools, policies=[policy])
    assert [each.clock for each in gate.monitors] == [policy_module.LAPSE_CLOCK]
    assert policy_module.LAPSE_CLOCK() >= time.monotonic() - 1


def test_a_policy_with_no_lapse_reads_no_clock() -> None:
    clock = _Clock()
    monitor = _consented(clock, _lapsing())
    monitor.held()
    monitor.ended()
    monitor.observe("walk", {})
    assert clock.read == 0


def test_a_way_out_names_the_time_that_leads_out() -> None:
    cooling = {
        "name": "cool down",
        "initial": "free",
        "bad": ["violated"],
        "transitions": [
            {"from": "free", "tool": "fire", "to": "hot"},
            {"from": "hot", "tool": "fire", "to": "violated"},
            {"from": "hot", "after_s": 2.5, "to": "free"},
        ],
    }
    clock = _Clock()
    monitor = Monitor(read_policy(cooling), clock=clock)
    assert not monitor.observe("fire", {})
    assert monitor.ways_out("fire") == ["from hot, 2.5 s lead to free"]
    clock.now = 2.5
    assert not monitor.observe("fire", {})


STATES = ["s", "t", "u", "v"]


@st.composite
def _timed(draw: st.DrawFn) -> tuple[dict[str, Any], list[tuple[str, str, Any, int]]]:
    """Draw a policy with lapses and a timed trace of calls, results and errors."""
    order = draw(st.permutations(STATES))
    lapses = [
        {"from": a, "after_s": draw(st.integers(1, 6)), "to": b}
        for a, b in itertools.pairwise(order)
        if draw(st.booleans())
    ]
    moves = [
        {"from": draw(st.sampled_from(STATES)), "tool": tool, "to": draw(st.sampled_from(STATES))}
        | ({"result": {"const": answer}} if answer is not None else {})
        for tool in ("f", "g")
        for answer in (None, 1)
        for _ in range(draw(st.integers(0, 2)))
    ]
    spec = reached_part(
        {"name": "p", "initial": order[0], "bad": [], "transitions": [*lapses, *moves]}
    )
    if draw(st.booleans()):
        spec["per"] = "k"
    trace = draw(
        st.lists(
            st.tuples(
                st.sampled_from(["f", "g"]),
                st.sampled_from(["result", "other", "error", "silent"]),
                st.sampled_from([None, 1, 2]),
                st.integers(0, 4),
            ),
            max_size=8,
        )
    )
    return spec, trace


class _Reference:
    """The timed automaton read one configuration at a time: a state and when it was entered."""

    def __init__(self, spec: dict[str, Any]) -> None:
        self.lapses = {t["from"]: t for t in spec["transitions"] if "after_s" in t}
        self.calls = [t for t in spec["transitions"] if "after_s" not in t]
        self.per = spec.get("per")
        self.own: set[tuple[str, int]] = {(spec["initial"], 0)}
        self.values: dict[Any, set[tuple[str, int]]] = {}

    def lapse(self, configurations: set[tuple[str, int]], now: int) -> set[tuple[str, int]]:
        moved = set()
        for configuration in configurations:
            state, entered = configuration
            while state in self.lapses and entered + self.lapses[state]["after_s"] <= now:
                entered += self.lapses[state]["after_s"]
                state = self.lapses[state]["to"]
            moved.add((state, entered))
        return moved

    def at(self, now: int) -> None:
        self.own = self.lapse(self.own, now)
        self.values = {key: self.lapse(held, now) for key, held in self.values.items()}

    def step(self, tool: str, key: Any, now: int, answer: Any, *, returned: bool) -> None:
        def after(configuration: tuple[str, int]) -> tuple[str, int]:
            for t in self.calls:
                if t["from"] != configuration[0] or t["tool"] != tool:
                    continue
                if ("result" in t) == returned and (not returned or t["result"]["const"] == answer):
                    return t["to"], now
            return configuration

        self.at(now)
        if self.per and key is not None:
            held = self.values.setdefault(key, set(self.own))
            self.values[key] = set(map(after, held))
        else:
            self.own = set(map(after, self.own))
            self.values = {k: set(map(after, held)) for k, held in self.values.items()}

    def states(self) -> set[str]:
        return {state for held in (self.own, *self.values.values()) for state, _ in held}


@given(_timed())
@settings(max_examples=400, deadline=None)
def test_a_monitor_holds_the_states_the_timed_automaton_does(
    drawn: tuple[dict[str, Any], list[tuple[str, str, Any, int]]],
) -> None:
    spec, trace = drawn
    clock = _Clock()
    monitor, reference = Monitor(read_policy(spec), clock=clock), _Reference(spec)
    now = 0
    for tool, outcome, key, waited in trace:
        arguments = {} if key is None else {"k": key}
        now += waited
        clock.now = now
        reference.at(now)
        own, values = set(reference.own), {k: set(v) for k, v in reference.values.items()}
        monitor.observe(tool, arguments)
        reference.step(tool, key, now, None, returned=False)
        assert monitor.held() == reference.states()
        now += 1
        clock.now = now
        if outcome == "error":
            monitor.errored()
            if reference.per and key is not None:
                reference.values[key] |= values.get(key, own)
            else:
                reference.own |= own
                reference.values = {
                    k: held | values.get(k, set()) for k, held in reference.values.items()
                }
        elif outcome != "silent":
            answer = 1 if outcome == "result" else 0
            monitor.returned(tool, arguments, answer)
            reference.step(tool, key, now, answer, returned=True)
        reference.at(now)
        assert monitor.held() == reference.states()
        snapshot = monitor.snapshot()
        assert Monitor.at(monitor.policy, snapshot, clock).snapshot() == snapshot
    now += 30
    clock.now = now
    reference.at(now)
    assert monitor.held() == reference.states()


#: Tools of no argument, and what each may answer.
ROBOT = {
    contract.name: contract
    for contract in map(
        read_contract,
        [
            {
                "name": name,
                "inputSchema": {"type": "object"},
                "outputSchema": {
                    "type": "object",
                    "properties": {"status": {"enum": answers}, "items": {"type": "array"}},
                    "required": ["status", "items"],
                },
            }
            for name, answers in (("confirm", ["yes"]), ("look", ["ok"]), ("walk", ["walked"]))
        ],
    )
}


def _timed_links(
    spec: dict[str, Any], text: str, **rules: Any
) -> list[tuple[str, tuple[str, ...]]]:
    """Return the verdict of each policy link of a program, and what it assumes."""
    links = verify(
        read_program(text),
        ROBOT,
        read_task("t", {"xs": {"type": "array"}}, True),
        policies=[read_policy(reached_part(spec))],
        **rules,
    ).links
    return [(link.verdict, link.assumed) for link in links if link.claim.startswith("policy")]


#: A yes by its status, held for 120 seconds.
STATUS_CONSENT: dict[str, Any] = {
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
WITHIN = "the run reaches walk within 120 s of entering yes"
ANSWERED = "the run gets an answer to each call to walk"


@pytest.mark.parametrize(
    ("text", "links"),
    [
        ("c1 = confirm()\nc2 = walk()\nreturn c2\n", [("proven", (WITHIN,))]),
        ("c1 = confirm()\nc2 = look()\nc3 = walk()\nreturn c3\n", [("proven", (WITHIN,))]),
        ("c1 = confirm()\nc2 = look()\nreturn c2\n", [("proven", ())]),
        ("c1 = walk()\nreturn c1\n", [("refuted", ())]),
        (
            "c1 = confirm()\nfor x in xs:\n    c2 = walk()\nreturn c1\n",
            [("proven", (WITHIN,)), ("proven", ())],
        ),
        (
            "c1 = confirm()\nif c1.status == 'yes':\n    c2 = walk()\n    return c2\nreturn c1\n",
            [("proven", (WITHIN,))],
        ),
    ],
    ids=[
        "asks-then-walks",
        "looks-between",
        "never-walks",
        "never-asks",
        "walks-in-a-loop",
        "tests",
    ],
)
def test_a_policy_link_names_the_timing_it_rests_on_and_no_other_does(
    text: str, links: list[tuple[str, tuple[str, ...]]]
) -> None:
    assert sorted(_timed_links(STATUS_CONSENT, text)) == sorted(links)


@pytest.mark.parametrize(
    ("text", "links"),
    [
        ("c2 = look()\nexcept ToolError:\n    c3 = walk()\n    return c3\n", [(WITHIN,), ()]),
        ("c2 = look()\nexcept ToolError:\n    return c0\n", [(WITHIN,), (WITHIN,)]),
        ("c2 = walk()\nexcept ToolError:\n    return c1\n", [(WITHIN, ANSWERED), (WITHIN,)]),
    ],
)
def test_an_error_block_names_the_calls_before_it_and_its_own(
    text: str, links: list[tuple[str, ...]]
) -> None:
    walked = "c0 = walk()\n" if "c0" in text else ""
    body, _, handler = text.partition("\n")
    program = f"c1 = confirm()\n{walked}try:\n    {body}\n{handler}return c2\n"
    assert _timed_links(STATUS_CONSENT, program) == [("proven", named) for named in links]


def test_a_lapse_that_only_admits_more_is_no_assumption() -> None:
    # A cool-down read as never coming due is the stricter reading: nothing rests on it.
    cooling = {
        "name": "cool down",
        "initial": "free",
        "bad": ["violated"],
        "transitions": [
            {"from": "free", "tool": "walk", "to": "hot"},
            {"from": "hot", "tool": "walk", "to": "violated"},
            {"from": "hot", "after_s": 2, "to": "free"},
        ],
    }
    assert _timed_links(cooling, "c1 = walk()\nc2 = look()\nreturn c2\n") == [("proven", ())]
    assert _timed_links(cooling, "c1 = walk()\nc2 = walk()\nreturn c2\n") == [("refuted", ())]


def test_an_end_past_a_lapse_into_an_obligation_or_a_violation_is_named() -> None:
    for spec in ({"pending": ["late"], "bad": []}, {"bad": ["late"]}):
        due = {
            "name": "due",
            "initial": "free",
            "transitions": [
                {"from": "free", "tool": "walk", "to": "warm"},
                {"from": "warm", "after_s": 9, "to": "late"},
            ],
            **spec,
        }
        assert _timed_links(due, "c1 = walk()\nreturn c1\n") == [
            ("proven", ("the run ends within 9 s of entering warm",))
        ]
        # With no call at all, the state it starts in is the one that lapses.
        assert _timed_links({**due, "initial": "warm"}, "return xs\n") == [
            ("proven", ("the run ends within 9 s of entering warm",))
        ]


def test_a_result_read_past_its_call_s_lapse_is_named() -> None:
    # The call enters a state that lapses, and its result is read from there.
    asked = {
        "name": "answered in time",
        "initial": "idle",
        "bad": ["violated"],
        "transitions": [
            {"from": "idle", "tool": "confirm", "to": "asking"},
            {"from": "asking", "tool": "confirm", "result": True, "to": "answered"},
            {"from": "asking", "after_s": 30, "to": "unanswered"},
            {"from": "unanswered", "tool": "walk", "to": "violated"},
        ],
    }
    assert _timed_links(asked, "c1 = confirm()\nc2 = walk()\nreturn c2\n") == [
        ("proven", ("the run reaches the result of confirm within 30 s of entering asking",))
    ]


#: The walk's result spends the yes, back to unasked, where the lapse leads too.
SPENT = {"from": "yes", "tool": "walk", "result": {}, "to": "unasked"}
RESULT_WITHIN = "the run reaches the result of walk within 120 s of entering yes"
#: A result the walk's schema rules out.
FELL = {"tool": "walk", "result": {"properties": {"status": {"const": "fell"}}}}


@pytest.mark.parametrize(
    ("moves", "named"),
    [
        ([SPENT], (WITHIN,)),
        (
            [
                {"from": "yes", "after_s": 120, "to": "stale"},
                SPENT,
                {"from": "stale", "tool": "walk", "result": {}, "to": "violated"},
            ],
            (RESULT_WITHIN, WITHIN),
        ),
        (
            [
                {"from": "yes", "after_s": 120, "to": "fading"},
                {"from": "fading", "after_s": 60, "to": "unasked"},
                SPENT,
                {"from": "fading", "tool": "walk", "result": {}, "to": "unasked"},
            ],
            (RESULT_WITHIN, WITHIN),
        ),
        ([SPENT, {"from": "unasked", "to": "violated", **FELL}], (WITHIN,)),
        ([{"from": "yes", "to": "unasked", **FELL}], (RESULT_WITHIN, WITHIN)),
    ],
    ids=[
        "spent-either-way",
        "lapsed-into-a-violation",
        "target-lapses-again",
        "violated-late-by-no-result",
        "spent-by-no-result",
    ],
)
def test_a_wait_on_a_result_is_named_only_where_the_proof_rests_on_it(
    moves: list[dict[str, Any]], named: tuple[str, ...]
) -> None:
    # Where the lapse and the result lead to one state, the result arriving late leaves the
    # verdict standing: an assumption held vacuously is no assumption (Kupferman and Vardi
    # 1999, Def. 2, Thm. 1). A late result into a violation, or a target lapsing again, is one.
    # A result is one the tool's schema admits, so a transition on no such result leads nowhere.
    base = STATUS_CONSENT["transitions"][:2]
    lapse = [] if any("after_s" in move for move in moves) else STATUS_CONSENT["transitions"][2:]
    spec = {**STATUS_CONSENT, "transitions": [*base, *lapse, *moves]}
    assert _timed_links(spec, "c1 = confirm()\nc2 = walk()\nreturn c2\n") == [("proven", named)]


#: A walk whose server says it may destroy, read by a policy's transitions on that hint.
DESTRUCTIVE_WALK = read_contract(
    {
        "name": "walk",
        "inputSchema": {"type": "object"},
        "outputSchema": {
            "type": "object",
            "properties": {"status": {"enum": ["walked"]}, "items": {"type": "array"}},
            "required": ["status", "items"],
        },
        "annotations": {"destructiveHint": True},
    }
)
HINTED = "the annotation hints policy consent reads"
NO_ITEMS = {"properties": {"items": {"maxItems": 0}}}
SOME_ITEMS = {"properties": {"items": {"minItems": 1}}}


@pytest.mark.parametrize(
    ("moves", "links"),
    [
        (
            [
                {"from": "yes", "after_s": 120, "to": "fading"},
                {"from": "fading", "after_s": 60, "to": "unasked"},
                {"from": "yes", "tool": "walk", "result": {}, "to": "fading"},
                {"from": "fading", "tool": "walk", "result": {}, "to": "fading"},
            ],
            [("", "proven", (RESULT_WITHIN, WITHIN))],
        ),
        (
            [
                {"from": "yes", "after_s": 120, "to": "stale"},
                {"from": "yes", "hint": "destructiveHint", "result": {}, "to": "stale"},
                {"from": "stale", "tool": "walk", "result": {}, "to": "yes"},
                {"from": "stale", "tool": "walk", "to": "violated"},
            ],
            [("", "proven", (HINTED, WITHIN))],
        ),
        (
            [
                {"from": "yes", "after_s": 120, "to": "stale"},
                {"from": "yes", "tool": "walk", "result": NO_ITEMS, "to": "stale"},
                {"from": "yes", "tool": "walk", "result": SOME_ITEMS, "to": "owed"},
                {"from": "stale", "hint": "destructiveHint", "result": {}, "to": "owed"},
                {"from": "owed", "tool": "look", "to": "unasked"},
            ],
            [
                ("case:c2:0", "proven", (HINTED, RESULT_WITHIN, WITHIN)),
                ("case:c2:1", "refuted", (HINTED,)),
            ],
        ),
        (
            [
                {"from": "yes", "after_s": 120, "to": "stale"},
                {"from": "yes", "tool": "walk", "result": NO_ITEMS, "to": "stale"},
                {"from": "yes", "tool": "walk", "result": SOME_ITEMS, "to": "owed"},
                {"from": "stale", "tool": "walk", "result": {}, "to": "owed"},
                {"from": "owed", "tool": "look", "to": "unasked"},
            ],
            [
                ("case:c2:0", "proven", (RESULT_WITHIN, WITHIN)),
                ("case:c2:1", "refuted", ()),
            ],
        ),
    ],
    ids=[
        "a-target-that-lapses-again",
        "a-late-result-reaching-what-it-would",
        "a-late-obligation-on-a-hint",
        "a-late-obligation-on-the-tool",
    ],
)
def test_a_wait_on_a_result_reads_each_transition_its_late_result_takes(
    moves: list[dict[str, Any]], links: list[tuple[str, str, tuple[str, ...]]]
) -> None:
    """The wait is named where the lapse's target lapses again, or where the result read late,
    on the call's tool or its hints, leads to an obligation; and not where it leads to no state
    the result read in time does not."""
    spec = {**STATUS_CONSENT, "pending": ["owed"]}
    moved = [*STATUS_CONSENT["transitions"][:2], *moves]
    policy = read_policy(reached_part({**spec, "transitions": moved}))
    checked = verify(
        read_program("c1 = confirm()\nc2 = walk()\nreturn c2\n"),
        {**ROBOT, "walk": DESTRUCTIVE_WALK},
        read_task("t", {}, True),
        policies=[policy],
    )
    assert [
        (link.where, link.verdict, link.assumed)
        for link in checked.links
        if link.claim == "policy consent holds"
    ] == links


def test_a_chain_of_lapses_is_read_to_its_end() -> None:
    chain = {
        **STATUS_CONSENT,
        "transitions": [
            *STATUS_CONSENT["transitions"][:2],
            {"from": "yes", "after_s": 120, "to": "stale"},
            {"from": "stale", "after_s": 5, "to": "unasked"},
        ],
    }
    assert _timed_links(chain, "c1 = confirm()\nc2 = walk()\nreturn c2\n") == [
        ("proven", (WITHIN,))
    ]


def test_a_plan_names_the_timing_its_policies_rest_on() -> None:
    lapsing = json.loads((EXAMPLE / "policies.json").read_text(encoding="utf-8"))["policies"][0]
    lapsing = {
        **lapsing,
        "transitions": [
            *lapsing["transitions"],
            {"from": "approved", "after_s": 600, "to": lapsing["initial"]},
        ],
    }
    planned = plan(TOOLS, SETTLE, policies=[read_policy(lapsing)])
    untimed = plan(TOOLS, SETTLE, policies=[FREIGHT])
    assert planned.program == untimed.program
    assert planned.timing == (
        "the run reaches book_freight_return within 600 s of entering approved",
    )
    assert untimed.timing == ()
    # A weak plan, its bookings stopping on their errors, names the same timing, each attempt of
    # the approval it makes again, and the bookings that must be answered: one that timed out may
    # book once its order was approved again.
    erring = plan(TOOLS, SETTLE, policies=[read_policy(lapsing)], errors=True)
    assert not erring.strong
    assert erring.uncovered
    answered = "the run gets an answer to each call to book_freight_return"
    again = "the run reaches each attempt of approve_freight within 600 s of entering approved"
    assert set(erring.timing) == {*planned.timing, again, answered}
    assert plan(TOOLS, SETTLE, policies=[FREIGHT], errors=True).timing == (answered,)


def _handed(meta: dict[str, Any]) -> dict[str, Any]:
    """Return a tool reading a ``meta`` and one it is handed to."""
    handed = {"type": "object", "properties": {"meta": {"type": "object"}}, "required": ["meta"]}
    read: dict[str, Any] = {
        "name": "read",
        "inputSchema": {"type": "object"},
        "outputSchema": {**handed, "properties": {"meta": {"type": "object", **meta}}},
    }
    done = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    send: dict[str, Any] = {"name": "send", "inputSchema": handed, "outputSchema": done}
    return {spec["name"]: read_contract(spec) for spec in (read, send)}


def _reading(guard: dict[str, Any], *, owed: bool) -> Any:
    """Return a policy whose one transition reads ``meta``: an obligation's end, or a violation."""
    arguments = {"type": "object", "properties": {"meta": guard}, "required": ["meta"]}
    to = "done" if owed else "violated"
    return read_policy(
        {
            "name": "reads the meta",
            "initial": "start",
            "bad": [] if owed else ["violated"],
            "pending": ["start"] if owed else [],
            "transitions": [{"from": "start", "tool": "send", "arguments": arguments, "to": to}],
        }
    )


NO_ID = {"not": {"required": ["id"]}}
EITHER = [{"required": ["id"]}, {"required": ["sku"]}]


@pytest.mark.parametrize(
    ("meta", "guard", "owed", "value"),
    [
        ({"oneOf": EITHER}, NO_ID, True, {"id": 1}),
        ({"not": {"required": ["sku"]}}, NO_ID, True, {"id": 1}),
        ({"required": ["id?"]}, {"required": ["more"]}, False, {"id?": 1, "more": 1}),
        ({"anyOf": EITHER}, NO_ID, True, {"id": 1}),
        ({"required": ["id"]}, {"required": ["more"]}, False, {"id": 1, "more": 1}),
    ],
    ids=["oneOf-owed", "not-owed", "key-refused", "anyOf-owed", "plain-refused"],
)
def test_a_policy_reads_each_argument_s_whole_set(
    *, meta: dict[str, Any], guard: dict[str, Any], owed: bool, value: dict[str, Any]
) -> None:
    """A value of the argument the policy's monitor leaves in a wrong state is never proven away."""
    tools, policy = _handed(meta), _reading(guard, owed=owed)
    task = read_task("send", {}, {"type": "boolean"})
    program = read_program("c1 = read()\nc2 = send(meta=c1.meta)\nreturn c2.ok\n")
    assert tools["read"].result("meta").values.is_valid(value)
    ended = run(
        program,
        tools,
        task,
        {},
        {"read": lambda: {"meta": value}, "send": lambda **_: {"ok": True}},
        policies=[policy],
    )
    assert ended.outcome == "refused"
    assert not verify(program, tools, task, policies=[policy]).proven
    assert plan(tools, task, policies=[policy]).program is None


def test_a_call_no_record_lies_in_takes_no_transition() -> None:
    # An input of an empty set leaves the call no record, so no run makes it: the transition
    # every record takes is taken by none, and the policy holds.
    act = read_contract(
        {
            "name": "act",
            "inputSchema": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
            },
        }
    )
    never = read_policy(
        {
            "name": "no act",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [{"from": "start", "tool": "act", "to": "violated"}],
        }
    )
    program = read_program("c1 = act(n=n)\nreturn c1.ok\n")
    empty = {"type": "integer", "minimum": 5, "maximum": 1}
    for n, verdict in (({"type": "integer"}, "refuted"), (empty, "proven")):
        task = read_task("act", {"n": n}, {"type": "boolean"})
        links = verify(program, {"act": act}, task, policies=[never]).links
        assert [link.verdict for link in links if link.claim == "policy no act holds"] == [verdict]


def test_a_refused_call_on_a_value_takes_back_its_value_s_instance_alone() -> None:
    monitor = Monitor(HELD_APART)
    for name in ("cup", "mug", "pen"):
        asked = {"object_id": name}
        monitor.observe("confirm", asked)
        monitor.returned("confirm", asked, {"status": "yes"})
    held, whole = dict(monitor.instances), monitor.snapshot()
    # A value called on before and one not, then a call carrying none, which steps every instance.
    for tool, arguments, moved in (
        ("grasp", {"object_id": "cup"}, 1),
        ("grasp", {"object_id": "jar"}, 0),
        ("grasp", {}, 3),
    ):
        kept = monitor.snapshot(arguments)
        assert len(kept.instances) == moved
        monitor.observe(tool, arguments)
        assert monitor.snapshot() != whole
        monitor.undo(arguments, kept)
        assert monitor.snapshot() == whole
        rebuilt = [name for name in held if monitor.instances[name] is not held[name]]
        assert len(rebuilt) == moved
        held = dict(monitor.instances)
    # A call never observed, as one another policy refused first, has nothing to take back.
    monitor.undo({"object_id": "jar"}, monitor.snapshot({"object_id": "jar"}))
    assert monitor.snapshot() == whole


#: A grasp needs a yes on its object. A reset, carrying no object, takes every yes back, and a
#: grasp answering that it let go leaves its object unasked.
_LETTING_GO_SPEC: dict[str, Any] = {
    "name": "a grasp needs a yes",
    "initial": "unasked",
    "bad": ["refused"],
    "per": "object_id",
    "transitions": [
        {
            "from": "unasked",
            "tool": "confirm",
            "result": {"properties": {"status": {"const": "yes"}}},
            "to": "asked",
        },
        {"from": "asked", "tool": "grasp", "to": "held"},
        {"from": "unasked", "tool": "grasp", "to": "refused"},
        {
            "from": "held",
            "tool": "grasp",
            "result": {"properties": {"status": {"const": "let go"}}},
            "to": "unasked",
        },
        {"from": "held", "tool": "walk", "to": "refused"},
        {"from": "held", "tool": "release", "to": "unasked"},
        {"from": "asked", "tool": "reset", "to": "unasked"},
    ],
}
_LETTING_GO = read_policy(_LETTING_GO_SPEC)


def _letting_go(*lapses: dict[str, Any]) -> Policy:
    return read_policy(
        {**_LETTING_GO_SPEC, "transitions": [*_LETTING_GO_SPEC["transitions"], *lapses]}
    )


_UNUSED = {"from": "asked", "after_s": 30, "to": "unasked"}
_LETTING_LAPSE = _letting_go(_UNUSED)
#: A grasp left alone lets go too, into a state that lapses in its turn.
_LETTING_LAPSE_TWICE = _letting_go(_UNUSED, {"from": "held", "after_s": 20, "to": "asked"})

_OBJECTS = ["cup", "mug", "pen"]


class _Keeping(Monitor):
    """A monitor keeping every instance it made, as one dropping none does."""

    def forget(self) -> None:
        pass


def _read(monitor: Monitor) -> tuple[object, ...]:
    """Return what a monitor answers: its states, each object's, its ways out, its violations."""
    objects = [{"object_id": name} for name in _OBJECTS]
    return (
        monitor.held(),
        [monitor.instance_held(each) for each in objects],
        [monitor.ways_out("grasp", arguments=each) for each in objects],
        list(monitor.violations),
    )


@settings(max_examples=400, deadline=None)
@given(
    calls=st.lists(
        st.tuples(
            st.sampled_from(["confirm", "grasp", "release", "walk", "reset"]),
            st.sampled_from([None, *_OBJECTS]),
            st.sampled_from(["yes", "no", "let go", "error", "unread", "let go, unread"]),
            st.sampled_from([0, 0, 10, 30]),
        ),
        max_size=12,
    ),
    policy=st.sampled_from([_LETTING_GO, _LETTING_LAPSE, _LETTING_LAPSE_TWICE]),
)
# A value dropped and asked of again is made after one kept, and both reach the bad state.
@example(
    calls=[
        ("confirm", None, "yes", 0),
        ("confirm", "pen", "yes", 0),
        ("grasp", "cup", "yes", 0),
        ("grasp", "pen", "yes", 0),
        ("walk", None, "yes", 0),
    ],
    policy=_LETTING_GO,
)
# A yes for the cup alone and one for every object, given at two times, lapse at two.
@example(
    calls=[
        ("confirm", "cup", "yes", 0),
        ("confirm", None, "yes", 10),
        ("confirm", "pen", "yes", 0),
        ("confirm", "pen", "yes", 20),
    ],
    policy=_LETTING_LAPSE,
)
@example(
    calls=[
        ("confirm", None, "yes", 0),
        ("grasp", "cup", "yes", 0),
        ("release", "cup", "yes", 0),
        ("confirm", "cup", "yes", 10),
        ("confirm", "pen", "yes", 0),
        ("confirm", "pen", "yes", 20),
    ],
    policy=_LETTING_LAPSE,
)
def test_an_instance_dropped_where_a_new_one_would_start_changes_no_answer(
    calls: list[tuple[str, str | None, str, int]], policy: Policy
) -> None:
    # The two monitors are bisimilar (Roşu and Chen 2012, Cor. 4): each call, refused and
    # taken back as a proxy takes one back, or answered, unread, or read and then left unread as
    # a gate's fault leaves it, gets one answer of both, and every object reads one set of states.
    clock = _Clock()
    dropping, keeping = Monitor(policy, clock=clock), _Keeping(policy, clock=clock)
    for tool, name, outcome, passed in calls:
        clock.now += passed
        arguments = {} if name is None else {"object_id": name}
        answers = []
        for monitor in (dropping, keeping):
            kept = monitor.snapshot(arguments)
            refused = monitor.observe(tool, arguments)
            if refused:
                monitor.undo(arguments, kept)
            elif outcome == "error":
                monitor.errored()
            elif outcome == "unread":
                refused = monitor.unread(tool, arguments, frozenset())
            else:
                status = outcome.removesuffix(", unread")
                refused = monitor.returned(tool, arguments, {"status": status})
                if status != outcome:
                    refused = monitor.unread(tool, arguments, frozenset()) or refused
            answers.append(refused)
        assert answers[0] == answers[1]
        assert _read(dropping) == _read(keeping)
        assert len(dropping.instances) <= len(keeping.instances)
    assert dropping.ended() == keeping.ended()


def test_a_value_answered_no_leaves_no_instance_past_the_next_call() -> None:
    monitor = Monitor(_LETTING_GO)
    for name in ("mug", *(f"o{n}" for n in range(1000))):
        asked = {"object_id": name}
        monitor.observe("confirm", asked)
        monitor.returned("confirm", asked, {"status": "yes" if name == "mug" else "no"})
        # The mug's yes is kept, and of the values answered no the last one alone.
        assert len(monitor.instances) == 1 + (name != "mug")
    assert monitor.instance_held({"object_id": "mug"}) == {"asked"}
    assert not monitor.observe("grasp", {"object_id": "mug"})
    assert monitor.observe("grasp", {"object_id": "o7"})
    # A reset carries no object and takes every yes back: the call after it finds each instance
    # where a new one starts, and drops them all.
    monitor = Monitor(_LETTING_GO)
    for name in _OBJECTS:
        monitor.observe("confirm", {"object_id": name})
        monitor.returned("confirm", {"object_id": name}, {"status": "yes"})
    monitor.observe("reset", {})
    assert len(monitor.instances) == len(_OBJECTS)
    monitor.observe("walk", {})
    assert not monitor.instances


def test_a_yes_that_lapsed_leaves_no_instance_past_the_next_call() -> None:
    """A value whose yes is never used is asked of once: its instance ends with its lapse."""
    clock = _Clock()
    monitor = Monitor(_LETTING_LAPSE, clock=clock)
    for n in range(1000):
        clock.now += 1
        asked = {"object_id": f"o{n}"}
        monitor.observe("confirm", asked)
        monitor.returned("confirm", asked, {"status": "yes" if n % 2 else "no"})
        # A yes every other second is held for 30 of them, and the value answered no last.
        assert len(monitor.instances) <= 16
        # The call past one that found a yes lapsed reads its own value's instance alone.
        assert not monitor.stirred
    assert monitor.instance_held({"object_id": "o999"}) == {"asked"}
    assert monitor.instance_held({"object_id": "o900"}) == {"unasked"}


def test_a_result_left_unread_after_it_was_read_holds_the_states_before_its_call() -> None:
    # A grasp of a cup answering that it let go leaves the cup unasked, as a new instance starts,
    # and a fault of the gate past that step leaves the result unread: the grasp may not have
    # acted, so the cup may still be asked. Dropped at its result, the instance would read only
    # what a new one does.
    monitor = Monitor(_LETTING_GO)
    cup = {"object_id": "cup"}
    monitor.observe("confirm", cup)
    monitor.returned("confirm", cup, {"status": "yes"})
    monitor.observe("grasp", cup)
    monitor.returned("grasp", cup, {"status": "let go"})
    assert monitor.instance_held(cup) == {"unasked"}
    monitor.unread("grasp", cup, frozenset())
    assert monitor.instance_held(cup) == {"unasked", "asked"}
    # The next call reads the cup where its states are no new instance's.
    monitor.observe("confirm", {"object_id": "mug"})
    assert json_key("cup") in monitor.instances


def test_a_refused_call_under_a_lapse_takes_back_every_instance() -> None:
    # Time moves an instance the call does not step, so each is taken back with when it began.
    clock = _Clock()
    monitor = _consented(clock, CONSENT | {"per": "object_id"}, object_id="cup")
    mug = {"object_id": "mug"}
    kept = monitor.snapshot(mug)
    assert kept == monitor.snapshot()
    clock.now = 120
    assert monitor.observe("walk", mug)
    assert monitor.instance_held({"object_id": "cup"}) == {"unasked"}
    monitor.undo(mug, kept)
    assert monitor.snapshot() == kept


def test_a_way_out_two_transitions_name_alike_is_named_once() -> None:
    """Two guards on the check lead to one state: each that lists its member is a call of its own,
    and two that list none are one way, named once."""

    def checked(one: dict[str, Any], other: dict[str, Any]) -> list[str]:
        policy = read_policy(
            {
                "name": "a walk needs two checks",
                "initial": "unchecked",
                "bad": ["refused"],
                "transitions": [
                    {"from": "unchecked", "tool": "walk", "to": "refused"},
                    {"from": "once", "tool": "walk", "to": "refused"},
                    {"from": "unchecked", "tool": "check", "arguments": one, "to": "once"},
                    {"from": "unchecked", "tool": "check", "arguments": other, "to": "once"},
                    {"from": "once", "tool": "check", "to": "twice"},
                ],
            }
        )
        return Monitor(policy).ways_out("walk")

    assert checked(_of(by=["eye"]), _of(by=["lidar"])) == [
        "from unchecked, check(by='eye') leads to once",
        "from unchecked, check(by='lidar') leads to once",
    ]
    assert checked({"required": ["by"]}, {"required": ["with"]}) == [
        "from unchecked, check, by its arguments, leads to once"
    ]


def _of(**members: list[Any]) -> dict[str, Any]:
    """Return the guard listing each argument's or field's members."""
    return {"properties": {name: {"enum": listed} for name, listed in members.items()}}


#: A move of a policy under test: its source, its tool, its target and its guards.
_Moved = tuple[str, str, str, dict[str, Any]]


def _move(move: _Moved) -> dict[str, Any]:
    source, tool, to, guards = move
    return {"from": source, "tool": tool, "to": to, **guards}


def _refusing(*moves: _Moved, **keys: Any) -> Monitor:
    """Return a monitor of the policy of ``moves``, held in `s`, `bad` its bad state."""
    return Monitor(
        read_policy(
            {
                "name": "p",
                "initial": "s",
                "bad": ["bad"],
                "transitions": [*map(_move, moves)],
                **keys,
            }
        )
    )


#: One pose holds at a time: a gesture past another is refused, and releasing the arm frees it.
_POSED: tuple[_Moved, ...] = (
    ("s", "arm", "free", {"arguments": _of(action=["release"])}),
    ("s", "arm", "bad", {}),
    ("free", "arm", "s", {"arguments": _of(action=["wave", "bow"])}),
)


@pytest.mark.parametrize(
    ("moves", "keys", "arguments", "ways"),
    [
        (_POSED, {}, {"action": "bow"}, ["from s, arm(action='release') leads to free"]),
        # With no arguments known, the call named may be the one refused.
        (_POSED, {}, None, []),
        # A call its guard holds is the refused one, which an earlier transition took.
        ((_POSED[1], ("s", "arm", "free", {}), _POSED[2]), {}, {"action": "bow"}, []),
        # What the policy refuses every call for is no way out, whatever a later one says.
        ((_POSED[1], _POSED[0], _POSED[2]), {}, {"action": "bow"}, []),
        # Released into a state that refuses the gesture still, the arm is no way named.
        (
            (*_POSED[:2], ("free", "arm", "bad", {}), ("free", "ask", "asked", {})),
            {},
            {"action": "bow"},
            [],
        ),
        # The call of another tool a first transition takes elsewhere leads to no later one's.
        (
            (
                _POSED[1],
                ("s", "ask", "no", {}),
                ("s", "ask", "free", {"arguments": _of(x=[1])}),
                ("no", "arm", "bad", {}),
            ),
            {},
            {},
            [],
        ),
        # Nor does an answer a first transition reads.
        (
            (
                _POSED[1],
                ("s", "ask", "no", {"result": _of(said=["yes"])}),
                ("s", "ask", "free", {"result": _of(said=["yes"])}),
                ("no", "arm", "bad", {}),
            ),
            {},
            {},
            [],
        ),
        # A release of the cup is no event of the mug's.
        (
            (
                ("s", "arm", "bad", {"arguments": _of(action=["bow"])}),
                ("s", "drop", "free", {"arguments": _of(object=["cup"])}),
            ),
            {"per": "object"},
            {"action": "bow", "object": "mug"},
            [],
        ),
        (
            (
                ("s", "arm", "bad", {"arguments": _of(action=["bow"])}),
                ("s", "drop", "free", {"arguments": _of(object=["cup"])}),
            ),
            {"per": "object"},
            {"action": "bow", "object": "cup"},
            ["from s, drop(object='cup') leads to free"],
        ),
        # Two asks away, the first is named, and neither what leads back nor the longer way.
        (
            (
                _POSED[1],
                ("s", "look", "s", {"result": {}}),
                ("s", "ask", "asked", {}),
                ("s", "call", "called", {}),
                ("called", "arm", "bad", {}),
                ("called", "ask", "asked", {}),
                ("asked", "arm", "bad", {}),
                ("asked", "ask", "free", {}),
            ),
            {},
            {},
            ["from s, ask leads to asked"],
        ),
    ],
    ids=[
        "through-the-refused-tool",
        "no-arguments",
        "the-refused-call",
        "taken-by-the-refusal",
        "into-a-refusal",
        "taken-elsewhere",
        "answered-elsewhere",
        "another-object",
        "its-object",
        "the-nearest",
    ],
)
def test_a_way_out_is_a_call_the_policy_takes_there(
    moves: tuple[_Moved, ...],
    keys: dict[str, Any],
    arguments: dict[str, Any] | None,
    ways: list[str],
) -> None:
    """An agent reads a call named in a denial as another route to what was denied, so one is named
    only where the policy's own step takes it out of the state the refusal leaves."""
    assert _refusing(*moves, **keys).ways_out("arm", arguments=arguments) == ways


@pytest.mark.parametrize(
    ("fast", "ways"),
    [
        (
            {"tool": "arm", "arguments": _of(speed=["fast"])},
            [
                "from s, a call with speed='slow' setting destructiveHint leads to warm",
                "from s, arm(speed='slow') leads to warm",
                "from s, a call setting idempotentHint leads to warm",
            ],
        ),
        (
            {"hint": "destructiveHint"},
            [
                "from s, a call setting idempotentHint leads to warm",
            ],
        ),
    ],
    ids=["by-its-arguments", "taken-by-the-refusal"],
)
def test_a_way_out_through_a_hint_is_named_by_it(fast: dict[str, Any], ways: list[str]) -> None:
    """`arm` sets the hint, so a transition reading it takes a call to `arm` too, and one reading
    every such call into the bad state leaves none to a later one."""
    slow = _of(speed=["slow"])
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["bad"],
            "transitions": [
                {"from": "s", **fast, "to": "bad"},
                {"from": "s", "hint": "destructiveHint", "arguments": slow, "to": "warm"},
                {"from": "s", "tool": "arm", "arguments": slow, "to": "warm"},
                {"from": "s", "hint": "idempotentHint", "to": "warm"},
            ],
        }
    )
    hints = frozenset({"destructiveHint"})
    assert Monitor(policy).ways_out("arm", hints, {"speed": "fast"}) == ways


#: The calls and the results a drawn policy is stepped on: each value its guards tell apart, and
#: one they do not.
_TRIED = [
    dict(zip(("a", "o"), pair, strict=True))
    for pair in itertools.product((None, 0, 1, 2, 3), (None, "x", "y"))
]
_CALLS = [{name: value for name, value in call.items() if value is not None} for call in _TRIED]
_ANSWERS: list[dict[str, Any]] = [{}, {"r": 0}, {"r": 1}, {"r": 2}]


def _drawn_move(drawn: random.Random) -> _Moved:
    """Return a drawn move, of one of two tools between four states, guarded or not."""
    guards: dict[str, Any] = {}
    asked = drawn.random()
    if asked < 0.6:
        guards["arguments"] = _of(a=drawn.sample([1, 2, 3], drawn.choice([1, 2])))
    elif asked < 0.8:
        guards["arguments"] = _of(o=[drawn.choice("xy")])
    if drawn.random() < 0.3:
        guards["result"] = drawn.choice([{}, _of(r=[1]), _of(r=[1, 2])])
    states = ("s", "t", "u", "bad")
    return drawn.choice(states[:3]), drawn.choice("fg"), drawn.choice(states), guards


def test_each_call_leading_out_of_a_refusal_is_named_and_no_other_is() -> None:
    """Drawn, the ways out are the calls that a monitor stepped on every call and result takes out
    of the state refusing one, the fewest steps short of admitting it, and through the refused tool
    only into a state that does. Several guards on one tool's result may cover a call and its
    result between them and none alone, which the policy's step keeps as possible, so such a draw
    is left out."""
    drawn, named = random.Random(1), Counter[bool]()
    for _ in range(1500):
        moves = [_drawn_move(drawn) for _ in range(drawn.randint(2, 6))]
        moves += [("s", tool, "bad", {}) for tool in "fg"]
        read = [tool for source, tool, _, guards in moves if source == "s" and "result" in guards]
        spec = {"name": "p", "initial": "s", "bad": ["bad"], "transitions": [*map(_move, moves)]}
        if drawn.random() < 0.4:
            spec["per"] = "o"
        monitor = Monitor(read_policy(reached_part(spec)))
        refused, tool = drawn.choice(_CALLS), drawn.choice("fg")
        if len(set(read)) < len(read) or not monitor.refuses("s", tool, frozenset(), refused):
            continue
        ways = monitor.ways_out(tool, arguments=refused)
        assert ways == _ways_tried(monitor, tool, refused), (spec, tool, refused)
        named.update(way.startswith(f"from s, {tool}") for way in ways)
    assert min(named[True], named[False]) > 50, named


def _ways_tried(monitor: Monitor, tool: str, refused: dict[str, Any]) -> list[str]:
    """Return the ways out of `s` found by stepping each call and result, one at a time."""
    policy, per = monitor.policy, monitor.policy.per

    def after(state: str, name: str, call: dict[str, Any], *answer: Any) -> str:
        taken = monitor.taken(state, name, call, frozenset(), *answer)
        return state if taken is None else taken.target

    states = {move.target for move in policy.transitions} - policy.bad
    admitting = {state for state in states if after(state, tool, refused) != "bad"}
    ways: dict[str, str] = {}
    for move in policy.transitions:
        again = move.tool == tool
        if move.source != "s" or move.target in {"s", "bad"}:
            continue
        if again and (move.target not in admitting or move.guard.is_valid(refused)):
            continue
        listed = {path[0] for path, _ in policy_module.listings(move.guard_schema) or ()}
        calls = [
            call
            for call in _CALLS
            if listed <= set(call)
            and move.guard.is_valid(call)
            and (not per or per not in refused or call.get(per, refused[per]) == refused[per])
        ]
        left = {after("s", move.tool, call) for call in calls}
        if move.result is not None:
            left = {
                after(after("s", move.tool, call), move.tool, call, answer)
                for call in calls
                for answer in _ANSWERS
                if move.result.is_valid(answer)
            }
        if move.target in left:
            ways[f"from s, {policy_module._called(move)} leads to {move.target}"] = move.target
    while not (named := [way for way, target in ways.items() if target in admitting]):
        short = {move.source for move in policy.transitions if move.target in admitting}
        if short <= admitting:
            break
        admitting |= short
    return named


def test_a_policy_s_refusal_carries_its_reason() -> None:
    """A state a call reaches, a result returns into or a lapse leads to is refused for the reason
    the author gives, ahead of the ways out, and one with none is refused as it was."""
    reason = "a person agrees to each walk"
    walked: _Moved = ("s", "walk", "bad", {})
    monitor = _refusing(walked, reason=reason)
    monitor.observe("walk", {})
    assert monitor.violations == [f"p: walk reached bad: {reason}"]
    monitor = _refusing(("s", "ask", "bad", {"result": {"const": "no"}}), reason=reason)
    monitor.observe("ask", {})
    monitor.returned("ask", {}, "no")
    assert monitor.violations == [f"p: ask returned into bad: {reason}"]
    monitor = _refusing(walked)
    monitor.observe("walk", {})
    assert monitor.violations == ["p: walk reached bad"]
    with pytest.raises(TypeError) as raised:
        _refusing(walked, reason=["a", "b"])
    assert str(raised.value) == "policy 'p': 'reason' is a text, not ['a', 'b']"


def test_a_step_asked_again_asks_valgebra_nothing_again() -> None:
    # Each state a call steps from asks its record of the same guards, so the answers are kept.
    checks = read_policy(
        {
            "name": "a check by eye",
            "initial": "unchecked",
            "bad": ["refused"],
            "transitions": [
                {
                    "from": "unchecked",
                    "tool": "check",
                    "arguments": {"properties": {"by": {"const": "eye"}}},
                    "to": "checked",
                },
                {"from": "unchecked", "tool": "check", "to": "refused"},
            ],
        }
    )
    record = compile_schema(
        {"type": "object", "properties": {"by": {"type": "string"}}, "required": ["by"]}
    )
    first = checks.step(frozenset({"unchecked"}), "check", record)
    kept = (inside, meet, policy_module._taken_after)
    misses = [answers.cache_info().misses for answers in kept]
    hits = policy_module._taken_after.cache_info().hits
    assert checks.step(frozenset({"unchecked"}), "check", record) == first
    assert [answers.cache_info().misses for answers in kept] == misses
    assert policy_module._taken_after.cache_info().hits > hits


@pytest.mark.left_open
def test_a_result_two_guards_split_alike_is_walked_in_two_cases() -> None:
    """Two policies guard a result by one set, whose emptiness valgebra leaves open: the second
    guard splits neither case again, each lying inside it or outside it, which valgebra
    decides."""
    measure = read_contract(
        {
            "name": "measure",
            "inputSchema": {"type": "object"},
            "outputSchema": {
                "type": "object",
                "properties": {"x": {"type": "number"}},
                "required": ["x"],
            },
        }
    )
    sparse = {"properties": {"x": SPARSE}}
    policies = [
        read_policy(
            {
                "name": f"sparse {n}",
                "initial": "s",
                "bad": [],
                "transitions": [{"from": "s", "tool": "measure", "result": sparse, "to": "s"}],
            }
        )
        for n in (1, 2)
    ]
    program = read_program("c1 = measure()\nreturn c1\n")
    checked = verify(program, {"measure": measure}, read_task("t", {}, True), policies=policies)
    assert sorted({link.where for link in checked.links}) == ["case:c1:0", "case:c1:1"]


@pytest.mark.left_open
def test_a_case_a_test_may_leave_a_value_is_walked_where_valgebra_leaves_it_open() -> None:
    """A result that is a multiple of 0.3 bars `start`, which takes no multiple of 0.6. Whether
    the case holds a value past the test for `start` is left open, and 0.3 is one: the branch is
    walked in that case, and the policy is refuted there."""

    def tool(name: str, takes: dict[str, Any], gives: dict[str, Any]) -> Contract:
        return read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
                "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
            }
        )

    thirds = {"type": "number", "multipleOf": 0.3}
    tools = {
        "measure": tool("measure", {}, {"x": {"type": "number"}}),
        "start": tool("start", {"x": {"type": "number", "not": {"multipleOf": 0.6}}}, {}),
    }
    policy = read_policy(
        {
            "name": "no start past a third",
            "initial": "s",
            "bad": ["started"],
            "transitions": [
                {
                    "from": "s",
                    "tool": "measure",
                    "result": {"properties": {"x": thirds}},
                    "to": "third",
                },
                {"from": "third", "tool": "start", "to": "started"},
            ],
        }
    )
    source = (
        "c1 = measure()\nif c1.x in start.x:\n    c2 = start(x=c1.x)\n    return c1\nreturn c1\n"
    )
    checked = verify(read_program(source), tools, read_task("t", {}, True), policies=[policy])
    held = {link.where: link.verdict for link in checked.links if link.claim.startswith("policy ")}
    assert held["case:c1:0.then"] == "refuted"


def test_a_monitor_built_at_a_snapshot_reads_no_clock() -> None:
    """The snapshot holds when each state held was entered, so a monitor built at one asks no
    time, though the policy's first state, which the run has left, has a lapse."""
    spec = {
        "name": "started in time",
        "initial": "waiting",
        "bad": ["late"],
        "transitions": [
            {"from": "waiting", "tool": "start", "to": "started"},
            {"from": "waiting", "after_s": 5, "to": "late"},
        ],
    }
    policy = read_policy(spec)
    monitor = Monitor(policy, clock=lambda: 1.0)
    monitor.observe("start", {}, frozenset())

    def unread() -> float:
        raise AssertionError

    assert Monitor.at(policy, monitor.snapshot(), unread).state == "started"


def test_a_wait_on_a_result_is_read_from_the_state_a_call_s_hint_sends_it_to() -> None:
    """A destructive walk sends the yes into a state that lapses before its result: the proof
    rests on the result arriving in time, named from the state the hint took it to."""
    spec = {
        "name": "sent in time",
        "initial": "idle",
        "bad": ["violated"],
        "transitions": [
            {"from": "idle", "tool": "confirm", "to": "yes"},
            {"from": "yes", "hint": "destructiveHint", "to": "sending"},
            {"from": "sending", "after_s": 30, "to": "late"},
            {"from": "sending", "tool": "walk", "result": {}, "to": "done"},
            {"from": "late", "tool": "walk", "result": {}, "to": "violated"},
        ],
    }
    checked = verify(
        read_program("c1 = confirm()\nc2 = walk()\nreturn c2\n"),
        {**ROBOT, "walk": DESTRUCTIVE_WALK},
        read_task("t", {}, True),
        policies=[read_policy(spec)],
    )
    (link,) = [link for link in checked.links if link.claim == "policy sent in time holds"]
    assert (link.verdict, link.assumed) == (
        "proven",
        (
            "the annotation hints policy sent in time reads",
            "the run reaches the result of walk within 30 s of entering sending",
        ),
    )


_READ = {"name": "p", "initial": "s", "bad": ["b"]}
_TOOLED = [{"from": "s", "tool": "t", "to": "b"}]


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (
            {**_READ, "transitions": _TOOLED, "oops": 1},
            (
                "policy 'p': 'oops' is no key it reads; it reads bad, initial, name, pending, "
                "per, reason, scope, transitions"
            ),
        ),
        (
            {**_READ, "transitions": [{**_TOOLED[0], "oops": 1}]},
            (
                "policy 'p', a transition from 's': 'oops' is no key it reads; it reads "
                "arguments, from, hint, result, to, tool"
            ),
        ),
        (
            {**_READ, "transitions": _TOOLED, "scope": "x"},
            "policy 'p': 'scope' is 'shared' or 'principal', not 'x'",
        ),
    ],
    ids=["a-policy-key", "a-transition-key", "scope"],
)
def test_a_policy_refused_names_itself_and_the_transition_refused(
    spec: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match="policy 'p'") as raised:
        read_policy(spec)
    assert str(raised.value) == message


#: Consent: a walk unasked is refused, and an answer is owed once asked.
_CONSENT_WALK = {"from": "unasked", "tool": "walk", "to": "refused"}
_OWD = {"from": "owd", "tool": "answer", "to": "unasked"}
_CONSENT = {
    "name": "consent",
    "initial": "unasked",
    "bad": ["refused"],
    "pending": ["owed"],
    "transitions": [
        {"from": "unasked", "tool": "ask", "to": "owed"},
        {"from": "owed", "tool": "answer", "to": "unasked"},
        {"from": "unasked", "tool": "walk", "to": "refused"},
    ],
}
_LOOP = [{"from": "a", "tool": "walk", "to": "b"}, {"from": "b", "tool": "walk", "to": "a"}]


@pytest.mark.parametrize(
    ("spec", "unreached"),
    [
        ({**_CONSENT, "bad": ["refusd"]}, "'refusd' ('refused'?)"),
        ({**_CONSENT, "pending": ["owd"]}, "'owd' ('owed'?)"),
        ({**_CONSENT, "bad": ["refused", "lost"]}, "'lost'"),
        (
            {**_CONSENT, "transitions": [*_CONSENT["transitions"][:1], _OWD, _CONSENT_WALK]},
            "'owd' ('owed'?)",
        ),
        (
            {**_CONSENT, "transitions": [*_CONSENT["transitions"], *_LOOP]},
            "'a', 'b'",
        ),
    ],
    ids=["a-bad-state", "a-pending-state", "one-near-none", "a-source", "a-loop-apart"],
)
def test_a_policy_naming_a_state_no_path_reaches_is_refused_beside_the_nearest_one(
    spec: dict[str, Any], unreached: str
) -> None:
    """A bad or pending state, or a transition's source, that no path of the transitions reaches
    from the initial state is no state a run enters: the reader names each, beside the state
    reached that it likely misspells, as a protocol is rejected as it is built (Sikaroudi 2026,
    Def. 1)."""
    with pytest.raises(ValueError, match="policy 'consent'") as refused:
        read_policy(spec)
    assert str(refused.value) == (
        f"policy 'consent': no path of its transitions from 'unasked' reaches {unreached}"
    )


def test_an_initial_state_no_transition_leaves_names_each_state_it_strands() -> None:
    with pytest.raises(ValueError, match="policy 'consent'") as refused:
        read_policy({**_CONSENT, "initial": "unaskd"})
    assert str(refused.value) == (
        "policy 'consent': no path of its transitions from 'unaskd' reaches 'owed', 'refused', "
        "'unasked' ('unaskd'?)"
    )


def test_a_state_a_lapse_alone_reaches_or_a_transition_no_record_meets_enters_is_read() -> None:
    """Reach reads every transition and lapse, whatever its guard: `refused` past a lapse, and
    past a guard no record meets, which `check` names, are read; and so is a state only a
    transition's target names, an end a run may stop in."""
    lapsed = [{"from": "owed", "after_s": 60, "to": "refused"}]
    never = [{"from": "unasked", "tool": "walk", "arguments": False, "to": "refused"}]
    ended = [{"from": "unasked", "tool": "leave", "to": "gone"}]
    for moves in (lapsed, never, ended):
        transitions = [*_CONSENT["transitions"][:2], *moves]
        if moves is ended:
            transitions.append(_CONSENT_WALK)
        policy = read_policy({**_CONSENT, "transitions": transitions})
        assert policy.bad == {"refused"}


def test_a_transition_names_its_tool_or_its_hint_and_reads_a_format_as_the_policy_is_read() -> None:
    hinted = {"from": "s", "hint": "destructiveHint", "to": "b"}
    read = read_policy({**_READ, "transitions": [*_TOOLED, hinted]})
    assert [(t.tool, t.hint) for t in read.transitions] == [("t", ""), ("", "destructiveHint")]
    mailed = {"properties": {"m": {"type": "string", "format": "email"}}}
    guarded = {**_READ, "transitions": [{**_TOOLED[0], "arguments": mailed, "result": mailed}]}
    for asserted, admitted in ((False, True), (True, False)):
        (transition,) = read_policy(guarded, assert_format=asserted).transitions
        assert transition.result is not None
        assert transition.guard.is_valid({"m": "x"}) is admitted
        assert transition.result.is_valid({"m": "x"}) is admitted
    (transition,) = read_policy(guarded).transitions
    assert transition.result is not None
    assert transition.guard.is_valid({"m": "x"})
    assert transition.result.is_valid({"m": "x"})


def test_a_policy_s_per_that_is_no_name_is_refused_naming_the_policy() -> None:
    with pytest.raises(TypeError) as raised:
        read_policy({**_READ, "transitions": _TOOLED, "per": 5})
    assert str(raised.value) == (
        "policy 'p': 'per' is an argument's name, a list of names, or null for none"
    )


def test_a_hint_no_tool_sets_is_refused_naming_the_policy_and_the_hint() -> None:
    hinted = read_policy({**_READ, "transitions": [{"from": "s", "hint": "fooHint", "to": "b"}]})
    with pytest.raises(ValueError, match="the hint 'fooHint' is none MCP names") as raised:
        check_policy(hinted, TOOLS)
    assert str(raised.value) == (
        "policy 'p': the hint 'fooHint' is none MCP names and no tool listed sets"
    )


def test_a_later_transition_reads_only_the_calls_every_earlier_one_leaves() -> None:
    """The first transition takes `x` = 1: of a call holding 1 or 2, the second, on 1 or 3,
    reads the 2 alone, which it never meets, so its target is not reached."""
    ordered = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": [],
            "transitions": [
                {
                    "from": "s",
                    "tool": "t",
                    "arguments": {"properties": {"x": {"const": 1}}},
                    "to": "a",
                },
                {
                    "from": "s",
                    "tool": "t",
                    "arguments": {"properties": {"x": {"enum": [1, 3]}}},
                    "to": "b",
                },
            ],
        }
    )
    record = compile_schema(
        {"type": "object", "properties": {"x": {"enum": [1, 2]}}, "required": ["x"]}
    )
    assert ordered.step(frozenset({"s"}), "t", record) == frozenset({"s", "a"})


@pytest.mark.parametrize(
    ("guards", "named"),
    [
        ({"result": {"properties": {"a": _of(b=[True])}}}, "t with a.b True"),
        ({"result": _of(a=[1, 2])}, "t with a in (1, 2)"),
        ({"result": _of(a=["yes"], b=[1, 2])}, "t with a 'yes' and b in (1, 2)"),
        ({"result": {"const": "yes"}}, "t, by its result,"),
        ({"result": {"minimum": 1}}, "t, by its result,"),
        ({"arguments": _of(a=["yes"])}, "t(a='yes')"),
        ({"arguments": _of(a=[1, 2], **{"from": [None]})}, 't(a in (1, 2), "from"=None)'),
        ({"arguments": _of(a=[1]), "result": _of(b=[2])}, "t(a=1) with b 2"),
        ({"arguments": {"properties": {"a": _of(b=[1])}}}, "t, by its arguments,"),
        ({"arguments": {"required": ["a"]}, "result": _of(b=[2])}, "t, by its arguments, with b 2"),
        ({"arguments": _of(a=[1]), "result": {"minimum": 1}}, "t(a=1), by its result,"),
        (
            {"arguments": {"required": ["a"]}, "result": {"minimum": 1}},
            "t, by its arguments and result,",
        ),
        ({"arguments": True, "result": _of(b=[2])}, "t with b 2"),
    ],
    ids=[
        "one-member-below-a-field",
        "members",
        "two-fields",
        "the-result",
        "no-listing",
        "an-argument",
        "a-name-python-does-not-spell",
        "both",
        "below-an-argument",
        "no-listing-of-an-argument",
        "no-listing-of-the-result",
        "neither",
        "every-record",
    ],
)
def test_a_way_out_names_what_a_transition_reads_as_a_program_writes_it(
    guards: dict[str, Any], named: str
) -> None:
    (transition,) = _refusing(("s", "t", "bad", guards)).policy.transitions
    assert policy_module._called(transition) == named


def test_a_chain_of_lapses_leading_back_past_where_it_began_is_refused() -> None:
    """From `a` the lapses run to `b`, `c` and `b` again: a circle that holds no state the
    chain began from, refused all the same."""
    spec = {
        "name": "p",
        "initial": "s",
        "bad": ["x"],
        "transitions": [
            {"from": "s", "tool": "t", "to": "a"},
            {"from": "a", "after_s": 1, "to": "b"},
            {"from": "b", "after_s": 1, "to": "c"},
            {"from": "c", "after_s": 1, "to": "b"},
        ],
    }
    with pytest.raises(ValueError, match="the lapses lead back") as raised:
        read_policy(spec)
    assert str(raised.value) == "policy 'p': the lapses lead back, a to b to c to b"


def _waiting(lapse_to: str, ask_to: str) -> Policy:
    """Return a policy refusing `act` while waiting, where a lapse and an ask lead on."""
    return read_policy(
        {
            "name": "p",
            "initial": "waiting",
            "bad": ["violated"],
            "transitions": [
                {"from": "waiting", "tool": "act", "to": "violated"},
                {"from": "waiting", "tool": "ask", "to": ask_to},
                {"from": "waiting", "after_s": 5, "to": lapse_to},
                {"from": "ready", "tool": "act", "to": "ready"},
                {"from": "cool", "tool": "act", "to": "violated"},
                {"from": "cool", "after_s": 9, "to": "ready"},
            ],
        }
    )


@pytest.mark.parametrize(
    ("lapse_to", "ask_to", "ways"),
    [
        ("ready", "cool", ["from waiting, 5 s lead to ready"]),
        ("cool", "ready", ["from waiting, ask leads to ready"]),
    ],
    ids=["the-lapse-admits-it", "the-ask-admits-it"],
)
def test_the_way_out_named_is_the_one_into_a_state_admitting_the_refused_call(
    lapse_to: str, ask_to: str, ways: list[str]
) -> None:
    """Of the lapse and the ask out of where the run waits, the one into a state that admits
    `act` is named alone; a lapse out of a state the run is not in is none."""
    assert Monitor(_waiting(lapse_to, ask_to), clock=lambda: 0.0).ways_out("act") == ways


@pytest.mark.parametrize(("x", "violated"), [(1, True), (2, False)])
def test_an_unread_result_reaches_only_the_states_its_call_s_guard_admits(
    x: int, *, violated: bool
) -> None:
    """A call to `t` on `x` = 1 may have returned a result stepping into `violated`; on 2 the
    guard on the call holds of no such transition, whatever the result was."""
    guarded = {"properties": {"x": {"const": 1}}}
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["violated"],
            "transitions": [
                {"from": "s", "tool": "t", "arguments": guarded, "to": "s"},
                {
                    "from": "s",
                    "tool": "t",
                    "arguments": guarded,
                    "result": {"properties": {"ok": {"const": False}}},
                    "to": "violated",
                },
            ],
        }
    )
    monitor = Monitor(policy, clock=lambda: 0.0)
    assert monitor.unread("t", {"x": x}, frozenset()) is violated
    assert monitor.violations == (["p: t may have returned into violated"] if violated else [])


def test_a_monitor_restored_from_a_snapshot_holds_it_and_reads_no_clock() -> None:
    """Past a lapse into `u`, which lapses too, a monitor made from the snapshot holds what the
    snapshot held, on the clock it is given, its entries timed by the snapshot alone."""
    now = [0.0]
    reads: list[float] = []

    def clock() -> float:
        reads.append(now[0])
        return now[0]

    lapsing = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["b"],
            "transitions": [
                {"from": "s", "tool": "t", "to": "b"},
                {"from": "s", "after_s": 5, "to": "u"},
                {"from": "u", "tool": "t", "to": "s"},
                {"from": "u", "after_s": 9, "to": "w"},
            ],
        }
    )
    monitor = Monitor(lapsing, clock=clock)
    now[0] = 6.0
    assert monitor.held() == frozenset({"u"})
    snapshot = monitor.snapshot()
    read = len(reads)
    restored = Monitor.at(lapsing, snapshot, clock)
    assert len(reads) == read
    assert restored.clock is clock
    assert restored.snapshot() == snapshot


def test_a_per_value_instance_is_named_by_its_value_s_keys_in_order() -> None:
    """One object written twice, its keys in two orders, is one instance: its second call is
    the violation, named by the object's JSON text, keys sorted."""
    once = read_policy(
        {
            "name": "once per object",
            "initial": "s",
            "bad": ["twice"],
            "per": "obj",
            "transitions": [
                {"from": "s", "tool": "t", "to": "once"},
                {"from": "once", "tool": "t", "to": "twice"},
            ],
        }
    )
    monitor = Monitor(once, clock=lambda: 0.0)
    assert not monitor.observe("t", {"obj": {"b": 2, "a": 1}}, frozenset())
    assert monitor.observe("t", {"obj": {"a": 1, "b": 2}}, frozenset())
    assert monitor.violations == ['once per object for obj {"a": 1, "b": 2}: t reached twice']


def test_a_per_value_instance_restored_from_a_snapshot_keeps_its_value() -> None:
    once = read_policy(
        {
            "name": "once per object",
            "initial": "s",
            "bad": ["twice"],
            "per": "obj",
            "transitions": [
                {"from": "s", "tool": "t", "to": "once"},
                {"from": "once", "tool": "t", "to": "twice"},
            ],
        }
    )
    monitor = Monitor(once, clock=lambda: 0.0)
    monitor.observe("t", {"obj": {"b": 2, "a": 1}}, frozenset())
    restored = Monitor.at(once, monitor.snapshot(), lambda: 0.0)
    assert restored.observe("t", {"obj": {"a": 1, "b": 2}}, frozenset())
    assert restored.violations == ['once per object for obj {"a": 1, "b": 2}: t reached twice']


#: A shipping refused while the order is unpaid, whatever it weighs, and over 30 kg once it is
#: paid; a canceled order ships nothing, and hands what it holds to a courier or waits a day.
SHIPPED_PAID = {
    "name": "ships once paid",
    "initial": "unpaid",
    "bad": ["violated"],
    "transitions": [
        {"from": "unpaid", "tool": "ship", "to": "violated"},
        {"from": "unpaid", "tool": "invoice", "to": "billed"},
        {"from": "unpaid", "tool": "cancel", "to": "canceled"},
        {"from": "billed", "tool": "ship", "to": "violated"},
        {"from": "billed", "after_s": 60, "to": "due"},
        {"from": "due", "tool": "ship", "to": "violated"},
        {"from": "due", "tool": "pay", "to": "paid"},
        {
            "from": "paid",
            "tool": "ship",
            "arguments": {"properties": {"kg": {"exclusiveMinimum": 30}}},
            "to": "violated",
        },
        {"from": "paid", "tool": "ship", "result": {"const": "lost"}, "to": "violated"},
        {"from": "canceled", "tool": "ship", "to": "violated"},
        {"from": "canceled", "tool": "hand_to_courier", "to": "collected"},
        {"from": "canceled", "after_s": 86400, "to": "archived"},
        {"from": "collected", "tool": "ship", "to": "violated"},
        {"from": "archived", "tool": "ship", "to": "violated"},
        {"from": "archived", "tool": "hand_to_courier", "to": "collected"},
    ],
}


@pytest.mark.parametrize(
    ("state", "arguments", "ways"),
    [
        ("unpaid", {"kg": 5}, ["from unpaid, invoice leads to billed"]),
        ("unpaid", None, ["from unpaid, invoice leads to billed"]),
        ("unpaid", {"kg": 50}, []),
        ("billed", {"kg": 5}, ["from billed, 60 s lead to due"]),
        ("due", {"kg": 5}, ["from due, pay leads to paid"]),
        ("due", None, ["from due, pay leads to paid"]),
        ("due", {"kg": 50}, []),
        ("canceled", {"kg": 5}, []),
        ("canceled", None, []),
        ("violated", {"kg": 5}, []),
    ],
    ids=[
        "two-steps-and-a-lapse-away",
        "its-arguments-not-known",
        "refused-in-every-state",
        "a-lapse-and-a-step-away",
        "a-step-away",
        "a-step-away-its-arguments-not-known",
        "refused-a-step-away",
        "canceled-for-good",
        "canceled-for-good-its-arguments-not-known",
        "in-a-bad-state",
    ],
)
def test_a_way_out_leads_on_to_where_the_refused_call_is_made(
    state: str, arguments: dict[str, Any] | None, ways: list[str]
) -> None:
    """A light parcel ships once its invoice is paid, so the invoice is a way out and the
    cancellation beside it none; a heavy one, and one whose order is canceled, ships from no
    state a call leads to, and no call is named. A shipping that may be lost is still made."""
    monitor = Monitor(read_policy(SHIPPED_PAID), state, clock=lambda: 0.0)
    assert monitor.ways_out("ship", arguments=arguments) == ways


def test_a_call_whose_first_transition_allows_it_is_refused_by_no_later_one() -> None:
    """`ready` takes a light `act` on and refuses any other, and the first transition met is the
    one taken: the ask is a way out for the light one and, where the weight is not known, for
    what may be one."""
    light = {"properties": {"kg": {"maximum": 30}}, "required": ["kg"]}
    policy = read_policy(
        {
            "name": "p",
            "initial": "waiting",
            "bad": ["violated"],
            "transitions": [
                {"from": "waiting", "tool": "act", "to": "violated"},
                {"from": "waiting", "tool": "ask", "to": "ready"},
                {"from": "ready", "tool": "act", "arguments": light, "to": "waiting"},
                {"from": "ready", "tool": "act", "to": "violated"},
            ],
        }
    )
    asked = ["from waiting, ask leads to ready"]
    found = [Monitor(policy).ways_out("act", arguments=of) for of in ({"kg": 5}, {"kg": 50}, None)]
    assert found == [asked, [], asked]


def _hinted(lapse_to: str, ask_to: str) -> Policy:
    """Return a policy refusing `act` while waiting, where `cool` refuses any destructive call."""
    return read_policy(
        {
            "name": "p",
            "initial": "waiting",
            "bad": ["violated"],
            "transitions": [
                {"from": "waiting", "tool": "act", "to": "violated"},
                {"from": "waiting", "tool": "ask", "to": ask_to},
                {"from": "waiting", "after_s": 5, "to": lapse_to},
                {"from": "ready", "tool": "act", "to": "ready"},
                {"from": "cool", "hint": "destructiveHint", "to": "violated"},
                {"from": "cool", "after_s": 9, "to": "ready"},
            ],
        }
    )


@pytest.mark.parametrize(
    ("lapse_to", "ask_to", "ways"),
    [
        ("cool", "ready", ["from waiting, ask leads to ready"]),
        ("ready", "cool", ["from waiting, 5 s lead to ready"]),
    ],
    ids=["the-lapse-into-a-hint-s-refusal", "the-ask-into-a-hint-s-refusal"],
)
def test_a_way_into_a_state_refusing_the_call_by_its_hint_is_not_named(
    lapse_to: str, ask_to: str, ways: list[str]
) -> None:
    """`act` is destructive, and `cool` refuses every destructive call: the way into `cool`
    admits no `act`, so the way into `ready` is named alone."""
    monitor = Monitor(_hinted(lapse_to, ask_to), clock=lambda: 0.0)
    assert monitor.ways_out("act", frozenset({"destructiveHint"})) == ways


def test_a_result_guard_is_read_past_only_those_whose_call_surely_matched() -> None:
    """The first transition's call guard may miss the record, so its result guard takes no
    result from the second, which reads the same one: either may be taken."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": [],
            "transitions": [
                {
                    "from": "s",
                    "tool": "t",
                    "arguments": {"properties": {"x": {"maximum": 5}}, "required": ["x"]},
                    "result": {"properties": {"ok": {"const": True}}, "required": ["ok"]},
                    "to": "a",
                },
                {
                    "from": "s",
                    "tool": "t",
                    "result": {"properties": {"ok": {"const": True}}, "required": ["ok"]},
                    "to": "b",
                },
            ],
        }
    )
    record = compile_schema(
        {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    )
    result = compile_schema(
        {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    )
    assert policy.step(frozenset({"s"}), "t", record, result=result) == {"s", "a", "b"}


def test_a_call_sent_under_a_policy_per_value_is_any_value_s_event() -> None:
    """Sent and not yet answered, a call of an instance's tool may be another value's event:
    its transition is taken possibly, the state kept beside the one it reaches."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": [],
            "per": "x",
            "transitions": [{"from": "s", "tool": "t", "to": "a"}],
        }
    )
    record = compile_schema(
        {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    )
    assert policy.sent(frozenset({"s"}), "t", record) == {"s", "a"}
    assert policy.answered(frozenset({"s"}), "t", record) == {"s"}
    on_answer = {"from": "s", "tool": "t", "result": {"type": "object"}, "to": "b"}
    answering = read_policy(
        {"name": "p", "initial": "s", "bad": [], "per": "x", "transitions": [on_answer]}
    )
    given = compile_schema({"type": "object"})
    assert answering.answered(frozenset({"s"}), "t", record, result=given) == {"s", "b"}


def test_a_lapse_into_a_bad_state_before_an_unread_result_is_flagged() -> None:
    """`s` lapses into `bad` five seconds after it is entered, and the call's result is not
    read ten seconds on: the lapse came due first, and the reading flags it."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["bad"],
            "transitions": [
                {"from": "s", "after_s": 5, "to": "bad"},
                {"from": "s", "tool": "t", "to": "s"},
            ],
        }
    )
    clock = [0.0]
    monitor = Monitor(policy, clock=lambda: clock[0])
    clock[0] = 10.0
    assert monitor.unread("t", {}, frozenset())
    assert (monitor.violations, monitor.held()) == (["p: a state lapsed into bad"], {"bad"})


def test_a_policy_with_a_lapse_steps_a_call_by_its_hint() -> None:
    """`s` lapses, so its states hold times, and a destructive call leaves it for `bad`."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["bad"],
            "transitions": [
                {"from": "s", "after_s": 5, "to": "idle"},
                {"from": "s", "hint": "destructiveHint", "to": "bad"},
            ],
        }
    )
    monitor = Monitor(policy, clock=lambda: 0.0)
    assert monitor.observe("t", {}, frozenset({"destructiveHint"}))
    assert (monitor.violations, monitor.held()) == (["p: t reached bad"], {"bad"})


def test_an_unread_result_steps_the_instance_of_the_value_its_call_carries() -> None:
    """The call carries `x` 1, so the instance of 1 is made and may hold `r`, the state its
    result may reach; the policy's own instance stays in `s`."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": [],
            "per": "x",
            "transitions": [{"from": "s", "tool": "t", "result": {"type": "object"}, "to": "r"}],
        }
    )
    monitor = Monitor(policy)
    assert not monitor.unread("t", {"x": 1}, frozenset())
    assert (monitor.held(), list(monitor.instances)) == ({"s", "r"}, [json_key(1)])


def test_a_lapse_beside_a_bad_state_held_already_flags_nothing_new() -> None:
    """The lost result may have reached `bad`, which is flagged once; `s` lapsing into `idle`
    later moves no state into a bad one the policy did not hold."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["bad"],
            "transitions": [
                {"from": "s", "after_s": 5, "to": "idle"},
                {"from": "s", "tool": "t", "result": {"type": "object"}, "to": "bad"},
            ],
        }
    )
    clock = [0.0]
    monitor = Monitor(policy, clock=lambda: clock[0])
    assert monitor.unread("t", {}, frozenset())
    clock[0] = 10.0
    assert monitor.held() == {"bad", "idle"}
    assert monitor.violations == ["p: t may have returned into bad"]


def test_each_state_held_lapses_past_one_another_s_lapse_reached_no_lapse_leaves() -> None:
    """The lost result may have reached `a` or `b`, each lapsing a second on into a state no
    lapse leaves: ten seconds on both have lapsed, whichever is read first."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": [],
            "transitions": [
                {
                    "from": "s",
                    "tool": "t",
                    "result": {"type": "object", "required": ["k"]},
                    "to": "b",
                },
                {"from": "s", "tool": "t", "result": {"type": "object"}, "to": "a"},
                {"from": "a", "after_s": 1, "to": "a_done"},
                {"from": "b", "after_s": 1, "to": "b_done"},
            ],
        }
    )
    clock = [0.0]
    monitor = Monitor(policy, clock=lambda: clock[0])
    monitor.unread("t", {}, frozenset())
    assert monitor.held() == {"s", "a", "b"}
    clock[0] = 10.0
    assert monitor.held() == {"s", "a_done", "b_done"}


def test_a_value_s_instance_starts_in_every_state_the_policy_may_hold() -> None:
    """A call carrying no value may have reached `r`, so the instance of 1, made at the next
    call, starts in `s` or `r`, and a call from `r` reaches `bad`."""
    policy = read_policy(
        {
            "name": "q",
            "initial": "s",
            "bad": ["bad"],
            "per": "x",
            "transitions": [
                {"from": "s", "tool": "u", "result": {"type": "object"}, "to": "r"},
                {"from": "r", "tool": "t", "to": "bad"},
            ],
        }
    )
    monitor = Monitor(policy)
    monitor.unread("u", {}, frozenset())
    assert monitor.held() == {"s", "r"}
    assert monitor.observe("t", {"x": 1}, frozenset())
    assert monitor.violations == ["q for x 1: t reached bad"]


def test_a_result_guard_an_earlier_one_leaves_nothing_to_is_never_taken() -> None:
    """`get` returns a multiple of 0.7, and the policy reads it twice: a multiple of 0.7 is
    fine, and, read after it, any number is a violation. The earlier guard takes every value,
    which valgebra proves though it leaves open whether anything lies outside it, so the later
    is never taken and the policy holds."""
    multiple = {"type": "number", "multipleOf": 0.7}
    get = read_contract(
        {
            "name": "get",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"v": multiple},
                "required": ["v"],
            },
            "annotations": {"readOnlyHint": True},
        }
    )
    twice = read_policy(
        {
            "name": "a reading is a multiple",
            "initial": "s0",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "s0",
                    "tool": "get",
                    "result": {"properties": {"v": multiple}},
                    "to": "ok",
                },
                {
                    "from": "s0",
                    "tool": "get",
                    "result": {"properties": {"v": {"type": "number"}}},
                    "to": "violated",
                },
            ],
        }
    )
    task = read_task("a v", {}, {"type": "number"})
    found = verify(read_program("c1 = get()\nreturn c1.v\n"), {"get": get}, task, policies=[twice])
    assert [(link.claim, link.verdict) for link in found.links] == [
        ("return c1.v <= goal", "proven"),
        ("policy a reading is a multiple holds", "proven"),
    ]


#: A policy held in a bad state and in one a call moves on, stepped on that call: its states as
#: JSON, run in this process and in a child under each hash seed.
STEPPED = """
import json
from valgebra_planning._valgebra import compile_schema
from valgebra_planning.policy import read_policy


def stepped():
    policy = read_policy(
        {
            "name": "a call moves on",
            "initial": "s0",
            "bad": ["violated"],
            "transitions": [
                {"from": "s0", "tool": "t", "to": "s1"},
                {"from": "s1", "tool": "u", "to": "violated"},
            ],
        }
    )
    states = policy.step(frozenset({"violated", "s0"}), "t", compile_schema(True))
    return json.dumps(sorted(states))
"""


def test_a_policy_s_step_does_not_depend_on_the_hash_seed() -> None:
    """The states a policy may be in are a set, iterated in an order the hash seed decides: a
    bad state is kept, and every other is stepped, so from `violated` and `s0` a call to `t`
    leaves `s1` and `violated` under every seed."""
    scope: dict[str, Any] = {}
    exec(STEPPED, scope)  # noqa: S102 - a fixed program, the one each child runs
    here = scope["stepped"]()
    assert json.loads(here) == ["s1", "violated"]
    for seed in range(6):
        child = subprocess.run(  # noqa: S603 - this interpreter, a fixed program
            [sys.executable, "-c", STEPPED + "\nprint(stepped())\n"],
            capture_output=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            check=True,
        )
        assert child.stdout.strip() == here, seed


#: An object grasped is held until a walk that falls drops it, each object apart: a result, an
#: unread result, a lapse or the run's end reaching two objects moves both.
_FALLING: dict[str, Any] = {
    "name": "nothing held falls",
    "initial": "free",
    "bad": ["dropped"],
    "pending": ["held"],
    "per": "object_id",
    "transitions": [
        {"from": "free", "tool": "grasp", "to": "held"},
        {
            "from": "held",
            "tool": "walk",
            "result": {"properties": {"status": {"const": "fell"}}},
            "to": "dropped",
        },
    ],
}


def _holding(spec: dict[str, Any] = _FALLING, clock: _Clock | None = None) -> Monitor:
    """Return a monitor holding the pen, then the cup, whose JSON text comes first."""
    monitor = (
        Monitor(read_policy(spec)) if clock is None else Monitor(read_policy(spec), clock=clock)
    )
    for name in ("pen", "cup"):
        assert not monitor.observe("grasp", {"object_id": name})
        assert not monitor.returned("grasp", {"object_id": name}, {"status": "ok"})
    return monitor


def _named_and_held(monitor: Monitor) -> tuple[str, list[frozenset[str]]]:
    """Return the violation a monitor recorded last, and the states of the pen and the cup."""
    return monitor.violations[-1], [
        monitor.instance_held({"object_id": name}) for name in ("pen", "cup")
    ]


def test_a_result_breaking_the_policy_for_two_values_moves_both_and_names_the_first() -> None:
    monitor = _holding()
    assert not monitor.observe("walk", {})
    assert monitor.returned("walk", {}, {"status": "fell"})
    assert _named_and_held(monitor) == (
        'nothing held falls for object_id "cup": walk returned into dropped',
        [frozenset({"dropped"}), frozenset({"dropped"})],
    )


def test_an_unread_result_breaking_the_policy_for_two_values_moves_both() -> None:
    monitor = _holding()
    assert not monitor.observe("walk", {})
    assert monitor.unread("walk", {}, frozenset())
    named, held = _named_and_held(monitor)
    assert named == 'nothing held falls for object_id "cup": walk may have returned into dropped'
    assert all("dropped" in states for states in held)


def test_a_lapse_breaking_the_policy_for_two_values_moves_both_and_names_the_first() -> None:
    lapsing = {
        **_FALLING,
        "transitions": [*_FALLING["transitions"], {"from": "held", "after_s": 10, "to": "dropped"}],
    }
    clock = _Clock()
    monitor = _holding(lapsing, clock)
    clock.now = 10
    assert monitor.observe("walk", {})
    assert _named_and_held(monitor) == (
        'nothing held falls for object_id "cup": a state lapsed into dropped',
        [frozenset({"dropped"}), frozenset({"dropped"})],
    )


def test_a_run_ending_with_two_values_owed_names_the_first() -> None:
    monitor = _holding()
    assert monitor.ended()
    assert monitor.violations == ['nothing held falls for object_id "cup": the run ended in held']


def _ruled(*steps: dict[str, Any], **rest: Any) -> Policy:
    spec = {"name": "scans", "initial": "ready", "bad": ["stuck"], "transitions": [*steps]}
    return read_policy(spec | rest)


def _found(*, found: bool | None = None, **fields: Any) -> dict[str, Any]:
    """Return a schema of results, `found` at the value given where one is."""
    held = {"found": {"type": "boolean"} if found is None else {"const": found}}
    return {"type": "object", "properties": held | fields, "required": ["found"]}


ANY_RECORD = compile_schema({"type": "object"})
FOUND, LOST = _found(found=True), _found(found=False)


def test_a_call_no_answer_is_read_of_may_take_each_step_reading_its_result() -> None:
    """Two results of one call are two steps, and neither stands in the other's way."""
    policy = _ruled(
        {"from": "ready", "tool": "scan", "result": FOUND, "to": "there"},
        {"from": "ready", "tool": "scan", "result": LOST, "to": "stuck"},
    )
    at = frozenset({"ready"})
    assert policy.step(at, "scan", ANY_RECORD) == {"ready", "there", "stuck"}
    # The set its answers lie in leaves out the one it never gives.
    always = compile_schema(FOUND)
    assert policy.step(at, "scan", ANY_RECORD, answers=always) == {"ready", "there"}


def test_a_step_an_earlier_one_takes_every_call_of_leads_nowhere() -> None:
    near = _found(found=True, near={"const": True})
    policy = _ruled(
        {"from": "ready", "tool": "scan", "result": FOUND, "to": "there"},
        {"from": "ready", "tool": "scan", "result": near, "to": "aside"},
        {"from": "ready", "tool": "scan", "result": LOST, "to": "aside"},
        {"from": "aside", "tool": "scan", "to": "stuck"},
    )
    # A scan that found nothing leads aside too, and it is no answer the second step reads.
    told = [policy.leads(step, None, None) for step in policy.transitions]
    assert told == [True, False, True, True]


def test_the_steps_that_keep_a_policy_read_the_hints_of_the_call_it_keeps() -> None:
    """A call to `scan`, which only reads, breaks the rule in `ready` by its hint alone."""
    hints = frozenset({"readOnlyHint"})
    policy = _ruled(
        {"from": "ready", "hint": "readOnlyHint", "to": "stuck"},
        {"from": "ready", "tool": "look", "to": "seen"},
        {"from": "ready", "tool": "wait", "to": "waited"},
        {"from": "waited", "hint": "readOnlyHint", "to": "stuck"},
    )
    at = frozenset({"ready"})
    ways = policy.kept(at, "scan", ANY_RECORD, hints)
    assert any("look" in way for way in ways)
    assert not any("wait" in way for way in ways)


def test_the_steps_that_keep_a_policy_read_the_answers_of_the_call_it_keeps() -> None:
    """From `seen` a scan breaks the rule by an answer it never gives, so `look` leads there."""
    policy = _ruled(
        {"from": "ready", "tool": "scan", "to": "stuck"},
        {"from": "ready", "tool": "look", "to": "seen"},
        {"from": "seen", "tool": "scan", "result": LOST, "to": "stuck"},
    )
    at, hints = frozenset({"ready"}), frozenset[str]()
    always = compile_schema(FOUND)
    assert any("look" in way for way in policy.kept(at, "scan", ANY_RECORD, hints, always))
    assert not any("look" in way for way in policy.kept(at, "scan", ANY_RECORD, hints))


@pytest.mark.parametrize("per", [None, ""])
def test_a_policy_that_names_no_argument_holds_one_instance(per: str | None) -> None:
    """An empty name is none, whatever a call carries under it."""
    steps = [
        {"from": "still", "tool": "walk", "to": "moving"},
        {"from": "moving", "tool": "walk", "to": "bad"},
    ]
    spec = {"name": "one walk", "initial": "still", "bad": ["bad"], "transitions": steps}
    monitor = Monitor(read_policy(spec | {"per": per}))
    assert [monitor.observe("walk", {"": place}) for place in ("a", "b")] == [False, True]


def test_a_step_by_a_hint_is_none_where_the_tool_s_own_comes_first() -> None:
    """Every scan takes the step naming it, so none takes the one a hint names after it."""
    hints = frozenset({"readOnlyHint"})
    west = {"type": "object", "properties": {"side": {"const": "west"}}, "required": ["side"]}
    policy = _ruled(
        {"from": "ready", "tool": "scan", "to": "stuck"},
        {"from": "ready", "hint": "readOnlyHint", "arguments": west, "to": "seen"},
    )
    assert policy.kept(frozenset({"ready"}), "scan", ANY_RECORD, hints) == []
    assert policy.kept(frozenset({"ready"}), "look", ANY_RECORD, hints) != []


@pytest.mark.parametrize("seconds", [None, 5.0])
def test_each_state_held_past_an_error_is_stepped_by_the_hints_of_a_call(
    seconds: float | None,
) -> None:
    """A scan that answered with an error may have moved the rule or not, and a look reads both."""
    steps = [
        {"from": "ready", "tool": "scan", "to": "scanned"},
        {"from": "scanned", "hint": "readOnlyHint", "to": "seen"},
        {"from": "ready", "hint": "readOnlyHint", "to": "stuck"},
    ]
    if seconds is not None:
        steps.append({"from": "seen", "after_s": seconds, "to": "ready"})
    now = [0.0]
    monitor = Monitor(_ruled(*steps), clock=lambda: now[0])
    assert not monitor.observe("scan", {})
    monitor.errored()
    assert monitor.held() == {"ready", "scanned"}
    assert monitor.observe("look", {}, frozenset({"readOnlyHint"}))
    assert monitor.held() == {"seen", "stuck"}
    # The first state is where the call the gate saw act left the one held first.
    assert monitor.state == "seen"


def test_a_call_refused_as_it_is_read_leaves_each_state_the_time_it_was_entered() -> None:
    """A yes lapses five seconds after it was given, whatever call was refused since."""
    now = [0.0]
    policy = _ruled(
        {"from": "ready", "tool": "approve", "to": "yes"},
        {"from": "yes", "tool": "scan", "to": "ready"},
        {"from": "yes", "after_s": 5, "to": "ready"},
        {"from": "ready", "tool": "scan", "to": "stuck"},
    )
    monitor = Monitor(policy, clock=lambda: now[0])
    assert not monitor.observe("approve", {})
    now[0] = 3.0
    assert not monitor.observe("scan", {})
    monitor.unmade()
    assert (monitor.state, monitor.held()) == ("yes", {"yes"})
    now[0] = 4.0
    assert monitor.held() == {"yes"}
    now[0] = 6.0
    assert monitor.held() == {"ready"}
