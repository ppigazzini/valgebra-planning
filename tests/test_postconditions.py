from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from reached_part import reached_part

from valgebra_planning.cli import main
from valgebra_planning.contracts import (
    Contract,
    Postcondition,
    Task,
    read_contract,
    read_postcondition,
    read_task,
)
from valgebra_planning.critic import read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.library import Library, read_library
from valgebra_planning.planner import plan
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import Block, Branch, render
from valgebra_planning.run import ToolError, blame, run
from valgebra_planning.vacuity import vacuities
from valgebra_planning.verify import Link, verify

OBJECT = {"type": "string", "pattern": "^obj_[0-9]+$"}
GRASPED = {"type": "string", "pattern": "^grs_[0-9]+$"}
REACH = {"type": "number", "minimum": 0.2, "maximum": 0.6}
SEEING = {"readOnlyHint": True}


def _spec(name: str, arguments: dict[str, Any], result: dict[str, Any], hints: Any) -> Any:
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
    return spec | ({"annotations": hints} if hints else {})


SPECS = [
    _spec("detect_object", {"name": {"type": "string"}}, {"object_id": OBJECT}, SEEING),
    _spec(
        "estimate_pose",
        {"object_id": OBJECT},
        {"distance": {"type": "number", "minimum": 0, "maximum": 20}},
        SEEING,
    ),
    _spec("walk_to", {"object_id": OBJECT}, {"arrived": {"type": "boolean"}}, None),
    _spec("say", {"text": {"type": "string"}}, {"said": {"type": "boolean"}}, None),
    _spec("point_at", {"object_id": OBJECT}, {"pointed": {"type": "boolean"}}, None),
    _spec("grasp", {"object_id": OBJECT, "distance": REACH}, {"grasp_id": GRASPED}, None),
]
# A root keyword the walk does not read argument by argument: the record is asked whole.
SPECS[-1]["inputSchema"]["minProperties"] = 2
TOOLS: dict[str, Contract] = {spec["name"]: read_contract(spec) for spec in SPECS}
ARRIVED = {
    "after": "walk_to",
    "when": {"properties": {"arrived": {"const": True}}, "required": ["arrived"]},
    "read": "estimate_pose",
    "with": {"object_id": "object_id"},
    "shows": {"properties": {"distance": REACH}, "required": ["distance"]},
}
POST = read_postcondition(ARRIVED, TOOLS)
NAMED = "the postcondition of walk_to on estimate_pose"
INPUTS = {
    "name": {"type": "string"},
    "names": {"type": "array", "items": {"type": "string"}},
    "objects": {
        "type": "array",
        "items": {"type": "object", "properties": {"object_id": OBJECT}, "required": ["object_id"]},
    },
}
TASK = read_task("pick", INPUTS, GRASPED)
CLAIM = "c3.distance <= grasp.distance"

DIRECT = (
    "c1 = detect_object(name=name)\n"
    "c2 = walk_to(object_id=c1.object_id)\n"
    "if c2.arrived == True:\n"
    "    c3 = estimate_pose(object_id=c1.object_id)\n"
    "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
    "    return c4.grasp_id\n"
    "stop(c2.arrived)\n"
)


ERRORED = (
    "c1 = detect_object(name=name)\n"
    "try:\n"
    "    c2 = walk_to(object_id=c1.object_id)\n"
    "except ToolError:\n"
    "    c3 = estimate_pose(object_id=c1.object_id)\n"
    "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
    "    return c4.grasp_id\n"
    "stop(c2.arrived)\n"
)
AGAIN = (
    "c1 = detect_object(name=name)\n"
    "c2 = walk_to(object_id=c1.object_id)\n"
    "if c2.arrived == True:\n"
    "    try:\n"
    "        c5 = walk_to(object_id=c1.object_id)\n"
    "    except ToolError:\n"
    "        c3 = estimate_pose(object_id=c1.object_id)\n"
    "        c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
    "        return c4.grasp_id\n"
    "    stop(c5.arrived)\n"
    "stop(c2.arrived)\n"
)
BETWEEN = DIRECT.replace(
    "    c3 = estimate_pose", "    c9 = detect_object(name=name)\n    c3 = estimate_pose"
)
LOOPED = (
    "c1 = detect_object(name=name)\n"
    "c2 = walk_to(object_id=c1.object_id)\n"
    "if c2.arrived == True:\n"
    "    for n in names:\n"
    "        c3 = estimate_pose(object_id=c1.object_id)\n"
    "        c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
    "    stop(c2.arrived)\n"
    "stop(c2.arrived)\n"
)


def _links(source: str, claim: str = CLAIM, *posts: Any) -> list[Any]:
    checked = verify(read_program(source), TOOLS, TASK, postconditions=posts)
    return [link for link in checked.links if link.claim == claim]


def test_a_read_after_the_call_returned_in_when_is_read_in_what_it_shows() -> None:
    (unread,) = _links(DIRECT)
    assert unread.verdict == "refuted"
    (shown,) = _links(DIRECT, CLAIM, POST)
    assert shown.verdict == "proven"
    assert NAMED in shown.assumed
    (record,) = _links(DIRECT, "the arguments of grasp <= its input schema", POST)
    assert record.verdict == "proven"
    assert NAMED in record.assumed


def test_a_read_only_call_between_the_call_and_the_read_leaves_it_covered() -> None:
    (link,) = _links(BETWEEN, CLAIM, POST)
    assert link.verdict == "proven"


def test_a_read_in_the_error_block_of_a_read_only_call_is_covered_as_after_it() -> None:
    """A read-only call that answered with an error acted on nothing: the read in its block
    still follows the walk the postcondition names."""
    source = DIRECT.replace(
        "    c3 = estimate_pose(object_id=c1.object_id)\n"
        "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
        "    return c4.grasp_id\n",
        "    try:\n"
        "        c9 = detect_object(name=name)\n"
        "    except ToolError:\n"
        "        c3 = estimate_pose(object_id=c1.object_id)\n"
        "        c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
        "        return c4.grasp_id\n"
        "    stop(c9.object_id)\n",
    )
    (link,) = _links(source, CLAIM, POST)
    assert (link.where, link.verdict) == ("then.error:detect_object", "proven")
    assert NAMED in link.assumed


def test_a_policy_splitting_the_read_s_result_keeps_the_postcondition_named() -> None:
    near = read_policy(
        {
            "name": "close or far",
            "initial": "seen",
            "bad": [],
            "transitions": [
                {
                    "from": "seen",
                    "tool": "estimate_pose",
                    "result": {"properties": {"distance": {"maximum": 0.3}}},
                    "to": "close",
                },
            ],
        }
    )
    checked = verify(read_program(DIRECT), TOOLS, TASK, policies=[near], postconditions=[POST])
    links = [link for link in checked.links if link.claim == CLAIM]
    assert len(links) == 2
    assert all(link.verdict == "proven" and NAMED in link.assumed for link in links)


KEY_TESTED = DIRECT.replace(
    "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n    return c4.grasp_id\n",
    '    if "distance" in c3:\n'
    "        c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
    "        return c4.grasp_id\n"
    "    stop(c3)\n",
)


def test_a_key_test_on_a_read_keeps_the_postcondition_it_was_narrowed_by() -> None:
    # The test narrows the read the postcondition met with what it shows, and every link over
    # either side still names the declaration the proof rests on.
    assert KEY_TESTED != DIRECT
    checked = verify(read_program(KEY_TESTED), TOOLS, TASK, postconditions=[POST])
    (link,) = (link for link in checked.links if link.claim == CLAIM)
    assert link.verdict == "proven"
    assert NAMED in link.assumed


def test_a_branch_the_read_s_shown_set_misses_is_no_path() -> None:
    tested = DIRECT.replace(
        "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n    return c4.grasp_id\n",
        "    if c3.distance in grasp.distance:\n"
        "        c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
        "        return c4.grasp_id\n"
        "    stop(c3.distance)\n",
    )
    gaps = {gap.ref for gap in verify(read_program(tested), TOOLS, TASK).gaps}
    assert gaps == {"c3.distance", "c2.arrived"}
    shown = verify(read_program(tested), TOOLS, TASK, postconditions=[POST])
    assert {gap.ref for gap in shown.gaps} == {"c2.arrived"}


@pytest.mark.parametrize(
    "source",
    [
        DIRECT.replace("if c2.arrived == True:\n    ", "")
        .replace("\n    ", "\n")
        .replace("stop(c2.arrived)\n", ""),
        DIRECT.replace("estimate_pose(object_id=c1.object_id)", 'estimate_pose(object_id="obj_9")'),
        DIRECT.replace("    c3 = estimate_pose", "    c9 = say(text=name)\n    c3 = estimate_pose"),
        DIRECT.replace(
            "    c3 = estimate_pose", "    c1 = detect_object(name=name)\n    c3 = estimate_pose"
        ),
        ERRORED,
        AGAIN,
        LOOPED,
    ],
    ids=[
        "when-unproven",
        "another-value",
        "another-call-that-may-act",
        "its-name-bound-again",
        "after-an-error",
        "after-an-error-of-a-second-walk",
        "in-a-loop-whose-body-acts",
    ],
)
def test_a_read_no_postcondition_covers_is_read_as_its_contract_says(source: str) -> None:
    links = _links(source, CLAIM, POST)
    assert links
    assert all(link.verdict == "refuted" for link in links)
    assert all(NAMED not in link.assumed for link in links)


def test_a_loop_item_bound_under_a_name_the_call_read_is_another_value() -> None:
    task = read_task("near", INPUTS, REACH)
    source = (
        "c1 = detect_object(name=name)\n"
        "c2 = walk_to(object_id=c1.object_id)\n"
        "if c2.arrived == True:\n"
        "    for c1 in objects:\n"
        "        c3 = estimate_pose(object_id=c1.object_id)\n"
        "        return c3.distance\n"
        "    stop(c2.arrived)\n"
        "stop(c2.arrived)\n"
    )
    plain = source.replace("for c1 in objects", "for o in objects")
    checked = verify(read_program(plain), TOOLS, task, postconditions=[POST])
    returned = [link for link in checked.links if link.claim == "return c3.distance <= goal"]
    assert [link.verdict for link in returned] == ["proven"]
    shadowed = verify(read_program(source), TOOLS, task, postconditions=[POST])
    returned = [link for link in shadowed.links if link.claim == "return c3.distance <= goal"]
    assert [link.verdict for link in returned] == ["refuted"]


def _tools(*, arrived: bool, distance: float, failing: int = 0) -> dict[str, Any]:
    """Return the tools, ``walk_to`` answering with an error from its ``failing``-th call on."""
    walks: list[int] = []

    def walk_to(**_: Any) -> Any:
        walks.append(1)
        if failing and len(walks) >= failing:
            message = "no answer"
            raise ToolError(message)
        return {"arrived": arrived}

    return {
        "detect_object": lambda **_: {"object_id": "obj_1"},
        "walk_to": walk_to,
        "estimate_pose": lambda **_: {"distance": distance},
        "say": lambda **_: {"said": True},
        "grasp": lambda **_: {"grasp_id": "grs_1"},
    }


def test_a_run_refuses_a_read_outside_what_a_postcondition_says_it_shows() -> None:
    inputs = {"name": "cup", "names": [], "objects": []}
    shown = run(
        read_program(DIRECT),
        TOOLS,
        TASK,
        inputs,
        _tools(arrived=True, distance=0.4),
        postconditions=[POST],
    )
    assert shown.ok
    assert shown.value == "grs_1"
    far = run(
        read_program(DIRECT),
        TOOLS,
        TASK,
        inputs,
        _tools(arrived=True, distance=5.0),
        postconditions=[POST],
    )
    assert far.why is not None
    assert (far.why.check, far.why.tool) == ("postcondition", "estimate_pose")
    assert far.refused is not None
    assert far.refused.startswith(f"estimate_pose returned a value outside {NAMED} (distance: ")
    assert blame(far, TOOLS, proven=True) == (
        "estimate_pose read a value a postcondition of the library excludes: its declaration"
    )
    unposted = run(read_program(DIRECT), TOOLS, TASK, inputs, _tools(arrived=True, distance=5.0))
    assert unposted.why is not None
    assert unposted.why.check == "arguments"


@pytest.mark.parametrize(
    ("source", "failing"),
    [
        (
            DIRECT.replace(
                "estimate_pose(object_id=c1.object_id)", 'estimate_pose(object_id="obj_9")'
            ),
            0,
        ),
        (
            DIRECT.replace(
                "    c3 = estimate_pose", "    c9 = say(text=name)\n    c3 = estimate_pose"
            ),
            0,
        ),
        (
            ERRORED,
            1,
        ),
        (AGAIN, 2),
    ],
    ids=["another-value", "another-call-that-may-act", "after-an-error", "after-a-second-walk"],
)
def test_a_run_holds_a_read_no_postcondition_covers_to_its_contract_alone(
    source: str, failing: int
) -> None:
    inputs = {"name": "cup", "names": [], "objects": []}
    tools = _tools(arrived=True, distance=5.0, failing=failing)
    ended = run(read_program(source), TOOLS, TASK, inputs, tools, postconditions=[POST])
    assert ended.why is not None
    assert (ended.why.check, ended.why.tool) == ("arguments", "grasp")


def test_a_run_reads_a_read_after_a_read_only_call_as_covered() -> None:
    inputs = {"name": "cup", "names": [], "objects": []}
    tools = _tools(arrived=True, distance=5.0)
    ended = run(read_program(BETWEEN), TOOLS, TASK, inputs, tools, postconditions=[POST])
    assert ended.why is not None
    assert (ended.why.check, ended.why.tool) == ("postcondition", "estimate_pose")


def test_a_run_reads_no_postcondition_where_the_call_returned_outside_when() -> None:
    inputs = {"name": "cup", "names": [], "objects": []}
    source = DIRECT.replace("if c2.arrived == True:", "if c2.arrived == False:")
    ended = run(
        read_program(source),
        TOOLS,
        TASK,
        inputs,
        _tools(arrived=False, distance=5.0),
        postconditions=[POST],
    )
    assert ended.why is not None
    assert (ended.why.check, ended.why.tool) == ("arguments", "grasp")


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"after": "fly"}, "'fly' is no tool listed"),
        ({"read": None}, "None is no tool listed"),
        ({"with": {}}, "'with' names each argument of estimate_pose"),
        ({"with": {"object": "object_id"}}, "'object' is no argument of estimate_pose"),
        ({"with": {"object_id": "target"}}, "'target' is no argument of walk_to"),
        ({"then": True}, "'then'"),
    ],
    ids=["after-no-tool", "read-no-tool", "with-empty", "with-mine", "with-theirs", "unread-key"],
)
def test_a_postcondition_naming_what_its_tools_lack_is_refused(
    change: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        read_postcondition(ARRIVED | change, TOOLS)


@pytest.mark.parametrize("key", ["when", "shows"])
def test_a_postcondition_whose_sets_are_no_schemas_is_refused(key: str) -> None:
    with pytest.raises(TypeError, match=f"{key!r} is a JSON Schema, not str"):
        read_postcondition(ARRIVED | {key: "always"}, TOOLS)


def test_a_postcondition_with_no_when_covers_every_result() -> None:
    spec = {key: value for key, value in ARRIVED.items() if key != "when"}
    untested = (
        DIRECT.replace("if c2.arrived == True:\n    ", "")
        .replace("\n    ", "\n")
        .replace("stop(c2.arrived)\n", "")
    )
    always = read_postcondition(spec, TOOLS)
    (link,) = _links(untested, CLAIM, always)
    assert link.verdict == "proven"
    pointed = untested.replace(
        "c3 = estimate_pose", "c9 = point_at(object_id=c1.object_id)\nc3 = estimate_pose"
    )
    (link,) = _links(pointed, CLAIM, always)
    assert link.verdict == "refuted"


def test_a_field_below_an_array_s_items_takes_any_value_whatever_shows_names() -> None:
    items = {"properties": {"seen": {"properties": {"[]": False}}}, "required": ["seen"]}
    post = read_postcondition(ARRIVED | {"shows": items}, TOOLS)
    assert post.field(("seen", "[]")).is_valid("obj_1")
    assert not post.field(("seen",)).is_valid({"[]": 1})


@pytest.mark.parametrize(
    ("dialect", "capped"),
    [({"$schema": "http://json-schema.org/draft-07/schema#"}, False), ({}, True)],
    ids=["draft-07", "2020-12"],
)
def test_a_field_is_read_from_the_document_shows_is_compiled_from(
    dialect: dict[str, str], *, capped: bool
) -> None:
    # The suite's draft-07 case "ref overrides any sibling keywords": a draft-07 `$ref` takes
    # its target alone, where a 2020-12 one applies beside its siblings (JSON Schema 2020-12
    # Core, §8.2.3.1).
    shows = {
        **dialect,
        "definitions": {"reffed": {"type": "array"}},
        "properties": {"foo": {"$ref": "#/definitions/reffed", "maxItems": 2}},
        "required": ["foo"],
    }
    post = read_postcondition({**ARRIVED, "shows": shows}, TOOLS)
    field = post.field(("foo",))
    for length in range(5):
        held = not capped or length <= 2
        assert post.shows.is_valid({"foo": list(range(length))}) == held, length
        assert field.is_valid(list(range(length))) == held, length


def test_a_postcondition_covering_nothing_or_narrowing_nothing_is_found() -> None:
    never = read_postcondition(
        ARRIVED | {"when": {"properties": {"arrived": {"const": "yes"}}, "required": ["arrived"]}},
        TOOLS,
    )
    impossible = read_postcondition(
        ARRIVED
        | {"shows": {"properties": {"distance": {"type": "string"}}, "required": ["distance"]}},
        TOOLS,
    )
    idle = read_postcondition(ARRIVED | {"shows": {"type": "object"}}, TOOLS)
    library = Library(TOOLS, (), postconditions=(never, impossible, idle, POST))
    found = {(finding.finding, finding.certainty) for finding in vacuities(library)}
    where = {finding.where for finding in vacuities(library)}
    assert ("its when meets no result of walk_to", "proven") in found
    assert ("its shows meets no result of estimate_pose", "proven") in found
    assert ("its shows holds every result of estimate_pose", "proven") in found
    assert where == {"postcondition of walk_to on estimate_pose"}
    assert len(found) == 3


def test_a_library_reads_its_postconditions_and_each_task_is_held_to_them(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": SPECS, "postconditions": [ARRIVED]}), encoding="utf-8"
    )
    task = {"name": "pick", "inputs": INPUTS, "goal": GRASPED}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    library = read_library(tmp_path)
    assert [post.name for post in library.postconditions] == [NAMED]
    assert library.problem("pick").postconditions == library.postconditions
    (tmp_path / "pick.py").write_text(DIRECT, encoding="utf-8")
    main(["critique", str(tmp_path), "--task", "pick", str(tmp_path / "pick.py")])
    out = capsys.readouterr().out
    assert f"assumed: {NAMED}" in out
    assert "refuted" not in out
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": SPECS, "postconditions": {}}), encoding="utf-8"
    )
    with pytest.raises(TypeError, match="'postconditions' is a list, not dict"):
        read_library(tmp_path)


PARCEL = {"type": "string", "pattern": "^pcl_[0-9]+$"}
LABEL = {"type": "string", "pattern": "^lbl_[0-9]+$"}
BOOKING_SPECS: list[dict[str, Any]] = [
    _spec("book", {"parcel_id": PARCEL}, {"label_id": LABEL}, {"destructiveHint": True}),
    _spec("note", {"parcel_id": PARCEL}, {"noted": {"type": "boolean"}}, None),
    _spec("check_address", {"parcel_id": PARCEL}, {"ok": {"type": "boolean"}}, SEEING),
    {
        "name": "find_booking",
        "inputSchema": {
            "type": "object",
            "properties": {"parcel_id": PARCEL},
            "required": ["parcel_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"label_id": LABEL},
            "additionalProperties": False,
        },
        "annotations": SEEING,
    },
]
BOOKING: dict[str, Contract] = {spec["name"]: read_contract(spec) for spec in BOOKING_SPECS}
BOOKED = {
    "after": "book",
    "when": "acted",
    "read": "find_booking",
    "with": {"parcel_id": "parcel_id"},
    "shows": {"required": ["label_id"]},
}
ACTED = read_postcondition(BOOKED, BOOKING)
SEND = read_task(
    "send",
    {"parcel_id": PARCEL, "names": {"type": "array", "items": {"type": "string"}}},
    LABEL,
)
RETRIED = "book is made again where find_booking shows it did not act"
REPEATED = "book may be retried"
CHECKED = (
    "try:\n"
    "    c1 = book(parcel_id=parcel_id)\n"
    "except ToolError:\n"
    "    c2 = find_booking(parcel_id=parcel_id)\n"
    '    if "label_id" in c2:\n'
    "        return c2.label_id\n"
    "    try:\n"
    "        c3 = book(parcel_id=parcel_id)\n"
    "    except ToolError:\n"
    "        stop(parcel_id)\n"
    "    return c3.label_id\n"
    "return c1.label_id\n"
)


def _retries(source: str, *posts: Any) -> list[tuple[str, str]]:
    checked = verify(read_program(source), BOOKING, SEND, errors=True, postconditions=posts)
    return [
        (link.claim, link.verdict) for link in checked.links if link.claim in {RETRIED, REPEATED}
    ]


def test_a_read_shows_a_call_did_not_act_past_a_loop_no_iteration_of_which_acted() -> None:
    """A note changes what the read reported, and a loop over no name writes none."""
    source = CHECKED.replace(
        "    try:\n        c3",
        "    for n in names:\n        c4 = note(parcel_id=parcel_id)\n    try:\n        c3",
    )
    step = {"from": "none", "tool": "note", "to": "noted"}
    noted = read_policy({"name": "noted", "initial": "none", "bad": [], "transitions": [step]})
    rules: dict[str, Any] = {"policies": [noted], "postconditions": [ACTED]}
    links = verify(read_program(source), BOOKING, SEND, errors=True, **rules).links
    assert [
        (link.where.rpartition(".")[2], link.claim, link.verdict)
        for link in links
        if link.claim in {RETRIED, REPEATED}
    ] == [("empty:n", RETRIED, "proven"), ("items:n", REPEATED, "refuted")]


def test_an_acted_postcondition_is_read_from_its_when() -> None:
    assert ACTED.acted
    assert not POST.acted
    assert ACTED.when.is_valid({"label_id": "lbl_1"})


def test_a_call_made_again_where_its_read_shows_it_did_not_act_is_no_retry() -> None:
    assert _retries(CHECKED) == [(REPEATED, "refuted")]
    assert _retries(CHECKED, ACTED) == [(RETRIED, "proven")]
    checked = verify(read_program(CHECKED), BOOKING, SEND, errors=True, postconditions=[ACTED])
    (link,) = [link for link in checked.links if link.claim == RETRIED]
    assert link.assumed == (
        "the postcondition of book on find_booking",
        "find_booking reads an effect of book at once",
    )
    assert all(link.verdict == "proven" for link in checked.links)


@pytest.mark.parametrize(
    "source",
    [
        (
            "try:\n"
            "    c1 = book(parcel_id=parcel_id)\n"
            "except ToolError:\n"
            "    try:\n"
            '        c6 = book(parcel_id="pcl_2")\n'
            "    except ToolError:\n"
            "        c2 = find_booking(parcel_id=parcel_id)\n"
            '        if "label_id" in c2:\n'
            "            return c2.label_id\n"
            "        try:\n"
            '            c3 = book(parcel_id="pcl_2")\n'
            "        except ToolError:\n"
            "            stop(parcel_id)\n"
            "        return c3.label_id\n"
            "    return c6.label_id\n"
            "return c1.label_id\n"
        ),
        CHECKED.replace(
            "    try:\n        c3",
            "    c2 = check_address(parcel_id=parcel_id)\n    try:\n        c3",
        ),
        CHECKED.replace(
            "    except ToolError:\n        stop(parcel_id)\n",
            "    except ToolError:\n        try:\n            c5 = book(parcel_id=parcel_id)\n"
            "        except ToolError:\n            stop(parcel_id)\n"
            "        return c5.label_id\n",
        ),
        CHECKED.replace('    if "label_id" in c2:\n        return c2.label_id\n', ""),
        CHECKED.replace('if "label_id" in c2:', 'if "label_id" not in c2:'),
        CHECKED.replace("find_booking(parcel_id=parcel_id)", 'find_booking(parcel_id="pcl_9")'),
        CHECKED.replace(
            "    try:\n        c3", "    c4 = note(parcel_id=parcel_id)\n    try:\n        c3"
        ),
        CHECKED.replace(
            "    try:\n        c3",
            "    c2 = find_booking(parcel_id=parcel_id)\n    try:\n        c3",
        ).replace('    if "label_id" in c2:\n        return c2.label_id\n', ""),
        CHECKED.replace(
            "    try:\n        c3 = book(parcel_id=parcel_id)\n    except ToolError:\n"
            "        stop(parcel_id)\n    return c3.label_id\n",
            "    for n in names:\n        try:\n            c3 = book(parcel_id=parcel_id)\n"
            "        except ToolError:\n            stop(parcel_id)\n    stop(parcel_id)\n",
        ),
        CHECKED.replace(
            "    try:\n        c3 = book(parcel_id=parcel_id)\n    except ToolError:\n"
            "        stop(parcel_id)\n    return c3.label_id\n",
            "    try:\n        c4 = note(parcel_id=parcel_id)\n    except ToolError:\n"
            "        try:\n            c3 = book(parcel_id=parcel_id)\n"
            "        except ToolError:\n            stop(parcel_id)\n"
            "        return c3.label_id\n    stop(parcel_id)\n",
        ),
        CHECKED.replace(
            "    try:\n        c3",
            "    for c2 in names:\n        c9 = check_address(parcel_id=parcel_id)\n"
            "    try:\n        c3",
        ),
    ],
    ids=[
        "a-read-of-another-call",
        "bound-again-by-another-read",
        "after-an-error-of-the-retry",
        "untested",
        "where-the-read-may-show-it",
        "another-value",
        "another-call-that-may-act",
        "its-name-bound-again",
        "in-a-loop-whose-body-acts",
        "in-the-error-block-of-a-call-that-may-act",
        "its-name-a-loop-s-item",
    ],
)
def test_a_call_made_again_where_no_read_shows_it_did_not_act_is_a_retry(source: str) -> None:
    claims = _retries(source, ACTED)
    assert claims[-1] == (REPEATED, "refuted")


def test_a_read_only_call_after_the_read_leaves_what_it_shows() -> None:
    source = CHECKED.replace(
        "    try:\n        c3", "    c7 = check_address(parcel_id=parcel_id)\n    try:\n        c3"
    )
    assert _retries(source, ACTED) == [(RETRIED, "proven")]


def test_a_loop_of_reads_a_rule_names_as_withdrawing_leaves_what_a_read_shows() -> None:
    """The reads make a rule's value stale, and none may act: the booking shown not made is not."""
    source = CHECKED.replace(
        "    try:\n        c3",
        "    for n in names:\n        c7 = check_address(parcel_id=parcel_id)\n"
        "    try:\n        c3",
    )
    sink = {"tool": "note", "argument": "parcel_id"}
    fresh = {"only": True, "fresh": ["check_address"]}
    rule = {"name": "read", "sources": ["find_booking"], "sink": sink, **fresh}
    checked = verify(
        read_program(source),
        BOOKING,
        SEND,
        errors=True,
        postconditions=[ACTED],
        flows=[read_flow(rule)],
    )
    made = [link for link in checked.links if link.claim in {RETRIED, REPEATED}]
    assert [(link.claim, link.verdict) for link in made] == [(RETRIED, "proven")]


def test_a_read_that_may_act_shows_nothing_of_the_call_before_it() -> None:
    # A note may hold no `noted`, so a run may take the side past the test, where the retry is.
    spec = _spec("note", {"parcel_id": PARCEL}, {"noted": {"type": "boolean"}}, None)
    spec["outputSchema"]["required"] = []
    tools = {**BOOKING, "note": read_contract(spec)}
    noting = read_postcondition(BOOKED | {"read": "note", "shows": {"required": ["noted"]}}, tools)
    source = CHECKED.replace(
        "c2 = find_booking(parcel_id=parcel_id)", "c2 = note(parcel_id=parcel_id)"
    ).replace(
        'if "label_id" in c2:\n        return c2.label_id',
        'if "noted" in c2:\n        stop(parcel_id)',
    )
    links = verify(read_program(source), tools, SEND, errors=True, postconditions=[noting]).links
    assert [link.verdict for link in links if link.claim == REPEATED] == ["refuted"]


def test_a_postcondition_on_a_call_that_returned_licenses_no_retry() -> None:
    returned = read_postcondition(BOOKED | {"when": True}, BOOKING)
    assert _retries(CHECKED, returned) == [(REPEATED, "refuted")]


def test_an_acted_postcondition_covers_no_read_after_a_call_that_returned() -> None:
    returned = (
        "c1 = book(parcel_id=parcel_id)\n"
        "c2 = find_booking(parcel_id=parcel_id)\n"
        "return c1.label_id\n"
    )
    read = returned.replace("return c1.label_id", "return c2.label_id")
    checked = verify(read_program(read), BOOKING, SEND, postconditions=[ACTED])
    assert all(ACTED.name not in link.assumed for link in checked.links)
    assert any(link.verdict != "proven" for link in checked.links)
    tools = {
        "book": lambda **_: {"label_id": "lbl_1"},
        "find_booking": lambda **_: {},
        "note": lambda **_: {"noted": True},
    }
    inputs = {"parcel_id": "pcl_1", "names": []}
    ended = run(read_program(returned), BOOKING, SEND, inputs, tools, postconditions=[ACTED])
    assert ended.ok


def _key_tests(block: Block) -> list[tuple[str, str, str]]:
    """Return the tool, the argument and the key of every key test ``block`` holds."""
    found: list[tuple[str, str, str]] = []
    for call in block.calls:
        if call.on_error is not None:
            found += _key_tests(call.on_error)
    end = block.end
    if isinstance(end, Branch):
        if end.key:
            found.append((end.tool, end.argument, end.key))
        found += _key_tests(end.then) + _key_tests(end.otherwise)
    return found


def test_the_planner_reads_the_effect_before_it_makes_a_call_again() -> None:
    # With no postcondition the read shows a booking that exists, and nothing says a booking
    # the read does not show was not made: the error block returns its label, and books no more.
    plain = plan(BOOKING, SEND, errors=True)
    assert plain.program is not None
    assert render(plain.program) == (
        "try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n        return c1.label_id\n    else:\n        stop(c1)\n'
        "return c1.label_id"
    )
    found = plan(BOOKING, SEND, errors=True, postconditions=[ACTED])
    assert found.program is not None
    text = render(found.program)
    assert '    c1 = retry(find_booking(parcel_id=parcel_id))\n    if "label_id" in c1:\n' in text
    assert "        return c1.label_id\n" in text
    assert "            c2 = book(parcel_id=parcel_id)\n" in text
    checked = verify(found.program, BOOKING, SEND, errors=True, postconditions=[ACTED])
    assert all(link.verdict == "proven" for link in checked.links)
    assert [gap.ref for gap in checked.gaps] == ["parcel_id"]
    # Each key test the plan writes reads a key alone, of no tool's argument.
    assert {(tool, argument) for tool, argument, _ in _key_tests(found.program)} == {("", "")}


@pytest.mark.parametrize(
    "change",
    [
        {"shows": {"properties": {"label_id": LABEL}, "required": ["label_id"]}},
        {"shows": {"required": ["label_id", "parcel_id"]}},
        {"read": "note", "shows": {"required": ["noted"]}},
        {"read": "check_address", "shows": {"required": ["ok"]}},
        {"when": True},
    ],
    ids=[
        "a-shows-the-language-tests-no-way",
        "two-keys",
        "a-read-that-may-act",
        "a-key-every-read-holds",
        "returned",
    ],
)
def test_the_planner_writes_no_block_a_postcondition_does_not_license(
    change: dict[str, Any],
) -> None:
    specs = json.loads(json.dumps(BOOKING_SPECS))
    del specs[1]["outputSchema"]["required"]
    tools = {spec["name"]: read_contract(spec) for spec in specs}
    post = read_postcondition(BOOKED | change, tools)
    found = plan(tools, SEND, errors=True, postconditions=[post])
    plain = plan(tools, SEND, errors=True)
    assert found.program is not None
    assert plain.program is not None
    assert render(found.program) == render(plain.program)


def test_the_planner_keeps_a_read_whose_result_meets_no_goal_for_its_block() -> None:
    status = _spec("booking_status", {"parcel_id": PARCEL}, {"booked": {"type": "boolean"}}, SEEING)
    del status["outputSchema"]["required"]
    # `find_booking` would show the label itself, a read stopping on less.
    tools = {**BOOKING, "booking_status": read_contract(status)}
    del tools["find_booking"]
    post = read_postcondition(
        BOOKED | {"read": "booking_status", "shows": {"required": ["booked"]}}, tools
    )
    found = plan(tools, SEND, errors=True, postconditions=[post])
    assert found.program is not None
    assert "booking_status(parcel_id=parcel_id)" in render(found.program)


@pytest.mark.parametrize(
    "output",
    [None, {"properties": {"label_id": LABEL}}, {"type": ["object", "null"]}],
    ids=["no-schema", "untyped", "nullable"],
)
def test_the_planner_verifies_no_effect_by_a_key_of_a_read_that_may_be_no_object(
    output: Any,
) -> None:
    # A key test of such a read is refuted, and with it the booking it would let be made again.
    spec = next(spec for spec in BOOKING_SPECS if spec["name"] == "find_booking")
    tools = {**BOOKING, "find_booking": read_contract({**spec, "outputSchema": output})}
    post = read_postcondition(BOOKED, tools)
    found = plan(tools, SEND, errors=True, postconditions=[post])
    assert found.program is not None
    assert render(found.program) == (
        "try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n    stop(parcel_id)\n"
        "return c1.label_id"
    )
    checked = verify(found.program, tools, SEND, errors=True, postconditions=[post])
    assert {link.verdict for link in checked.links} == {"proven"}


@pytest.mark.parametrize(
    ("acted", "label"),
    [(False, "lbl_2"), (True, "lbl_1")],
    ids=["no-effect-made-again", "effect-read-back"],
)
def test_a_planned_block_runs_once_more_only_where_the_read_shows_no_effect(
    *, acted: bool, label: str
) -> None:
    found = plan(BOOKING, SEND, errors=True, postconditions=[ACTED])
    assert found.program is not None
    world: dict[str, Any] = {"booked": [], "calls": 0}

    def book(**_: Any) -> Any:
        world["calls"] += 1
        if world["calls"] == 1:
            if acted:
                world["booked"].append("lbl_1")
            message = "no answer"
            raise ToolError(message)
        world["booked"].append(f"lbl_{world['calls']}")
        return {"label_id": world["booked"][-1]}

    def find_booking(**_: Any) -> Any:
        return {"label_id": world["booked"][0]} if world["booked"] else {}

    tools = {"book": book, "find_booking": find_booking, "note": lambda **_: {"noted": True}}
    inputs = {"parcel_id": "pcl_1", "names": []}
    ended = run(found.program, BOOKING, SEND, inputs, tools, postconditions=[ACTED])
    assert ended.ok
    assert ended.value == label
    assert len(world["booked"]) == 1


def test_the_planner_writes_no_stop_a_policy_s_obligation_is_open_at() -> None:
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
    found = plan(BOOKING, SEND, errors=True, policies=[noted], postconditions=[ACTED])
    # Each stop a block after `book` can write leaves the booking possibly unnoted, so no
    # program books: the one found reads a booking that exists, and stops where there is none,
    # its policy clear on every path.
    assert found.program is not None
    assert render(found.program) == (
        "c1 = retry(find_booking(parcel_id=parcel_id))\n"
        'if "label_id" in c1:\n    return c1.label_id\nelse:\n    stop(c1)'
    )
    # The read's test is searched weak, as a stop may end a side: within 40 expansions, 10 of them
    # toward an end past a booking.
    assert found.expanded == 39
    checked = verify(found.program, BOOKING, SEND, errors=True, policies=[noted])
    assert {link.verdict for link in checked.links if link.claim.startswith("policy")} == {"proven"}


@pytest.mark.parametrize(("refuses", "books"), [(False, True), (True, False)])
def test_a_block_s_read_settles_what_the_booking_owes_only_where_it_answers(
    *, refuses: bool, books: bool
) -> None:
    """A read that may fail for good leaves the obligation open past its error, where a path may
    not stop: no block reads it, and the plan looks for a booking first."""
    seen = read_policy(
        {
            "name": "a booking is looked at",
            "initial": "clear",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {"from": "clear", "tool": "book", "to": "owed"},
                {"from": "owed", "tool": "find_booking", "to": "clear"},
            ],
        }
    )
    (spec,) = (spec for spec in BOOKING_SPECS if spec["name"] == "find_booking")
    tools = {**BOOKING, "find_booking": read_contract(spec, refuses=refuses)}
    known: dict[str, Any] = {"errors": True, "policies": [seen], "postconditions": [ACTED]}
    found = plan(tools, SEND, **known)
    assert found.program is not None
    assert ("book(parcel_id" in render(found.program)) is books
    assert verify(found.program, tools, SEND, **known).verified


TRACKING = {"type": "string", "pattern": "^trk_[0-9]+$"}
#: The booking library and a tool shipping the label booked.
SHIPPING = {
    **BOOKING,
    "ship": read_contract(_spec("ship", {"label_id": LABEL}, {"tracking": TRACKING}, None)),
}


@pytest.mark.parametrize("per", [{}, {"per": "parcel_id"}], ids=["one-automaton", "per-parcel"])
def test_a_call_the_planner_makes_again_steps_each_policy_as_its_first_making_did(
    per: dict[str, str],
) -> None:
    # The read-back licenses booking again where the first booking did not act, and a policy
    # reads that booking as a second: a ship past it is the bad state, so the plan stops on
    # the booking's error, and its policy is proven on every path.
    twice = read_policy(
        {
            "name": "a parcel booked twice is not shipped",
            "initial": "none",
            "bad": ["shipped twice"],
            "transitions": [
                {"from": "none", "tool": "book", "to": "one"},
                {"from": "one", "tool": "book", "to": "two"},
                {"from": "two", "tool": "ship", "to": "shipped twice"},
            ],
        }
        | per
    )
    acted = read_postcondition(BOOKED, SHIPPING)
    task = read_task("ship", {"parcel_id": PARCEL}, TRACKING)
    unpoliced = plan(SHIPPING, task, errors=True, postconditions=[acted]).program
    assert unpoliced is not None
    assert render(unpoliced).count("book(parcel_id=parcel_id)") == 2
    found = plan(SHIPPING, task, errors=True, policies=[twice], postconditions=[acted])
    assert found.program is not None
    assert render(found.program) == (
        "try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n    stop(parcel_id)\n"
        "try:\n    c2 = ship(label_id=c1.label_id)\nexcept ToolError:\n    stop(c1.label_id)\n"
        "return c2.tracking"
    )
    checked = verify(
        found.program, SHIPPING, task, errors=True, policies=[twice], postconditions=[acted]
    )
    assert {link.verdict for link in checked.links if link.claim.startswith("policy")} == {"proven"}


def test_the_command_line_plans_a_library_s_block_and_proves_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": BOOKING_SPECS, "postconditions": [BOOKED]}), encoding="utf-8"
    )
    task = {"name": "send", "inputs": {"parcel_id": PARCEL}, "goal": LABEL, "errors": True}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    assert main(["plan", str(tmp_path), "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert 'if "label_id" in c1:' in row["program"]
    assert all(link["verdict"] == "proven" for link in row["links"])


def test_a_side_of_a_test_the_shown_read_misses_is_walked_on_no_path() -> None:
    tested = DIRECT.replace(
        "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n    return c4.grasp_id\n",
        "    if c3.distance in grasp.distance:\n"
        "        c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
        "        return c4.grasp_id\n"
        "    c5 = say(text=name)\n"
        "    stop(c3.distance)\n",
    )
    unshown = verify(read_program(tested), TOOLS, TASK).links
    assert "then.else" in {link.where for link in unshown}
    shown = verify(read_program(tested), TOOLS, TASK, postconditions=[POST]).links
    assert {link.where for link in shown} == {"", "then", "then.then"}


def test_a_stop_in_a_loop_the_shown_read_misses_leaves_what_follows_untested() -> None:
    """The pose shows a distance within reach, so no run stops on a distance of 10: what
    follows the loop runs under no test on the pose, and the run reads the loop's exits off a
    walk that reads the postcondition, as `verify` does. Read without it, a stop may end the
    run there, and the message after the loop runs under the test on the pose."""
    looped = DIRECT.replace(
        "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n    return c4.grasp_id\n",
        "    for n in names:\n"
        "        if c3.distance in (10,):\n"
        "            stop(c3.distance)\n"
        "    c5 = say(text=name)\n"
        "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
        "    return c4.grasp_id\n",
    )
    rule = read_flow(
        {
            "name": "posed",
            "sources": ["estimate_pose"],
            "sink": {"tool": "say", "argument": "text"},
            "implicit": True,
        }
    )
    claim = "flow posed: say runs under a test on estimate_pose"
    for posts, verdict, refused in ((), "refuted", claim), ((POST,), None, None):
        checked = verify(read_program(looped), TOOLS, TASK, flows=[rule], postconditions=posts)
        assert {link.claim: link.verdict for link in checked.links}.get(claim) == verdict
        inputs = {"name": "cup", "names": ["a"], "objects": []}
        tools = _tools(arrived=True, distance=0.4)
        ran = run(
            read_program(looped), TOOLS, TASK, inputs, tools, flows=[rule], postconditions=posts
        )
        assert (ran.refused, ran.value) == (refused, None if refused else "grs_1")


def test_a_shown_read_returned_whole_lies_in_its_contract_and_what_it_shows() -> None:
    """The read's whole result is its contract's set met with what the postcondition says it
    shows: a closed record whose distance is in reach, read from the name it was found by."""
    goal = {
        "type": "object",
        "properties": {"distance": REACH},
        "required": ["distance"],
        "additionalProperties": False,
    }
    task = read_task("measure", INPUTS, goal, reads=["name"])
    source = DIRECT.replace(
        "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n    return c4.grasp_id\n",
        "    return c3\n",
    )
    links = verify(read_program(source), TOOLS, task, postconditions=[POST]).links
    assert [(link.claim, link.verdict) for link in links if link.where == "then"][-2:] == [
        ("return c3 <= goal", "proven"),
        ("return c3 is read from name", "proven"),
    ]


def test_a_field_a_postcondition_shows_is_read_inside_its_contract_s_set_too() -> None:
    # The distance shown is a range of any type of value; the contract makes it a number.
    untyped = read_postcondition(
        ARRIVED | {"shows": {"properties": {"distance": {"minimum": 0.2, "maximum": 0.6}}}},
        TOOLS,
    )
    checked = verify(read_program(DIRECT), TOOLS, TASK, postconditions=[untyped])
    verdicts = {link.claim: link.verdict for link in checked.links}
    assert verdicts[CLAIM] == verdicts["the arguments of grasp <= its input schema"] == "proven"


#: A read whose distance its contract leaves out where the walk shows it.
LOCATE = read_contract(
    {
        "name": "locate",
        "inputSchema": {
            "type": "object",
            "properties": {"object_id": OBJECT},
            "required": ["object_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"label": {"type": "string"}, "distance": REACH},
            "required": ["label"],
            "additionalProperties": False,
        },
        "annotations": SEEING,
    }
)
SITED = {
    "after": "walk_to",
    "when": ARRIVED["when"],
    "read": "locate",
    "with": {"object_id": "object_id"},
    "shows": {"required": ["distance"]},
}


def test_a_read_a_postcondition_shows_is_the_value_its_call_returned_narrowed() -> None:
    """The read's whole result is narrowed: a key its contract leaves optional is present where
    the postcondition shows it, so a test for it has no other side; and it is still the call's
    own value, which a call reading a field of it was given."""
    tools = {**TOOLS, "locate": LOCATE}
    post = read_postcondition(SITED, tools)
    source = DIRECT.replace(
        "    c3 = estimate_pose(object_id=c1.object_id)\n"
        "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
        "    return c4.grasp_id\n",
        "    c3 = locate(object_id=c1.object_id)\n"
        '    if "distance" in c3:\n'
        "        c4 = say(text=c3.label)\n"
        "        return c4.said\n"
        "    c5 = say(text=name)\n"
        "    stop(c2.arrived)\n",
    )
    task = read_task("say", INPUTS, True, reads=["name"])
    unshown = verify(read_program(source), tools, task).links
    assert "then.else" in {link.where for link in unshown}
    links = verify(read_program(source), tools, task, postconditions=[post]).links
    assert {link.where for link in links} == {"", "then", "then.then"}
    assert ("then.then", "return c4.said is read from name", "proven") in [
        (link.where, link.claim, link.verdict) for link in links
    ]


def test_a_record_names_each_value_it_rests_on_and_each_postcondition() -> None:
    tools = {**TOOLS, "detect_object": read_contract(SPECS[0], closed_results=True)}
    (record,) = [
        link
        for link in verify(read_program(DIRECT), tools, TASK, postconditions=[POST]).links
        if link.claim == "the arguments of grasp <= its input schema"
    ]
    assert (record.verdict, record.assumed) == (
        "proven",
        ("the output of detect_object read closed", NAMED),
    )


def test_a_record_naming_a_literal_rests_on_the_postconditions_of_its_values_alone() -> None:
    source = DIRECT.replace("grasp(object_id=c1.object_id,", 'grasp(object_id="obj_1",')
    (record,) = _links(source, "the arguments of grasp <= its input schema", POST)
    assert (record.verdict, record.assumed) == ("proven", (NAMED,))


def test_a_retry_no_read_covers_is_refuted_with_no_witness() -> None:
    links = verify(read_program(CHECKED), BOOKING, SEND, errors=True).links
    assert [link for link in links if link.claim == REPEATED] == [
        Link("error:book.else", REPEATED, "refuted")
    ]


def test_a_call_made_again_on_a_literal_is_told_apart_by_every_other_argument() -> None:
    send = read_contract(
        {
            "name": "send",
            "inputSchema": {
                "type": "object",
                "properties": {"to": {"type": "string"}, "parcel_id": PARCEL},
                "required": ["to", "parcel_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"label_id": LABEL},
                "required": ["label_id"],
            },
        }
    )
    task = read_task("send", {"other": {"const": "pcl_2"}}, LABEL)
    source = (
        'try:\n    c1 = send(to="x", parcel_id="pcl_1")\nexcept ToolError:\n'
        '    c2 = send(to="x", parcel_id=other)\n    return c2.label_id\nreturn c1.label_id\n'
    )
    links = verify(read_program(source), {"send": send}, task).links
    assert [link for link in links if link.verdict != "proven"] == []


def test_each_postcondition_is_read_past_one_listed_before_it_that_does_not_apply() -> None:
    """A postcondition on a call that returned, listed first, covers no retry, and the one on
    its acting still does; one on the walk's acting, listed first, shows no read after the
    walk returned, and the one on its return still does."""
    returned = read_postcondition(BOOKED | {"when": True}, BOOKING)
    assert _retries(CHECKED, returned, ACTED) == [(RETRIED, "proven")]
    acted = read_postcondition(ARRIVED | {"when": "acted"}, TOOLS)
    (link,) = _links(DIRECT, CLAIM, acted, POST)
    assert (link.verdict, link.assumed) == ("proven", (NAMED,))


def test_the_planner_reads_the_effect_once_where_the_read_refuses_what_it_admits() -> None:
    """A read whose contract refuses some arguments it admits errs whatever happens, so it is
    made once, never retried, before the booking is made again, and its error is handled: no
    path the plan holds strong ends in it."""
    tools = {**BOOKING, "find_booking": replace(BOOKING["find_booking"], refuses=True)}
    found = plan(tools, SEND, errors=True, postconditions=[ACTED])
    assert found.program is not None
    text = render(found.program)
    read = (
        "    try:\n        c1 = find_booking(parcel_id=parcel_id)\n"
        "    except ToolError:\n        stop(parcel_id)\n"
    )
    assert read in text
    assert "            c2 = book(parcel_id=parcel_id)\n" in text
    assert "retry(" not in text
    checked = verify(found.program, tools, SEND, errors=True, postconditions=[ACTED])
    assert [gap.where for gap in checked.gaps] == [gap.where for gap in found.uncovered]
    assert "error:book.error:find_booking" in [gap.where for gap in checked.gaps]


def test_a_read_and_the_call_made_again_are_written_only_within_a_bound_they_fit() -> None:
    """The error block reading the effect and booking again takes four calls and tests on its
    longest path, the booking, the read, its key test and the booking made again: within two
    the block stops on the value the booking was given, within three it reads and stops where
    the read lacks the label, and within four it books again there."""
    within = {}
    for depth in (2, 3, 4):
        found = plan(BOOKING, SEND, errors=True, postconditions=[ACTED], depth=depth)
        assert found.program is not None
        within[depth] = render(found.program)
    booked, read = (
        "try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n",
        (
            "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
            '    if "label_id" in c1:\n        return c1.label_id\n    else:\n'
        ),
    )
    assert within[2] == booked + "    stop(parcel_id)\nreturn c1.label_id"
    assert within[3] == booked + read + "        stop(c1)\nreturn c1.label_id"
    assert within[4] == booked + read + (
        "        try:\n            c2 = book(parcel_id=parcel_id)\n        except ToolError:\n"
        "            stop(parcel_id)\n        return c2.label_id\nreturn c1.label_id"
    )


def test_a_postcondition_of_another_call_makes_no_call_again_after_a_read() -> None:
    """A read showing what `note` did says nothing of a booking: the booking's error block
    reads a label toward the goal, and never books again."""
    noted = read_postcondition({**BOOKED, "after": "note"}, BOOKING)
    found = plan(BOOKING, SEND, errors=True, postconditions=[noted], depth=4)
    assert found.program is not None
    assert render(found.program) == (
        "try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n        return c1.label_id\n    else:\n        stop(c1)\n'
        "return c1.label_id"
    )


def test_a_booking_made_again_takes_the_next_goal_on_its_error_within_the_bound_left() -> None:
    """Within five calls and tests, the booking, the read, its test and the booking made again
    leave one: where the second booking errs too, a check toward the next goal takes the stop's
    place."""
    task = read_task(
        "send, else check", {"parcel_id": PARCEL}, LABEL, fallbacks=[{"type": "boolean"}]
    )
    found = plan(BOOKING, task, errors=True, postconditions=[ACTED], depth=5)
    assert found.program is not None
    assert render(found.program) == (
        "try:\n"
        "    c1 = book(parcel_id=parcel_id)\n"
        "except ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "label_id" in c1:\n'
        "        return c1.label_id\n"
        "    else:\n"
        "        try:\n"
        "            c2 = book(parcel_id=parcel_id)\n"
        "        except ToolError:\n"
        "            c2 = retry(check_address(parcel_id=parcel_id))\n"
        "            return c2.ok\n"
        "        return c2.label_id\n"
        "return c1.label_id"
    )
    assert (found.strong, found.preferred, found.expanded) == (
        True,
        ("error:book.then", "error:book.else", ""),
        32,
    )


def test_a_read_showing_the_call_acted_holds_no_goal_and_takes_the_next_goal() -> None:
    """The read shows when the booking was made and no label: where it shows one was, the
    booking is not made again and no label is held, so a check toward the next goal takes the
    stop's place, as it does where the booking made again errs."""
    specs = json.loads(json.dumps(BOOKING_SPECS))
    specs[3]["outputSchema"]["properties"] = {"booked_at": {"type": "integer"}, "label_id": LABEL}
    tools = {spec["name"]: read_contract(spec) for spec in specs}
    acted = read_postcondition({**BOOKED, "shows": {"required": ["booked_at"]}}, tools)
    task = read_task(
        "send, else check", {"parcel_id": PARCEL}, LABEL, fallbacks=[{"type": "boolean"}]
    )
    found = plan(tools, task, errors=True, postconditions=[acted], depth=5)
    assert found.program is not None
    checking = "retry(check_address(parcel_id=parcel_id))"
    assert render(found.program) == (
        "try:\n"
        "    c1 = book(parcel_id=parcel_id)\n"
        "except ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "booked_at" in c1:\n'
        f"        c2 = {checking}\n"
        "        return c2.ok\n"
        "    else:\n"
        "        try:\n"
        "            c2 = book(parcel_id=parcel_id)\n"
        "        except ToolError:\n"
        f"            c2 = {checking}\n"
        "            return c2.ok\n"
        "        return c2.label_id\n"
        "return c1.label_id"
    )
    assert (found.strong, found.preferred, found.expanded) == (
        True,
        ("error:book.else", ""),
        36,
    )


@pytest.mark.parametrize(
    "change",
    [{"after": "note"}, {"read": "note", "shows": {"required": ["noted"]}}],
    ids=["of-another-call", "read-by-a-call-that-may-act"],
)
def test_a_postcondition_no_retry_reads_is_passed_over_for_one_that_does(
    change: dict[str, Any],
) -> None:
    """Listed first, a postcondition of another call, or one read by a call that may act, makes
    no read before the booking is made again: the one after it does."""
    first = read_postcondition({**BOOKED, **change}, BOOKING)
    alone = plan(BOOKING, SEND, errors=True, postconditions=[ACTED], depth=4)
    found = plan(BOOKING, SEND, errors=True, postconditions=[first, ACTED], depth=4)
    assert alone.program is not None
    assert found.program == alone.program
    assert "    c1 = retry(find_booking(parcel_id=parcel_id))\n" in render(found.program)


@pytest.mark.parametrize("first", [False, True], ids=["alone", "past-another-read-s"])
def test_a_field_a_read_does_not_declare_is_held_past_the_test_of_its_key(*, first: bool) -> None:
    """`find_booking` declares no `kept`, which may then hold any value, as `relabel` takes one:
    where the read shows it, the block calls `relabel` on what the read holds, past a
    postcondition another read is held to as well."""
    specs = json.loads(json.dumps(BOOKING_SPECS))
    del specs[3]["outputSchema"]["additionalProperties"]
    specs.append(_spec("relabel", {"x": {}}, {"label_id": LABEL}, None))
    tools = {spec["name"]: read_contract(spec) for spec in specs}
    acted = read_postcondition({**BOOKED, "shows": {"required": ["kept"]}}, tools)
    noted = read_postcondition({**BOOKED, "read": "note", "shows": {"required": ["noted"]}}, tools)
    sink = {"tool": "relabel", "argument": "x"}
    only = read_flow({"name": "o", "sources": ["find_booking"], "sink": sink, "only": True})
    task = read_task("send", {"parcel_id": PARCEL}, LABEL)
    listed = [noted, acted] if first else [acted]
    found = plan(tools, task, errors=True, postconditions=listed, flows=[only], depth=6)
    assert found.program is not None
    assert render(found.program) == (
        "try:\n"
        "    c1 = book(parcel_id=parcel_id)\n"
        "except ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "kept" in c1:\n'
        "        try:\n"
        "            c2 = relabel(x=c1)\n"
        "        except ToolError:\n"
        "            stop(c1)\n"
        "        return c2.label_id\n"
        "    else:\n"
        "        try:\n"
        "            c2 = book(parcel_id=parcel_id)\n"
        "        except ToolError:\n"
        "            stop(parcel_id)\n"
        "        return c2.label_id\n"
        "return c1.label_id"
    )


def test_a_read_is_held_to_its_own_postcondition_past_one_of_another_read() -> None:
    """Listed first, a postcondition read by `point_at` says nothing of the pose: the pose is
    read under its own, and the grasp proven on it."""
    pointed = read_postcondition(
        {**ARRIVED, "read": "point_at", "shows": {"required": ["pointed"]}}, TOOLS
    )
    links = verify(read_program(DIRECT), TOOLS, TASK, postconditions=[pointed, POST]).links
    assert [(link.verdict, link.assumed) for link in links if link.claim == CLAIM] == [
        ("proven", (NAMED,))
    ]


def test_a_read_is_held_to_the_postcondition_its_values_pair_past_one_they_do_not() -> None:
    """Two postconditions of the walk on the pose differ in their pairs: listed first, the one
    pairing the pose's object with the walk's side is not this read's, and the pose is read
    under the one pairing each argument with its own."""
    side = {"enum": ["left", "right"]}
    distance = {"type": "number", "minimum": 0, "maximum": 20}
    specs = [
        _spec("detect_object", {"name": {"type": "string"}}, {"object_id": OBJECT}, SEEING),
        _spec(
            "walk_to", {"object_id": OBJECT, "side": side}, {"arrived": {"type": "boolean"}}, None
        ),
        _spec("pose", {"object_id": OBJECT, "side": side}, {"distance": distance}, SEEING),
        _spec("grasp", {"object_id": OBJECT, "distance": REACH}, {"grasp_id": GRASPED}, None),
    ]
    tools = {spec["name"]: read_contract(spec) for spec in specs}
    base = {
        "after": "walk_to",
        "when": {"properties": {"arrived": {"const": True}}, "required": ["arrived"]},
        "read": "pose",
        "shows": {"properties": {"distance": REACH}, "required": ["distance"]},
    }
    paired = read_postcondition({**base, "with": {"object_id": "object_id", "side": "side"}}, tools)
    crossed = read_postcondition(
        {**base, "with": {"object_id": "side", "side": "object_id"}}, tools
    )
    task = read_task("pick", {"name": {"type": "string"}, "s": side}, GRASPED)
    source = (
        "c1 = detect_object(name=name)\nc2 = walk_to(object_id=c1.object_id, side=s)\n"
        "if c2.arrived == True:\n    c3 = pose(object_id=c1.object_id, side=s)\n"
        "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n    return c4.grasp_id\n"
        "stop(c2.arrived)\n"
    )
    links = verify(read_program(source), tools, task, postconditions=[crossed, paired]).links
    assert [(link.verdict, link.assumed) for link in links if link.claim == CLAIM] == [
        ("proven", ("the postcondition of walk_to on pose",))
    ]
    # Run, the pose is held to the postcondition pairing each argument with its own, past the
    # one whose pairs its values do not meet, and refused for a distance out of reach.
    answers = {
        "detect_object": lambda **_: {"object_id": "obj_1"},
        "walk_to": lambda **_: {"arrived": True},
        "pose": lambda **_: {"distance": 5.0},
        "grasp": lambda **_: {"grasp_id": "grs_1"},
    }
    inputs = {"name": "cup", "s": "left"}
    ran = run(read_program(source), tools, task, inputs, answers, postconditions=[crossed, paired])
    assert ran.refused == (
        "pose returned a value outside the postcondition of walk_to on pose (distance: maximum 0.6)"
    )


def test_a_read_that_may_answer_null_shows_no_call_did_not_act() -> None:
    """`find_booking` may answer null, which `shows`, a key a record requires, admits: the side
    lacking the label still holds a null that may show the booking acted, so booking again
    is a retry no read proves safe."""
    specs = json.loads(json.dumps(BOOKING_SPECS))
    specs[3]["outputSchema"]["type"] = ["object", "null"]
    tools = {spec["name"]: read_contract(spec) for spec in specs}
    acted = read_postcondition(BOOKED, tools)
    checked = verify(read_program(CHECKED), tools, SEND, errors=True, postconditions=[acted])
    assert [
        (link.claim, link.verdict) for link in checked.links if link.claim in {RETRIED, REPEATED}
    ] == [(REPEATED, "refuted")]


@pytest.mark.parametrize(
    "change",
    [
        {"read": "point_at", "shows": {"required": ["pointed"]}},
        {"when": {"properties": {"arrived": {"const": False}}, "required": ["arrived"]}},
    ],
    ids=["another-read", "a-walk-it-does-not-cover"],
)
def test_a_run_holds_a_read_to_its_postcondition_past_one_not_covering_it(
    change: dict[str, Any],
) -> None:
    """Listed first, a postcondition read by another call, or one of a walk that did not
    arrive, covers no pose here: the pose is held to the next, which refuses it by its key."""
    first = read_postcondition({**ARRIVED, **change}, TOOLS)
    inputs = {"name": "cup", "names": [], "objects": []}
    tools = _tools(arrived=True, distance=5.0)
    far = run(read_program(DIRECT), TOOLS, TASK, inputs, tools, postconditions=[first, POST])
    assert far.refused == f"estimate_pose returned a value outside {NAMED} (distance: maximum 0.6)"


def test_a_run_names_the_format_an_asserted_postcondition_finds_broken() -> None:
    """Read with formats asserted, the postcondition holds the label to an email, and the run
    names the format the label `plain` breaks."""
    place = {"type": "string", "pattern": "^obj_[0-9]+$"}
    taking = {"type": "object", "properties": {"object_id": place}, "required": ["object_id"]}

    def tool(name: str, result: dict[str, Any]) -> Contract:
        output = {"type": "object", "properties": result, "required": [*result]}
        return read_contract({"name": name, "inputSchema": taking, "outputSchema": output})

    tools = {
        "walk_to": tool("walk_to", {"arrived": {"type": "boolean"}}),
        "label": tool("label", {"label": {"type": "string"}}),
    }
    spec = {
        "after": "walk_to",
        "when": {"properties": {"arrived": {"const": True}}, "required": ["arrived"]},
        "read": "label",
        "with": {"object_id": "object_id"},
        "shows": {"properties": {"label": {"format": "email"}}, "required": ["label"]},
    }
    post = read_postcondition(spec, tools, assert_format=True)
    task = read_task("tag", {"object_id": place}, {"type": "string"})
    source = "c1 = walk_to(object_id=object_id)\nc2 = label(object_id=object_id)\nreturn c2.label\n"
    answers = {"walk_to": lambda **_: {"arrived": True}, "label": lambda **_: {"label": "plain"}}
    ran = run(
        read_program(source), tools, task, {"object_id": "obj_1"}, answers, postconditions=[post]
    )
    assert (
        ran.refused == "label returned a value outside the postcondition of walk_to on label "
        "(label: format email)"
    )


def test_a_read_only_call_s_error_leaves_the_walk_a_postcondition_covers() -> None:
    """Past the walk, a second detection answers with an error; read-only, it changed nothing,
    so the pose its block reads is still held to the walk's postcondition, and refused."""
    source = (
        "c1 = detect_object(name=name)\nc2 = walk_to(object_id=c1.object_id)\n"
        "if c2.arrived == True:\n"
        "    try:\n        c5 = detect_object(name=name)\n    except ToolError:\n"
        "        c3 = estimate_pose(object_id=c1.object_id)\n"
        "        c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n"
        "        return c4.grasp_id\n"
        "    stop(c5.object_id)\n"
        "stop(c2.arrived)\n"
    )
    seen: list[int] = []

    def detect(**_: Any) -> Any:
        seen.append(1)
        if len(seen) > 1:
            message = "no object"
            raise ToolError(message)
        return {"object_id": "obj_1"}

    tools = {**_tools(arrived=True, distance=5.0), "detect_object": detect}
    inputs = {"name": "cup", "names": [], "objects": []}
    ran = run(read_program(source), TOOLS, TASK, inputs, tools, postconditions=[POST])
    assert ran.refused == f"estimate_pose returned a value outside {NAMED} (distance: maximum 0.6)"


def test_a_run_holds_no_read_to_a_postcondition_pairing_a_value_the_walk_was_not_given() -> None:
    """The walk takes its side as an option and is not given one, so no read is paired with it
    at the side: the pose out of reach is held to nothing, and the grasp it fills returns."""
    side = {"enum": ["left", "right"]}
    walk = _spec(
        "walk_to", {"object_id": OBJECT, "side": side}, {"arrived": {"type": "boolean"}}, None
    )
    walk["inputSchema"]["required"] = ["object_id"]
    distance = {"type": "number", "minimum": 0, "maximum": 20}
    specs = [
        _spec("detect_object", {"name": {"type": "string"}}, {"object_id": OBJECT}, SEEING),
        walk,
        _spec("pose", {"object_id": OBJECT, "side": side}, {"distance": distance}, SEEING),
        _spec(
            "grasp",
            {"object_id": OBJECT, "distance": {"type": "number"}},
            {"grasp_id": GRASPED},
            None,
        ),
    ]
    tools = {spec["name"]: read_contract(spec) for spec in specs}
    paired = read_postcondition(
        {**ARRIVED, "read": "pose", "with": {"object_id": "object_id", "side": "side"}}, tools
    )
    task = read_task("pick", {"name": {"type": "string"}, "s": side}, GRASPED)
    source = (
        "c1 = detect_object(name=name)\nc2 = walk_to(object_id=c1.object_id)\n"
        "if c2.arrived == True:\n    c3 = pose(object_id=c1.object_id, side=s)\n"
        "    c4 = grasp(object_id=c1.object_id, distance=c3.distance)\n    return c4.grasp_id\n"
        "stop(c2.arrived)\n"
    )
    answers = {
        "detect_object": lambda **_: {"object_id": "obj_1"},
        "walk_to": lambda **_: {"arrived": True},
        "pose": lambda **_: {"distance": 5.0},
        "grasp": lambda **_: {"grasp_id": "grs_1"},
    }
    inputs = {"name": "cup", "s": "left"}
    ran = run(read_program(source), tools, task, inputs, answers, postconditions=[paired])
    assert ran.value == "grs_1"


#: Two bookings fail, each is read back, and the second is made again where its read lacks the
#: label: the walk asks of the second attempt the reads the path holds, both of them.
TWICE = (
    "try:\n    c1 = book(parcel_id=p)\nexcept ToolError:\n"
    "    try:\n        c2 = book(parcel_id=q)\n    except ToolError:\n"
    "        c3 = find_booking(parcel_id=p)\n        c4 = find_booking(parcel_id=q)\n"
    '        if "label_id" in c4:\n            return c4.label_id\n'
    "        else:\n            c5 = book(parcel_id=q)\n            return c5.label_id\n"
    "    return c2.label_id\n"
    "return c1.label_id\n"
)
#: The verification of `TWICE` over the bookings example, its links as JSON, run in this process
#: and in a child under each hash seed.
VERIFIED = """
import json
from valgebra_planning.contracts import read_contract, read_postcondition, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.verify import verify


def verified(path, source, parcels):
    with open(path, encoding="utf-8") as listed:
        spec = json.load(listed)
    tools = {tool["name"]: read_contract(tool) for tool in spec["tools"]}
    acted = read_postcondition(spec["postconditions"][0], tools)
    apart = parcels == "apart"
    inputs = {
        "p": {"type": "string", "pattern": "^pcl_1[0-9]*$" if apart else "^pcl_[0-9]+$"},
        "q": {"type": "string", "pattern": "^pcl_2[0-9]*$" if apart else "^pcl_[0-9]+$"},
    }
    task = read_task("book two", inputs, {"type": "string", "pattern": "^lbl_[0-9]+$"})
    found = verify(read_program(source), tools, task, errors=True, postconditions=[acted])
    return json.dumps(sorted([link.where, link.claim, link.verdict] for link in found.links))
"""
#: The child's program: `VERIFIED`, printing the links of the tools, source and parcels it is given.
SEEDED = VERIFIED + "\nimport sys\nprint(verified(*sys.argv[1:]))\n"


@pytest.mark.parametrize("parcels", ["apart", "alike"])
def test_a_verification_s_verdict_does_not_depend_on_the_hash_seed(parcels: str) -> None:
    """The bookings a path made and the reads it holds are sets, iterated in an order the hash
    seed decides: the walk asks each booking the call made again may repeat whether a read shows
    it did not act, so every seed reads the same links, the second booking made again where
    `find_booking` shows it did not act, and, where the two parcels may be one, the first
    booking, which no read clears, retried."""
    tools = str(Path(__file__).parent.parent / "examples" / "bookings" / "tools.json")
    scope: dict[str, Any] = {}
    exec(VERIFIED, scope)  # noqa: S102 - a fixed program, the one each child runs
    here = scope["verified"](tools, TWICE, parcels)
    retried = [
        "error:book.error:book.else",
        "book is made again where find_booking shows it did not act",
        "proven",
    ]
    unread = ["error:book.error:book.else", "book may be retried", "refuted"]
    assert retried in json.loads(here)
    assert (unread in json.loads(here)) == (parcels == "alike")
    for seed in range(6):
        child = subprocess.run(  # noqa: S603 - this interpreter, a fixed program
            [sys.executable, "-c", SEEDED, tools, TWICE, parcels],
            capture_output=True,
            encoding="utf-8",
            env={**os.environ, "PYTHONHASHSEED": str(seed)},
            check=True,
        )
        assert child.stdout.strip() == here, seed


def _reading(**changed: Any) -> dict[str, Contract]:
    """Return the booking tools with the input schema of `find_booking` changed."""
    specs = json.loads(json.dumps(BOOKING_SPECS))
    specs[3]["inputSchema"] |= changed
    return {spec["name"]: read_contract(spec) for spec in specs}


DETAIL = {"parcel_id": PARCEL, "detail": {"type": "string"}}
FEWER = {"type": "string", "pattern": "^pcl_[0-9]$"}


@pytest.mark.parametrize(
    "tools",
    [
        _reading(properties={"parcel_id": FEWER}),
        _reading(properties={"parcel_id": {"type": "string", "pattern": "^prc_"}}),
        _reading(properties=DETAIL, required=["parcel_id", "detail"]),
        _reading(properties=DETAIL, minProperties=2),
        _reading(properties={"detail": DETAIL["detail"], "parcel_id": FEWER}),
    ],
    ids=[
        "some-values-outside",
        "every-value-outside",
        "an-argument-unpaired",
        "a-record-refused",
        "some-values-outside-past-an-argument-left-out",
    ],
)
def test_the_planner_reads_no_effect_on_values_the_read_does_not_take(
    tools: dict[str, Contract],
) -> None:
    """A postcondition pairs the values of two calls and says nothing of their sets: where the
    read does not take the value booked, the block is written without it."""
    found = plan(tools, SEND, errors=True, postconditions=[ACTED], depth=4)
    assert found.program is not None
    assert found.program == plan(tools, SEND, errors=True, depth=4).program
    assert verify(found.program, tools, SEND, errors=True, postconditions=[ACTED]).verified


READS = ("find_booking", "check_address")


def _owing(moves: list[tuple[str, str, str]]) -> Policy:
    """Return the policy that a booking is read back, stepping by ``moves``."""
    steps = [{"from": a, "tool": tool, "to": b} for a, tool, b in moves]
    policy = {"name": "a booking is read back", "initial": "clear", "bad": ["late"]}
    return read_policy(reached_part({**policy, "pending": ["owed"], "transitions": steps}))


def test_a_read_whose_error_leaves_an_obligation_open_is_followed_by_one_that_settles_it() -> None:
    """A read settles what the booking owes, and `find_booking` may refuse, its error leaving the
    booking unsettled, where no path may end: the address is checked before the stop."""
    moves = [("clear", "book", "owed")]
    moves += [(held, read, "read") for held in ("clear", "owed") for read in READS]
    tools = {**BOOKING, "find_booking": replace(BOOKING["find_booking"], refuses=True)}
    known: dict[str, Any] = {"errors": True, "postconditions": [ACTED]}
    known["policies"] = [_owing(moves)]
    found = plan(tools, SEND, **known)
    assert found.program is not None
    assert render(found.program).startswith(
        "try:\n"
        "    c1 = book(parcel_id=parcel_id)\n"
        "except ToolError:\n"
        "    try:\n"
        "        c1 = find_booking(parcel_id=parcel_id)\n"
        "    except ToolError:\n"
        "        c1 = retry(check_address(parcel_id=parcel_id))\n"
        "        stop(parcel_id)\n"
    )
    assert verify(found.program, tools, SEND, **known).verified
    # A read that may not follow another is made once, as a call made again is a second one, and
    # again only where a key makes the two one.
    tools["find_label"] = replace(BOOKING["find_booking"], name="find_label")
    moves += [("clear", "find_label", "read"), ("owed", "find_label", "read")]
    moves.append(("read", "find_label", "late"))
    again = read_postcondition({**BOOKED, "read": "find_label"}, tools)
    known = {"errors": True, "policies": [_owing(moves)], "postconditions": [again]}
    once = "    try:\n        c1 = find_label(parcel_id=parcel_id)\n"
    keyed = "    c1 = retry(find_label(parcel_id=parcel_id))\n"
    for key, read in (("", once), ("parcel_id", keyed)):
        tools["find_label"] = replace(tools["find_label"], idempotency_key=key)
        found = plan(tools, SEND, **known)
        assert found.program is not None
        assert render(found.program).startswith(
            f"try:\n    c1 = book(parcel_id=parcel_id)\nexcept ToolError:\n{read}"
        )
        assert verify(found.program, tools, SEND, **known).verified


@pytest.mark.parametrize(
    ("desks", "stops"),
    [
        (1, []),
        (2, ["error:book.else.error:book"]),
        (3, ["error:book.then", "error:book.else.error:book"]),
        (4, ["error:book.error:find_booking", "error:book.then", "error:book.else.error:book"]),
    ],
    ids=["within-each", "past-the-second-booking", "past-the-test", "past-the-read"],
)
def test_each_path_of_the_block_takes_the_next_goal_within_the_steps_it_leaves(
    desks: int, stops: list[str]
) -> None:
    """Within five calls and tests, the booking and its read leave three where the read errs, the
    test of the read's key two, and the booking made again one: the next goal, past a chain of one
    to four calls, takes a stop's place only where the chain fits."""
    specs = json.loads(json.dumps(BOOKING_SPECS[:1] + BOOKING_SPECS[3:]))
    specs[1]["outputSchema"]["properties"] = {"booked_at": {"type": "integer"}}
    names = [{"type": "string", "pattern": f"^d{at}_"} for at in range(desks)]
    chain = [
        _spec(f"desk_{at}", {"of": taken}, {"desk": given}, SEEING)
        for at, (taken, given) in enumerate(zip([PARCEL, *names], names, strict=False))
    ]
    tools = {spec["name"]: read_contract(spec) for spec in (*specs, *chain)}
    tools["find_booking"] = replace(tools["find_booking"], refuses=True)
    acting = read_postcondition({**BOOKED, "shows": {"required": ["booked_at"]}}, tools)
    task = read_task("send", {"parcel_id": PARCEL}, LABEL, fallbacks=[names[-1]])
    found = plan(tools, task, errors=True, postconditions=[acting], depth=5)
    assert found.program is not None
    assert "c2 = book(" in render(found.program)
    assert [gap.where for gap in found.uncovered] == stops


@pytest.mark.parametrize(
    ("fixed", "paired", "read"),
    [
        ({"book": {"by": "desk"}, "find_booking": {"by": "desk"}}, ["by", "parcel_id"], True),
        ({"book": {"by": "desk"}, "find_booking": {"by": "desk"}}, ["by"], True),
        ({"book": {"by": "desk"}, "find_booking": {"by": "web"}}, ["by", "parcel_id"], False),
        ({"find_booking": {"by": "desk"}}, ["by", "parcel_id"], False),
        ({"book": {"by": "desk"}, "find_booking": {"by": "desk"}}, ["parcel_id"], False),
        ({"book": {"by": "desk"}}, ["parcel_id"], True),
    ],
    ids=[
        "the-constant-booked-with",
        "the-constant-alone",
        "another-constant",
        "a-value-that-may-differ",
        "a-constant-the-read-is-not-passed",
        "an-argument-left-out",
    ],
)
def test_the_planner_reads_the_effect_on_the_constant_the_task_fixes_for_the_read(
    fixed: dict[str, dict[str, str]], paired: list[str], *, read: bool
) -> None:
    """The block passes the read what the booking was given, so where the task fixes that
    argument to another value, or to one the booking's may differ from, no block is written."""
    by = {"enum": ["desk", "web"]}
    specs = json.loads(json.dumps(BOOKING_SPECS))
    for at in (0, 3):
        specs[at]["inputSchema"]["properties"] = {"by": by, "parcel_id": PARCEL}
        specs[at]["inputSchema"]["required"] = ["by", "parcel_id"] if at == 0 else []
    specs[3]["outputSchema"]["properties"] = {"booked_at": {"type": "integer"}}
    tools = {spec["name"]: read_contract(spec) for spec in specs}
    reading = {"with": {name: name for name in paired}, "shows": {"required": ["booked_at"]}}
    acted = read_postcondition({**BOOKED, **reading}, tools)
    task = read_task("send", {"parcel_id": PARCEL, "by": by}, LABEL, constants=fixed)
    found = plan(tools, task, errors=True, postconditions=[acted], depth=4)
    assert found.program is not None
    text = render(found.program)
    again = "            c2 = book(by='desk', parcel_id=parcel_id)\n"
    assert (again in text) is read
    assert text.count("book(by=") == 1 + read
    # Where the read shows the booking acted, as where it is made again, a stop names a value
    # the program holds and no constant.
    assert "stop('desk')" not in text
    assert verify(found.program, tools, task, errors=True, postconditions=[acted]).verified


def test_the_planner_makes_no_call_again_where_the_read_shows_it_acted() -> None:
    """The read shows when the booking was made and no label: on that side nothing reaches the
    goal but a booking made again, a retry, so it stops, and on the other side it is made again.
    The test of the key stays, since the booking made again is no retry under it alone."""
    specs = json.loads(json.dumps(BOOKING_SPECS))
    specs[3]["outputSchema"]["properties"] = {"booked_at": {"type": "integer"}}
    tools = {spec["name"]: read_contract(spec) for spec in specs}
    acted = read_postcondition({**BOOKED, "shows": {"required": ["booked_at"]}}, tools)
    found = plan(tools, SEND, errors=True, postconditions=[acted], depth=5)
    assert found.program is not None
    assert render(found.program) == (
        "try:\n"
        "    c1 = book(parcel_id=parcel_id)\n"
        "except ToolError:\n"
        "    c1 = retry(find_booking(parcel_id=parcel_id))\n"
        '    if "booked_at" in c1:\n'
        "        stop(parcel_id)\n"
        "    else:\n"
        "        try:\n"
        "            c2 = book(parcel_id=parcel_id)\n"
        "        except ToolError:\n"
        "            stop(parcel_id)\n"
        "        return c2.label_id\n"
        "return c1.label_id"
    )
    checked = verify(found.program, tools, SEND, errors=True, postconditions=[acted])
    assert {link.verdict for link in checked.links} == {"proven"}


@pytest.mark.parametrize(
    ("rule", "calls"),
    [
        ({"sources": ["parcel_id"], "sink": ("find_booking", "parcel_id")}, 1),
        ({"sources": ["find_parcel"], "sink": ("book", "parcel_id"), "fresh": True}, 1),
        ({"sources": ["find_booking"], "sink": ("book", "parcel_id"), "implicit": True}, 1),
        ({"sources": ["note"], "sink": ("book", "parcel_id"), "implicit": True}, 2),
    ],
    ids=["the-read", "a-stale-value-booked-again", "a-booking-under-the-read-s-key", "neither"],
)
def test_the_block_s_read_and_its_booking_are_held_to_each_flow_rule(
    rule: dict[str, Any], calls: int
) -> None:
    """A rule may refuse the read the value booked, refuse the booking made again a value read
    before the first, which may have acted, or refuse it under the test of the read's key."""
    tool, argument = rule["sink"]
    fresh = {"only": True, "fresh": True} if "fresh" in rule else {}
    sink = {"tool": tool, "argument": argument}
    flow = read_flow({**rule, "name": "r", "sink": sink, **fresh})
    parcel = _spec("find_parcel", {"order": {"type": "integer"}}, {"parcel_id": PARCEL}, SEEING)
    tools = {**BOOKING, "find_parcel": read_contract(parcel)}
    held = {"order": {"type": "integer"}} if fresh else {"parcel_id": PARCEL}
    task = read_task("send", held, LABEL)
    known: dict[str, Any] = {"errors": True, "flows": [flow], "postconditions": [ACTED]}
    found = plan(tools, task, depth=6, **known)
    assert found.program is not None
    assert render(found.program).count("book(") == calls
    assert verify(found.program, tools, task, **known).verified


def _drawn_effects(
    rng: random.Random,
) -> tuple[dict[str, Contract], Postcondition, Task, dict[str, Any]]:
    """Return tools drawn over a few sets, one's effect read by another, a task, and its rules."""
    drawn, word = {"enum": ["gold", "lost"]}, {"type": "string", "pattern": "^w"}
    short, door = {"type": "string", "maxLength": 4}, {"type": "integer"}
    takes = [{"t": word}, {"t": short}, {"t": short, "d": door}, {"d": door}]
    gives = [{"r": drawn}, {"d": door}, {"d": door, "r": drawn}, {"w": word}]
    gives = dict(zip("abc", ([{"r": {"const": "gold"}}], gives, gives), strict=True))
    tools = {}
    for name in ("a", "b", "c"):
        spec = _spec(
            name, rng.choice(takes), rng.choice(gives[name]), SEEING if name == "b" else None
        )
        if name == "b" or rng.random() < 0.3:
            spec["outputSchema"]["required"] = []
        tools[name] = read_contract(spec, refuses=rng.random() < 0.2)
    mine, theirs = ([slot.path[0] for slot in tools[name].arguments] for name in ("b", "a"))
    shown = {"required": [rng.choice(sorted(tools["b"].result().declared()))]}
    pairs = {name: name if name in theirs else theirs[0] for name in mine}
    post = read_postcondition(
        {"after": "a", "when": "acted", "read": "b", "with": pairs, "shows": shown}, tools
    )
    sink = {"tool": "a", "argument": theirs[0]}
    rules = {"name": "f", "sources": ["b"], "sink": sink, "implicit": True}
    held = {"t": short, "d": door} if rng.random() < 0.5 else {"t": word}
    goals = [{"const": "gold"}, *rng.sample([word, door], rng.randint(0, 1))]
    task = read_task("t", held, goals[0], fallbacks=goals[1:])
    return tools, post, task, {"flows": [read_flow(rules)] if rng.random() < 0.3 else []}


def test_each_program_planned_under_an_acted_postcondition_is_verified() -> None:
    """Whatever the tools take and give, the program the planner returns is one its verifier
    proves each link of, and a strong one leaves no path uncovered."""
    rng, read_back, strong = random.Random(7), 0, 0
    for _ in range(250):
        tools, post, task, rules = _drawn_effects(rng)
        known: dict[str, Any] = {"errors": True, "postconditions": [post], **rules}
        found = plan(tools, task, depth=rng.randint(3, 6), **known)
        if found.program is None:
            continue
        checked = verify(found.program, tools, task, **known)
        assert checked.verified, render(found.program)
        assert checked.proven or not found.strong, render(found.program)
        assert [gap.where for gap in checked.gaps] == [gap.where for gap in found.uncovered]
        read_back += any(link.claim.startswith("a is made again") for link in checked.links)
        strong += found.strong
    assert (read_back > 5, strong > 5) == (True, True), (read_back, strong)
