from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.mining import infer_outputs, mine
from valgebra_planning.planner import plan
from valgebra_planning.program import render
from valgebra_planning.verify import verify

EXAMPLE = Path(__file__).parent.parent / "examples" / "parcels"
TOOLS = {
    contract.name: contract
    for contract in map(
        read_contract, json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))["tools"]
    )
}
OBSERVED = json.loads((EXAMPLE / "observed.json").read_text(encoding="utf-8"))["calls"]
TASK = next(
    read_task(spec["name"], spec["inputs"], spec["goal"])
    for spec in json.loads((EXAMPLE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    if spec["name"] == "notify a parcel's contact"
)


def test_slots_holding_one_observed_value_are_one_type() -> None:
    types = mine(OBSERVED, TOOLS)
    assert types.agree(
        ("result", "find_parcel", ("parcel", "contact")), ("argument", "verify_contact", ("email",))
    )
    assert types.agree(("result", "verify_contact", ("email",)), ("argument", "notify", ("email",)))
    assert not types.agree(
        ("result", "find_parcel", ("parcel", "contact")), ("argument", "notify", ("email",))
    )
    assert types.agree(
        ("result", "find_parcel", ("parcel", "parcel_id")),
        ("argument", "book_return", ("parcel_id",)),
    )
    # A slot never observed carries no type, so nothing narrows what fills it.
    assert types.agree(
        ("result", "find_parcel", ("parcel", "parcel_id")), ("argument", "redirect", ("parcel_id",))
    )
    assert not types.typed(
        ("result", "find_parcel", ("parcel", "parcel_id")), ("argument", "redirect", ("parcel_id",))
    )


def test_a_boolean_or_a_null_links_nothing() -> None:
    calls = [
        {"tool": "notify", "arguments": {"email": None}, "result": {"notice_id": True}},
        {"tool": "verify_contact", "arguments": {"email": True}, "result": {"email": None}},
        {"inputs": {"urgent": True, "note": None}},
    ]
    assert mine(calls, TOOLS).of == {}


@pytest.mark.parametrize(
    ("shared", "linked"), [(1, False), (1000, False), (1000.0, False), (1001, True)]
)
def test_an_integer_of_a_thousand_or_less_links_nothing(shared: float, *, linked: bool) -> None:
    """A small integer is shared by chance, so its slots stay apart, each typed alone.

    Value-based merging works for strings and fails for small integers, so APIphany merges
    strings and large integers alone (Guo et al. 2022, §7.4).
    """
    weights = [
        {"tool": "book_return", "arguments": {"weight_g": shared}, "result": {}},
        {"tool": "find_parcel", "arguments": {}, "result": {"parcel": {"weight_g": shared}}},
    ]
    types = mine(weights, TOOLS)
    weighed, booked = (
        ("result", "find_parcel", ("parcel", "weight_g")),
        ("argument", "book_return", ("weight_g",)),
    )
    assert types.typed(weighed, booked)
    assert types.agree(weighed, booked) is linked


def test_mined_types_route_the_notice_through_the_sanitizer_as_observed() -> None:
    unmined = plan(TOOLS, TASK)
    assert unmined.program is not None
    assert "verify_contact" not in render(unmined.program)
    assert unmined.assumed == ()
    found = plan(TOOLS, TASK, types=mine(OBSERVED, TOOLS))
    assert found.program is not None
    assert render(found.program) == (
        "c1 = find_parcel(tracking=tracking)\n"
        "c2 = verify_contact(email=c1.parcel.contact)\n"
        "c3 = notify(email=c2.email)\n"
        "return c3.notice_id"
    )
    # The tracking code fills an argument the log types and was never recorded itself.
    assert found.assumed == (
        "tracking -> find_parcel.tracking, resting on no observation",
        "c1.parcel.contact -> verify_contact.email",
        "c2.email -> notify.email",
    )


def test_a_binding_no_observation_types_is_named_as_resting_on_none() -> None:
    # A search whose username no call shows, filled from a run's id no log records: the types
    # refute nothing there, so the binding rests on the absence of an observation.
    def tool(name: str, inputs: dict[str, Any], outputs: dict[str, Any]) -> Contract:
        return read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": inputs},
                "outputSchema": {"type": "object", "properties": outputs, "required": [*outputs]},
            }
        )

    word, listed = {"type": "string"}, {"type": "array"}
    tools = {
        "get_run": tool("get_run", {"run_id": word}, {"run_id": word}),
        "search_actions": tool("search_actions", {"username": word}, {"actions": listed}),
    }
    log = [{"tool": "get_run", "arguments": {"run_id": "r1"}, "result": {"run_id": "r1"}}]
    task = read_task("events of a run", {"run_id": word}, listed, reads=["run_id"])
    found = plan(tools, task, types=mine(log, tools))
    assert found.program is not None
    assert render(found.program) == "c1 = search_actions(username=run_id)\nreturn c1.actions"
    assert found.assumed == ("run_id -> search_actions.username, resting on no observation",)
    assert plan(tools, task).assumed == ()


def test_the_verifier_reads_no_mined_type() -> None:
    direct = read_program(
        "c1 = find_parcel(tracking=tracking)\n"
        "c2 = notify(email=c1.parcel.contact)\n"
        "return c2.notice_id\n"
    )
    checked = verify(direct, TOOLS, TASK)
    assert checked.count("proven") == len(checked.links)


@pytest.mark.parametrize(
    ("shared", "linked"),
    [
        ("", False),
        ([], False),
        ({}, False),
        ([1, True, None], False),
        ({"faults": []}, False),
        ("ok", True),
        ([3, "ok"], True),
        ({"near": {"id": "box"}}, True),
        ([0.5, 1.2], False),
        (0.5, False),
        (0.123, False),
        (0.4137, True),
        (-0.4137, True),
        (1.0e-7, False),
        (1.2e-10, False),
        (1.2345e-7, True),
        ([0.5, "ok"], True),
        (-4137, False),
        (10**400, True),
        ([10**400], True),
    ],
)
def test_a_value_links_wherever_seen_where_it_tells(shared: object, *, linked: bool) -> None:
    """A text links, and a number of more digits than 1000 has; an empty value links nothing."""
    seen = {key: {"type": ["number", "string", "array", "object"]} for key in ("one", "other")}
    tools = {name: _tool(name, {}, {key: seen[key]}) for name, key in _TWO.items()}
    calls = [{"tool": name, "arguments": {}, "result": {key: shared}} for name, key in _TWO.items()]
    types = mine(calls, tools)
    one, other = (("result", name, (key,)) for name, key in _TWO.items())
    assert types.typed(one, other)
    assert types.agree(one, other) is linked


#: Two tools, each with the field its result holds.
_TWO = {"scan": "one", "probe": "other"}


def _run(*calls: tuple[str, float | None, float | None], **inputs: object) -> list[dict[str, Any]]:
    """Return a run's log: each call's tool with the number it took and the one it returned."""
    log: list[dict[str, Any]] = [{"inputs": inputs}] if inputs else []
    for tool, taken, given in calls:
        arguments = {} if taken is None else {_MOVES[tool]: taken}
        log.append({"tool": tool, "arguments": arguments, "result": {"m": given}})
    return log


_MOVES = {"measure": "", "pick_speed": "", "walk": "speed", "grasp": "distance_m"}
_NUMBER = {"type": "number"}


@pytest.mark.parametrize(
    ("log", "linked"),
    [
        pytest.param(_run(("measure", None, 0.5), ("walk", 0.5, None)), True, id="taken"),
        pytest.param(_run(("walk", 0.5, None), ("measure", None, 0.5)), False, id="before"),
        pytest.param(
            _run(("measure", None, 1.2), ("walk", 0.5, None), start=1)
            + _run(("measure", None, 0.5), ("walk", 0.5, None), start=2),
            False,
            id="another value once",
        ),
        pytest.param(
            _run(("measure", None, 0.5), ("walk", 0.5, None), start=1)
            + _run(("measure", None, 1.2), ("walk", 0.5, None), start=2),
            False,
            id="another value later",
        ),
        pytest.param(
            _run(("measure", None, 0.5), start=1) + _run(("walk", 0.5, None), start=2),
            False,
            id="another run",
        ),
        pytest.param(
            _run(("walk", 0.7, None), start=1)
            + _run(("measure", None, 0.5), ("walk", 0.5, None), start=2),
            True,
            id="none returned yet",
        ),
        pytest.param(
            _run(("measure", None, 0.5), ("measure", None, 0.8), ("walk", 0.5, None)),
            True,
            id="an earlier of two",
        ),
        pytest.param(
            _run(("measure", None, 0.5), ("walk", 0.5, None), ("measure", None, 2), ("walk", 2, 0)),
            True,
            id="and an integer",
        ),
        pytest.param(
            _run(("measure", None, 0.5), ("walk", 0.5, None), ("walk", 2, None)),
            False,
            id="and an integer from elsewhere",
        ),
        pytest.param(
            _run(("measure", None, 2), ("walk", 2, None), ("measure", None, 0.5)),
            False,
            id="an integer alone",
        ),
        pytest.param(
            _run(("walk", 0.7, None), start=1)
            + _run(("measure", None, 2), ("walk", 2, None), ("measure", None, 0.5), start=2),
            False,
            id="an integer alone beside decimals",
        ),
    ],
)
def test_a_short_decimal_links_an_argument_to_what_it_is_always_taken_from(
    log: list[dict[str, Any]], *, linked: bool
) -> None:
    """0.5 is a distance and a speed by chance, as 1 is a page and a limit.

    A value's share of what two places hold tells one meaning from chance, which APIphany proposes
    to weigh (Guo et al. 2022, §7.4): here it is every value the argument took.
    """
    tools = {
        name: _tool(name, {taken: _NUMBER} if taken else {}, {"m": _NUMBER})
        for name, taken in _MOVES.items()
    }
    types = mine(log, tools)
    assert types.agree(("result", "measure", ("m",)), ("argument", "walk", ("speed",))) is linked


def test_the_inputs_recorded_with_no_call_between_are_of_one_run() -> None:
    """A run's inputs may be logged one at a time, and a call after them took one of each."""
    tools = {"walk": _tool("walk", {"speed": _NUMBER}, {"m": _NUMBER})}
    log = [{"inputs": {"pace": 0.5}}, {"inputs": {"far": 0.7}}, *_run(("walk", 0.5, None))]
    assert mine(log, tools).agree(("input", "pace", ()), ("argument", "walk", ("speed",)))


def test_a_short_decimal_an_input_holds_links_the_argument_it_was_taken_by() -> None:
    tools = {"walk": _tool("walk", {"speed": _NUMBER}, {"m": _NUMBER})}
    types = mine(_run(("walk", 0.5, 0.5), pace=0.5, far=0.7), tools)
    speed = ("argument", "walk", ("speed",))
    assert types.agree(("input", "pace", ()), speed)
    assert not types.agree(("input", "far", ()), speed)
    # A result is no source of the argument of its own call.
    assert not types.agree(("result", "walk", ("m",)), speed)


OBJECT_ID = {"type": "string", "pattern": "^obj_[0-9]+$"}
GRASP_ID = {"type": "string", "pattern": "^grs_[0-9]+$"}


def _tool(name: str, arguments: dict[str, Any], result: dict[str, Any]) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": arguments, "required": [*arguments]},
            "outputSchema": {"type": "object", "properties": result, "required": [*result]},
        }
    )


ROBOT = {
    contract.name: contract
    for contract in (
        _tool(
            "detect_object",
            {"name": {"type": "string"}},
            {"object_id": OBJECT_ID, "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
        ),
        _tool(
            "estimate_pose",
            {"object_id": OBJECT_ID},
            {"distance_m": {"type": "number", "minimum": 0, "maximum": 20}},
        ),
        _tool(
            "grasp",
            {
                "object_id": OBJECT_ID,
                "distance_m": {"type": "number", "minimum": 0.2, "maximum": 0.6},
            },
            {"grasp_id": GRASP_ID},
        ),
    )
}
PICK = read_task("pick", {"name": {"type": "string"}}, GRASP_ID)
#: Calls an operator made: the distance a grasp took is the one the pose returned.
WATCHED: list[dict[str, Any]] = [
    {
        "tool": "detect_object",
        "arguments": {"name": "cup"},
        "result": {"object_id": "obj_1", "confidence": 0.91},
    },
    {"tool": "estimate_pose", "arguments": {"object_id": "obj_1"}, "result": {"distance_m": 0.41}},
    {
        "tool": "grasp",
        "arguments": {"object_id": "obj_1", "distance_m": 0.41},
        "result": {"grasp_id": "grs_1"},
    },
]
#: Calls a planned program made, passing a detection's confidence as the grasp's distance.
PLANNED: list[dict[str, Any]] = [
    {
        "tool": "detect_object",
        "arguments": {"name": "cup"},
        "result": {"object_id": "obj_2", "confidence": 0.43},
        "planned": True,
    },
    {
        "tool": "grasp",
        "arguments": {"object_id": "obj_2", "distance_m": 0.43},
        "result": {"grasp_id": "grs_2"},
        "planned": True,
    },
]


def test_a_planned_call_s_arguments_link_nothing() -> None:
    confidence = ("result", "detect_object", ("confidence",))
    measured = ("result", "estimate_pose", ("distance_m",))
    distance = ("argument", "grasp", ("distance_m",))
    unmarked = [{key: value for key, value in call.items() if key != "planned"} for call in PLANNED]
    assert mine(unmarked, ROBOT).agree(confidence, distance)
    assert not mine(WATCHED + unmarked, ROBOT).agree(measured, distance)
    types = mine(WATCHED + PLANNED, ROBOT)
    assert types.agree(measured, distance)
    assert not types.agree(confidence, distance)
    assert types.typed(
        ("result", "detect_object", ("object_id",)), ("argument", "grasp", ("object_id",))
    )
    found = plan(ROBOT, PICK, types=types)
    assert found.program is not None
    assert "distance_m=c2.distance_m" in render(found.program)
    assert "c1.confidence -> grasp.distance_m" not in found.assumed


def test_a_task_input_no_log_shows_fills_no_argument_a_tool_s_result_was_seen_in() -> None:
    types = mine(WATCHED, ROBOT)
    name = ("input", "name", ())
    assert types.agree(name, ("argument", "detect_object", ("name",)))
    assert not types.agree(name, ("argument", "grasp", ("object_id",)))
    assert types.agree(
        ("result", "detect_object", ("confidence",)), ("argument", "redirect", ("target",))
    )
    held = read_task("grasp a known object", {"object_id": OBJECT_ID}, GRASP_ID)
    untyped = plan(ROBOT, held).program
    assert untyped is not None
    assert "grasp(object_id=object_id" in render(untyped)
    typed = plan(ROBOT, held, types=types).program
    assert typed is not None
    assert "object_id=object_id" not in render(typed)
    named = read_task("grasp a named object", {"name": {"type": "string"}}, GRASP_ID)
    source = (
        "if name in grasp.object_id:\n"
        "    c1 = estimate_pose(object_id=name)\n"
        "    if c1.distance_m in grasp.distance_m:\n"
        "        c2 = grasp(object_id=name, distance_m=c1.distance_m)\n"
        "        return c2.grasp_id\n"
        "    stop(c1.distance_m)\n"
        "stop(name)\n"
    )
    notes = critique(source, ROBOT, named, types=types).notes
    assert (
        "assumed: the observed calls show estimate_pose.object_id taking a tool's result, and"
        " name is a task input they never show"
    ) in notes


def test_a_task_input_a_log_shows_is_typed_as_any_slot() -> None:
    held = read_task("grasp a known object", {"object_id": OBJECT_ID}, GRASP_ID)
    types = mine([{"inputs": {"object_id": "obj_1"}}, *WATCHED], ROBOT)
    assert types.agree(("input", "object_id", ()), ("argument", "grasp", ("object_id",)))
    assert not types.agree(("input", "object_id", ()), ("argument", "grasp", ("distance_m",)))
    found = plan(ROBOT, held, types=types)
    assert found.program is not None
    assert "object_id -> estimate_pose.object_id" in found.assumed


def test_each_field_of_an_input_record_a_log_shows_is_typed_as_any_slot() -> None:
    # An input holding a record is a slot, and so is each field of it, as a result's are: the
    # id links to the argument the detection's id filled, and the name to the one it filled.
    types = mine([{"inputs": {"target": {"object_id": "obj_1", "name": "cup"}}}, *WATCHED], ROBOT)
    assert types.agree(("input", "target", ("object_id",)), ("argument", "grasp", ("object_id",)))
    assert types.agree(("input", "target", ("name",)), ("argument", "detect_object", ("name",)))
    assert not types.agree(("input", "target", ("name",)), ("argument", "grasp", ("object_id",)))
    assert types.typed(("input", "target", ()), ("input", "target", ("object_id",)))
    assert not types.agree(("input", "target", ()), ("argument", "grasp", ("object_id",)))


def test_a_call_to_a_tool_no_contract_names_links_nothing() -> None:
    # The address a retired tool took and returned is no slot, so the one notify took is typed
    # alone.
    address = "kim@parcels.example"
    calls = [
        {"tool": "retired_lookup", "arguments": {"email": address}, "result": {"email": address}},
        {"tool": "notify", "arguments": {"email": address}, "result": {"notice_id": "ntc_1"}},
    ]
    assert mine(calls, TOOLS).of == {
        ("argument", "notify", ("email",)): 0,
        ("result", "notify", ("notice_id",)): 1,
    }


def test_a_boolean_result_is_shaped_as_a_boolean_and_no_integer() -> None:
    listing = [{"name": "ping", "inputSchema": {"type": "object"}}]
    observed = [
        {"tool": "ping", "arguments": {}, "result": {"ok": True}},
        {"tool": "ping", "arguments": {}, "result": {"ok": False, "n": 2}},
    ]
    assert infer_outputs(observed, listing) == {
        "ping": {
            "type": "object",
            "properties": {"n": {"type": "integer"}, "ok": {"type": "boolean"}},
            "required": ["ok"],
        }
    }


def test_small_integers_two_inputs_hold_are_each_typed_alone() -> None:
    types = mine([{"inputs": {"page": 3, "limit": 3, "size": 7}}], TOOLS)
    assert types.typed(("input", "page", ()), ("input", "limit", ()))
    assert len({types.of["input", name, ()] for name in ("page", "limit", "size")}) == 3


def test_a_value_of_an_untyped_slot_agrees_with_any_argument() -> None:
    """A result never observed is no task input: it may fill an argument a result was seen in."""
    types = mine([{"tool": "notify", "arguments": {}, "result": {"notice_id": "ntc_1"}}], TOOLS)
    seen = ("result", "notify", ("notice_id",))
    assert types.of[seen] in types.returned
    assert types.agree(("result", "find_parcel", ("parcel", "contact")), seen)
    assert not types.agree(("input", "contact", ()), seen)


def test_an_array_seen_only_empty_is_shaped_with_no_items() -> None:
    listing = [{"name": "ls", "inputSchema": {"type": "object"}}]
    observed = [{"tool": "ls", "arguments": {}, "result": {"names": []}}]
    assert infer_outputs(observed, listing) == {
        "ls": {
            "type": "object",
            "properties": {"names": {"type": "array"}},
            "required": ["names"],
        }
    }


def test_a_field_of_an_input_record_a_plan_binds_rests_on_the_type_mined_for_it() -> None:
    target = {
        "type": "object",
        "properties": {"object_id": OBJECT_ID, "name": {"type": "string"}},
        "required": ["object_id", "name"],
    }
    task = read_task("grasp the target", {"target": target}, GRASP_ID)
    types = mine([{"inputs": {"target": {"object_id": "obj_1", "name": "cup"}}}, *WATCHED], ROBOT)
    found = plan(ROBOT, task, types=types)
    assert found.program is not None
    assert "target.object_id -> grasp.object_id" in found.assumed
    assert not [line for line in found.assumed if "resting on no observation" in line]
