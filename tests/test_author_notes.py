"""What `check`, a plan and a critique say of what an author likely meant otherwise.

Each is a line beside an answer: a plan, a proof and a run read the contracts as written.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from valgebra_planning import _alike, _reasons, contracts
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.library import Library, read_library
from valgebra_planning.meaning import findings
from valgebra_planning.mining import SlotKey, Types, mine
from valgebra_planning.planner import plan
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import Block, render

TEXT = {"type": "string", "maxLength": 40}
METERS = {"type": "number", "minimum": -1, "maximum": 1}
OBJECT = {"type": "string", "pattern": "^obj_[0-9]+$"}
DONE = {"const": "done"}
AXES = ("x_m", "y_m", "z_m")


def _schema(
    properties: dict[str, Any], required: list[str] | None = None, *, closed: bool = True
) -> dict[str, Any]:
    asked = sorted(properties) if required is None else required
    found: dict[str, Any] = {"type": "object", "properties": properties, "required": asked}
    return {**found, "additionalProperties": False} if closed else found


def _tool(
    name: str, takes: dict[str, Any], returns: dict[str, Any], *, reads: bool = False
) -> dict[str, Any]:
    return {
        "name": name,
        "inputSchema": takes,
        "outputSchema": returns,
        "annotations": {"readOnlyHint": reads},
    }


def _read(*tools: dict[str, Any]) -> dict[str, Contract]:
    return {tool["name"]: read_contract(tool) for tool in tools}


def _library(
    path: Path, tools: list[dict[str, Any]], *, tasks: object = (), **more: object
) -> Library:
    beside = {name: more.pop(name) for name in ("policies", "flows") if name in more}
    (path / "tools.json").write_text(json.dumps({"tools": tools, **more}), encoding="utf-8")
    for name, listed in {"tasks": tasks, **beside}.items():
        (path / f"{name}.json").write_text(json.dumps({name: listed}), encoding="utf-8")
    return read_library(path)


def _notes(library: Library, *words: str) -> list[str]:
    """Return the notes of `check` that hold each of ``words``."""
    return [f.line for f in findings(library) if all(word in f.line for word in words)]


# A goal no result meets.

GRASP = _tool("grasp", _schema({"label": TEXT}), _schema({"status": {"enum": ["held", "missed"]}}))
BARE = _tool("grasp", _schema({"label": TEXT}), {"type": "object"})
MISED = {"properties": {"status": {"const": "mised"}}, "required": ["status"]}
UNMET = "no result of a tool, and no field one declares, meets "


@pytest.mark.parametrize(
    ("task", "said"),
    [
        ({"goal": {"const": "hold"}}, [f"task g: {UNMET}the goal: hold (held?)"]),
        ({"goal": {"const": "held"}}, []),
        ({"goal": {"enum": ["held", "hold"]}}, []),
        ({"goal": {"enum": ["hold", "x"]}}, [f"task g: {UNMET}the goal: hold (held?), x"]),
        ({"goal": {"type": "array"}}, [f"task g: {UNMET}the goal"]),
        # No tool returns a null, and a set is read through the sets it is written of.
        ({"goal": {"enum": [None, "hold"]}}, [f"task g: {UNMET}the goal: hold (held?)"]),
        (
            {"goal": {"anyOf": [{"const": "hold"}, {"const": "x"}]}},
            [f"task g: {UNMET}the goal: hold (held?), x"],
        ),
        (
            {"goals": [{"const": "held"}, {"const": "mised"}]},
            [f"task g: {UNMET}goal 2 of its `goals`: mised (missed?)"],
        ),
        (
            {"goal": {"const": "held"}, "stops": {"grasp": MISED}},
            ["task g: no result of grasp meets its set in `stops`: mised (missed?)"],
        ),
        (
            {"goal": {"const": "held"}, "stops": {"label": {"type": "integer"}}},
            ["task g: no value of label meets its set in `stops`"],
        ),
        ({"goal": {"const": "held"}, "stops": {"grasp": {"type": "object"}, "label": TEXT}}, []),
        # What the task was given is an answer where it lies inside the goal, and no value is one
        # where none is a goal at all, which is a vacuous goal.
        ({"goal": TEXT}, []),
        ({"goal": {"type": "string", "maxLength": 41}}, []),
        ({"goal": {"enum": []}}, []),
    ],
)
def test_a_goal_or_a_stop_no_result_meets_is_named_with_the_nearest_member(
    tmp_path: Path, task: dict[str, Any], said: list[str]
) -> None:
    library = _library(tmp_path, [GRASP], tasks=[{"name": "g", "inputs": {"label": TEXT}, **task}])
    assert _notes(library, "meets", "task g") == said


@pytest.mark.parametrize(
    ("more", "said"),
    [
        ([], 1),
        # A record with no field listed may hold any, and is no array, number or text itself.
        ([{**BARE, "name": "other"}], 1),
        # A tool that declares no result may return what the goal names.
        ([{"name": "other", "inputSchema": _schema({})}], 0),
    ],
)
def test_a_goal_is_asked_of_what_every_tool_declares(
    tmp_path: Path, more: list[dict[str, Any]], said: int
) -> None:
    tasks = [
        {"name": "g", "inputs": {}, "goal": {"const": "hold"}, "stops": {t["name"]: {"const": 1}}}
        for t in [GRASP, *more][-1:]
    ]
    library = _library(tmp_path, [GRASP, *more], tasks=tasks)
    assert len(_notes(library, UNMET)) == said
    assert len(_notes(library, "in `stops`")) == said


def test_a_goal_the_task_was_given_already_is_no_note(tmp_path: Path) -> None:
    given = {"name": "g", "goal": {"const": "zz"}}
    lies, meets = ({**given, "inputs": {"label": one}} for one in ({"const": "zz"}, TEXT))
    assert _notes(_library(tmp_path, [GRASP], tasks=[lies]), UNMET) == []
    assert len(_notes(_library(tmp_path, [GRASP], tasks=[meets]), UNMET)) == 1


def test_a_goal_met_by_an_item_of_an_array_is_no_note(tmp_path: Path) -> None:
    listed = _tool("look", _schema({}), _schema({"seen": {"type": "array", "items": OBJECT}}))
    library = _library(tmp_path, [listed], tasks=[{"name": "g", "inputs": {}, "goal": OBJECT}])
    assert _notes(library, UNMET) == []


def test_a_field_that_may_be_null_meets_no_goal_of_a_text(tmp_path: Path) -> None:
    weighed = _tool("weigh", _schema({}), _schema({"grams": {"type": ["integer", "null"]}}))
    task = {"name": "g", "inputs": {}, "goal": {"const": "hold"}}
    library = _library(tmp_path, [weighed], tasks=[task])
    assert _notes(library, UNMET) == [f"task g: {UNMET}the goal"]


def test_a_stop_is_asked_past_one_on_a_tool_that_declares_no_result(tmp_path: Path) -> None:
    acts = {"name": "act", "inputSchema": _schema({})}
    stops = {"act": {"const": 1}, "grasp": MISED}
    task = {"name": "g", "inputs": {"label": TEXT}, "goal": {"const": "held"}, "stops": stops}
    library = _library(tmp_path, [acts, GRASP], tasks=[task])
    assert _notes(library, "in `stops`") == [
        "task g: no result of grasp meets its set in `stops`: mised (missed?)"
    ]


# An argument a guard requires and its tool does not.


def _walk(speed: dict[str, Any], required: list[str]) -> dict[str, Any]:
    takes = _schema({"place": TEXT, "speed": speed}, required)
    return _tool("walk_to", takes, _schema({"status": DONE}))


def _fast(required: list[str], to: str = "refused", **limit: float) -> dict[str, Any]:
    fast = limit or {"exclusiveMinimum": 0.5}
    guard = {"properties": {"speed": fast}, "required": required}
    return {
        "name": "a slow walk",
        "initial": "asked",
        "bad": ["refused"],
        "transitions": [
            {"from": "asked", "tool": "walk_to", "arguments": guard, "to": to},
            {"from": "asked", "tool": "hurry", "to": "refused"},
        ],
    }


SPEED = {"type": "number", "minimum": 0, "maximum": 2, "default": 1.2}


@pytest.mark.parametrize(
    ("speed", "asked", "policy", "noted"),
    [
        (SPEED, ["place"], _fast(["speed"]), True),
        # The guard without the key refuses the call that leaves it out, as the page asks.
        (SPEED, ["place"], _fast([]), False),
        # No call leaves out what the tool requires.
        (SPEED, ["place", "speed"], _fast(["speed"]), False),
        # The default is a slow walk, or is not told.
        ({**SPEED, "default": 0.3}, ["place"], _fast(["speed"]), False),
        ({"type": "number"}, ["place"], _fast(["speed"]), False),
        # A guard into a state that allows is the other note's.
        (SPEED, ["place"], _fast(["speed"], to="asked"), False),
        # The guard holds of no call, whatever it names.
        (SPEED, ["place"], _fast(["speed"], exclusiveMinimum=3), False),
    ],
)
def test_a_guard_the_default_meets_and_a_call_without_it_does_not_is_noted(
    tmp_path: Path, speed: dict[str, Any], asked: list[str], policy: dict[str, Any], *, noted: bool
) -> None:
    hurry = _tool("hurry", _schema({}), _schema({"status": DONE}))
    library = _library(tmp_path, [_walk(speed, asked), hurry], policies=[policy])
    said = (
        "policy a slow walk, transition 0 (asked -> refused): a call to walk_to may leave out "
        "speed, and meets the guard only if it names it, though the default, 1.2, does: with no "
        "speed in its `required` the guard refuses both"
    )
    assert _notes(library, "may leave out", "the default") == [said] * noted


# A source that returns what it was asked about.


def _pose(**returns: dict[str, Any]) -> dict[str, Any]:
    return _tool("estimate_pose", _schema({"object_id": OBJECT}), _schema(returns), reads=True)


TAKE = _tool("grasp", _schema({"object_id": OBJECT}), _schema({"status": DONE}))
TRUSTED = {
    "name": "an object seen",
    "sources": ["estimate_pose"],
    "only": True,
    "sink": {"tool": "grasp", "argument": "object_id"},
}
SEEN = {
    "name": "asked of what is seen",
    "sources": ["detect"],
    "only": True,
    "sink": {"tool": "estimate_pose", "argument": "object_id"},
}
DETECT = _tool("detect", _schema({}), _schema({"object_id": OBJECT}), reads=True)
ECHO = (
    "flow an object seen: estimate_pose returns the object_id it takes, and the rule trusts what "
    "it returns: whatever it is asked about reaches grasp.object_id. A rule with `only` on "
    "estimate_pose.object_id says what it may be asked about"
)


@pytest.mark.parametrize(
    ("returns", "flows", "echoes", "said"),
    [
        ({"object_id": OBJECT}, [TRUSTED], {}, [f"{ECHO} (undecided)"]),
        ({"object_id": OBJECT}, [TRUSTED], {"object_id": "object_id"}, [ECHO]),
        ({"of": OBJECT}, [TRUSTED], {"of": "object_id"}, [ECHO]),
        (
            {"seen": {"type": "array", "items": _schema({"of": OBJECT})}},
            [TRUSTED],
            {"seen[].of": "object_id"},
            [ECHO],
        ),
        # A field of a record the result holds, and a rule read past one that names no `only`.
        ({"seen": _schema({"object_id": OBJECT})}, [TRUSTED], {}, [f"{ECHO} (undecided)"]),
        (
            {"object_id": OBJECT},
            [{**TRUSTED, "only": False, "name": "a plain rule"}, TRUSTED],
            {},
            [f"{ECHO} (undecided)"],
        ),
        # A field of another name repeats nothing known, and one the sink never takes is no way.
        ({"of": OBJECT}, [TRUSTED], {}, []),
        ({"object_id": {"type": "integer"}}, [TRUSTED], {}, []),
        # A rule on what the source is asked about closes the way, and a plain rule reads one.
        ({"object_id": OBJECT}, [TRUSTED, SEEN], {}, []),
        ({"object_id": OBJECT}, [{**TRUSTED, "only": False}], {}, []),
    ],
)
def test_a_trusted_source_that_returns_what_it_takes_is_noted(
    tmp_path: Path,
    returns: dict[str, Any],
    flows: list[dict[str, Any]],
    echoes: dict[str, str],
    said: list[str],
) -> None:
    more: dict[str, Any] = {"echoes": {"estimate_pose": echoes}} if echoes else {}
    library = _library(tmp_path, [DETECT, _pose(**returns), TAKE], flows=flows, **more)
    found = [note for note in findings(library) if "it takes" in note.finding]
    assert [note.line for note in found] == said
    assert [note.certainty for note in found] == [
        "undecided" if line.endswith("(undecided)") else "proven" for line in said
    ]


def test_a_source_held_to_a_rule_on_one_argument_may_repeat_another(tmp_path: Path) -> None:
    takes = _schema({"by": OBJECT, "object_id": OBJECT})
    pose = _tool("estimate_pose", takes, _schema({"object_id": OBJECT}), reads=True)
    by = {**SEEN, "sink": {"tool": "estimate_pose", "argument": "by"}}
    library = _library(tmp_path, [DETECT, pose, TAKE], flows=[TRUSTED, by])
    assert _notes(library, "it takes") == [f"{ECHO} (undecided)"]


def test_a_source_repeating_what_the_sink_never_takes_is_no_note(tmp_path: Path) -> None:
    numbered = _schema({"object_id": {"type": "integer"}})
    pose = _tool("estimate_pose", numbered, numbered, reads=True)
    assert _notes(_library(tmp_path, [pose, TAKE], flows=[TRUSTED]), "it takes") == []


def test_a_field_that_never_holds_the_argument_of_its_name_is_no_note(tmp_path: Path) -> None:
    numbered, seen = _schema({"object_id": {"type": "integer"}}), _schema({"object_id": OBJECT})
    pose = _tool("estimate_pose", numbered, seen, reads=True)
    assert _notes(_library(tmp_path, [pose, TAKE], flows=[TRUSTED]), "it takes") == []


# Two fields of one result that fit one argument.

LOCATE = _tool("locate", _schema({"label": TEXT}), _schema(dict.fromkeys(AXES, METERS)), reads=True)
MOVE = _tool("move_arm", _schema(dict.fromkeys(AXES, METERS)), _schema({"status": DONE}))
REACH = read_task("reach", {"label": TEXT}, DONE)
SEEN_AT = [dict(zip(AXES, at, strict=True)) for at in [(0.31, 0.42, 0.53), (0.61, 0.72, 0.83)]]
CALLS = [
    call
    for at in SEEN_AT
    for call in (
        {"tool": "locate", "arguments": {"label": "cup"}, "result": at},
        {"tool": "move_arm", "arguments": at, "result": {"status": "done"}},
    )
]
ARM = _read(LOCATE, MOVE)
PARTED = (
    "tool move_arm: move_arm.x_m, move_arm.y_m and move_arm.z_m take locate.x_m or locate.y_m or "
    "locate.z_m alike, and no type says which each is given: a task's `types`, mined from calls "
    "seen, does"
)
TWO_PARTED = (
    "tool move_arm: move_arm.x_m and move_arm.y_m take locate.x_m or locate.y_m alike, and no type "
    "says which each is given: a task's `types`, mined from calls seen, does"
)


def test_a_field_sent_to_every_axis_is_named_with_those_it_stands_for() -> None:
    found = plan(ARM, REACH)
    assert found.strong
    assert render(found.program) == (  # ty: ignore[invalid-argument-type]
        "c1 = locate(label=label)\nc2 = move_arm(x_m=c1.x_m, y_m=c1.x_m, z_m=c1.x_m)\n"
        "return c2.status"
    )
    assert found.alike == (
        (
            "c1.y_m and c1.z_m, passed to no call, are proven in place of c1.x_m at move_arm.x_m "
            "or move_arm.y_m or move_arm.z_m"
        ),
    )
    # Types mined from two calls of each tell the three apart, and no choice is left.
    typed = plan(ARM, REACH, types=mine(CALLS, ARM))
    assert "x_m=c1.x_m, y_m=c1.y_m, z_m=c1.z_m" in render(typed.program)  # ty: ignore[invalid-argument-type]
    assert typed.alike == ()


CROSSED = (
    "c1 = locate(label=label)\nc2 = move_arm(x_m=c1.y_m, y_m=c1.x_m, z_m=c1.z_m)\nreturn c2.status"
)


def test_two_fields_crossed_are_named_where_the_exchange_is_proven() -> None:
    pairs = [
        ("y_m", "x_m", "x_m", "y_m"),
        ("y_m", "z_m", "x_m", "z_m"),
        ("x_m", "z_m", "y_m", "z_m"),
    ]
    assert critique(CROSSED, ARM, REACH).notes == tuple(
        f"alike: c1.{one} and c1.{other} are proven exchanged, at move_arm.{here} and "
        f"move_arm.{there}"
        for one, other, here, there in pairs
    )
    # Under types mined from calls seen, the one exchange named gives each axis its own field.
    typed = critique(CROSSED, ARM, REACH, types=mine(CALLS, ARM)).notes
    assert [note for note in typed if note.startswith("alike")] == [
        "alike: c1.y_m and c1.x_m are proven exchanged, at move_arm.x_m and move_arm.y_m"
    ]


FIND = _tool("find", _schema({"label": TEXT}), _schema({"id": OBJECT}), reads=True)
HAND = _tool(
    "hand_over", _schema({"object_id": OBJECT, "person_id": OBJECT}), _schema({"status": DONE})
)


@pytest.mark.parametrize(
    ("source", "said"),
    [
        (
            "c1 = find(label=what)\nc2 = hand_over(object_id=c1.id, person_id=c1.id)",
            "hand_over.object_id and hand_over.person_id are given one value, c1.id",
        ),
        (
            (
                "c1 = find(label=what)\nc2 = find(label=who)\n"
                "c3 = hand_over(object_id=c1.id, person_id=c2.id)"
            ),
            "c1.id and c2.id are proven exchanged, at hand_over.object_id and hand_over.person_id",
        ),
    ],
)
def test_two_results_of_one_set_are_named_as_two_inputs_are(source: str, said: str) -> None:
    task = read_task("hand over", {"what": TEXT, "who": TEXT}, DONE)
    last = source.count("\n") + 1
    checked = critique(f"{source}\nreturn c{last}.status", _read(FIND, HAND), task)
    assert checked.accepted
    assert f"alike: {said}" in checked.notes


def test_a_field_no_argument_takes_or_a_rule_bars_is_proven_in_place_of_none() -> None:
    """`width_m` may pass the bound of `reach`, and only `c1` is from the source trusted."""
    fields = {"near_m": METERS, "width_m": {"type": "number"}}
    tools = _read(
        _tool("locate", _schema({"label": TEXT}), _schema(fields), reads=True),
        _tool("guess", _schema({"label": TEXT}), _schema({"near_m": METERS}), reads=True),
        _tool("reach", _schema({"to": METERS, "past": METERS}), _schema({"status": DONE})),
    )
    source = (
        "c1 = locate(label=label)\nc2 = guess(label=label)\n"
        "c3 = reach(to=c1.near_m, past=c2.near_m)\nreturn c3.status"
    )
    exchanged = "alike: c1.near_m and c2.near_m are proven exchanged, at reach.to and reach.past"
    assert critique(source, tools, REACH).notes == (exchanged,)
    sink = {"tool": "reach", "argument": "to"}
    rule = read_flow({"name": "measured", "sources": ["locate"], "only": True, "sink": sink})
    assert critique(source, tools, REACH, flows=[rule]).notes == ()


def test_a_field_a_guard_refuses_is_proven_in_place_of_none() -> None:
    """Both lie in the argument, and the policy refuses a reach past half a meter."""
    fields = {"near_m": {**METERS, "maximum": 0.2}, "far_m": METERS}
    tools = _read(
        _tool("locate", _schema({"label": TEXT}), _schema(fields), reads=True),
        _tool("reach", _schema({"to": METERS}), _schema({"status": DONE})),
    )
    source = "c1 = locate(label=label)\nc2 = reach(to=c1.near_m)\nreturn c2.status"
    far = {"properties": {"to": {"exclusiveMinimum": 0.5}}}
    policy = read_policy(
        {
            "name": "a short reach",
            "initial": "a",
            "bad": ["b"],
            "transitions": [{"from": "a", "tool": "reach", "arguments": far, "to": "b"}],
        }
    )
    said = "alike: c1.far_m, passed to no call, is proven in place of c1.near_m at reach.to"
    assert critique(source, tools, REACH).notes == (said,)
    assert critique(source, tools, REACH, policies=[policy]).notes == ()


def test_a_program_is_walked_again_only_where_the_sets_let_a_field_in() -> None:
    """`wide_m` lies in `past` alone, so it is asked there, one place at a time."""
    fields = {"near_m": METERS, "side_m": METERS, "wide_m": {"type": "number"}}
    past = _schema({"to": METERS, "past": {"type": "number"}})
    tools = _read(
        _tool("locate", _schema({"label": TEXT}), _schema(fields), reads=True),
        _tool("reach", past, _schema({"status": DONE})),
    )
    text = "c1 = locate(label=label)\nc2 = reach(to={}, past={})\nreturn c2.status"
    asked: list[str] = []

    def walked(program: Block) -> bool:
        asked.append(render(program))
        return False

    def other(to: str, beyond: str) -> str:
        return text.format(f"c1.{to}_m", f"c1.{beyond}_m")

    near = read_program(other("near", "near"), frozenset({"label"}))
    assert _alike._Fields(near, _alike._gathered(near), tools, REACH, walked, None).said() == [
        "reach.to and reach.past are given one value, c1.near_m"
    ]
    assert asked == [other("side", "near"), other("near", "side"), other("near", "wide")]
    asked.clear()
    crossed = read_program(other("near", "wide"), frozenset({"label"}))
    _alike._Fields(crossed, _alike._gathered(crossed), tools, REACH, walked, None).said()
    assert asked == [other("side", "wide"), other("near", "side")]
    asked.clear()
    turned = text.replace("to={}, past={}", "past=c1.wide_m, to=c1.near_m")
    first = read_program(turned, frozenset({"label"}))
    _alike._Fields(first, _alike._gathered(first), tools, REACH, walked, None).said()
    assert sorted(asked) == sorted(
        [turned.replace("wide_m", "side_m"), turned.replace("near_m", "side_m")]
    )


def test_a_name_bound_twice_is_read_as_no_one_call_s() -> None:
    held = frozenset({"label"})
    once = read_program(CROSSED, held)
    read = _alike._gathered(once)
    fields = _alike._Fields(once, read, ARM, REACH, lambda _: True, None)
    assert fields.made == {"c1": "locate", "c2": "move_arm"}
    task = read_task("reach", {"label": TEXT, "c1": OBJECT}, DONE)
    assert _alike._Fields(once, read, ARM, task, lambda _: True, None).made == {"c2": "move_arm"}


def test_each_field_a_call_is_given_twice_is_named_and_no_input() -> None:
    """Each call is given one field twice, the other once, and the task's input twice."""
    takes = {**dict.fromkeys(("to", "past", "by"), METERS), "on": TEXT, "at": TEXT}
    tools = _read(
        _tool("locate", _schema({"label": TEXT}), _schema({"near_m": METERS, "side_m": METERS})),
        _tool("reach", _schema(takes), _schema({"status": DONE})),
    )
    program = read_program(
        "c1 = locate(label=label)\n"
        "c2 = reach(to=c1.near_m, past=c1.near_m, by=c1.side_m, on=label, at=label)\n"
        "c3 = reach(to=c1.side_m, past=c1.side_m, by=c1.near_m, on=label, at=label)\n"
        "return c3.status",
        frozenset({"label"}),
    )
    read = _alike._gathered(program)
    assert _alike._Fields(program, read, tools, REACH, lambda _: False, None).said() == [
        "reach.to and reach.past are given one value, c1.near_m",
        "reach.to and reach.past are given one value, c1.side_m",
    ]


def test_a_field_lies_in_an_argument_that_takes_a_null_as_well() -> None:
    maybe = {"type": ["string", "null"]}
    tools = _read(FIND, _tool("take", _schema({"id": maybe}), _schema({"status": DONE})))
    assert tools["find"].fitting(tools["take"].arguments[0]) == (("id",),)


@pytest.mark.parametrize(
    ("result", "takes", "said"),
    [
        (dict.fromkeys(AXES, METERS), dict.fromkeys(AXES, METERS), [PARTED]),
        (dict.fromkeys(AXES[:2], METERS), dict.fromkeys(AXES[:2], METERS), [TWO_PARTED]),
        # One argument takes one field, and one field is taken by every argument.
        (dict.fromkeys(AXES, METERS), {"x_m": METERS}, []),
        ({"x_m": METERS}, dict.fromkeys(AXES, METERS), []),
        (dict.fromkeys(AXES, METERS), {"x_m": METERS, "on": OBJECT}, []),
        # Each argument takes the one field of its own set.
        ({"x_m": METERS, "on": OBJECT}, {"x_m": METERS, "on": OBJECT}, []),
        # Two arguments of one set take the one field of theirs, and two that take any value the
        # one field there is, which the record itself stands beside.
        ({"x_m": METERS, "on": OBJECT}, {"x_m": METERS, "y_m": METERS}, []),
        ({"x_m": METERS}, {"x_m": {}, "y_m": {}}, []),
    ],
)
def test_check_notes_the_arguments_that_take_the_same_fields(
    tmp_path: Path, result: dict[str, Any], takes: dict[str, Any], said: list[str]
) -> None:
    tools = [
        {**LOCATE, "outputSchema": _schema(result)},
        {**MOVE, "inputSchema": _schema(takes)},
    ]
    assert _notes(_library(tmp_path, tools), "alike") == said


def test_check_notes_the_arguments_of_each_tool_that_take_the_same_fields(tmp_path: Path) -> None:
    library = _library(tmp_path, [LOCATE, MOVE, {**MOVE, "name": "turn_arm"}])
    assert _notes(library, "alike") == [PARTED, PARTED.replace("move_arm", "turn_arm")]


@pytest.mark.parametrize(
    ("tasks", "said"),
    [
        ([{}], 1),
        ([{"types": "calls.json"}], 0),
        # Calls of no arm part nothing, and one task that names none is planned on the sets alone.
        ([{"types": "others.json"}], 1),
        ([{"types": "calls.json"}, {}], 1),
        ([{"constants": {"move_arm": {"y_m": 0, "z_m": 0}}}], 0),
    ],
)
def test_a_task_s_types_or_its_constants_part_the_fields(
    tmp_path: Path, tasks: list[dict[str, Any]], said: int
) -> None:
    for name, calls in {"calls": CALLS, "others": []}.items():
        (tmp_path / f"{name}.json").write_text(json.dumps({"calls": calls}), encoding="utf-8")
    given = [
        {"name": f"reach {at}", "inputs": {"label": TEXT}, "goal": DONE, **task}
        for at, task in enumerate(tasks)
    ]
    library = _library(tmp_path, [LOCATE, MOVE], tasks=given)
    assert len(_notes(library, "tool move_arm", "alike")) == said


# An argument a call leaves to its tool.


@pytest.mark.parametrize(
    ("reads", "policy", "source", "said"),
    [
        (False, False, "walk_to(place=place)", ["walk_to leaves speed to its default, 1.2"]),
        (False, False, "walk_to(place=place, speed=1)", []),
        # A call that only reads is named where a policy of the task reads it.
        (True, False, "walk_to(place=place)", []),
        (True, True, "walk_to(place=place)", ["walk_to leaves speed to its default, 1.2"]),
    ],
)
def test_an_argument_left_to_its_default_is_named(
    *, reads: bool, policy: bool, source: str, said: list[str]
) -> None:
    walk = {**_walk(SPEED, ["place"]), "annotations": {"readOnlyHint": reads}}
    tools, task = _read(walk), read_task("walk", {"place": TEXT}, DONE)
    policies = [read_policy(_fast(["speed"]))] if policy else []
    found = critique(f"c1 = {source}\nreturn c1.status", tools, task, policies=policies)
    assert [note for note in found.notes if "default" in note] == [f"alike: {one}" for one in said]


def test_a_default_is_named_of_a_call_past_one_that_only_reads() -> None:
    look = {**_walk(SPEED, ["place"]), "name": "look_at", "annotations": {"readOnlyHint": True}}
    tools, task = _read(look, _walk(SPEED, ["place"])), read_task("walk", {"place": TEXT}, DONE)
    source = "c1 = look_at(place=place)\nc2 = walk_to(place=place)\nreturn c2.status"
    said = ("alike: walk_to leaves speed to its default, 1.2",)
    assert critique(source, tools, task).notes == said


def test_each_default_a_plan_leaves_is_named_once_a_call() -> None:
    takes = {
        "place": TEXT,
        "speed": SPEED,
        "gait": {"enum": ["trot", None], "default": None},
        "x": TEXT,
    }
    walk = _tool(
        "walk_to", _schema(takes, ["place"]), _schema({"status": {"enum": ["done", "no"]}})
    )
    found = plan(_read(walk), read_task("walk", {"place": TEXT}, DONE))
    assert found.alike == (
        "walk_to leaves speed to its default, 1.2 and gait to its default, null",
    )
    twice = "c1 = walk_to(place=place)\nc2 = walk_to(place=place)\nreturn c2"
    task = read_task("walk", {"place": TEXT}, {"type": "object"})
    notes = critique(twice, _read(walk), task).notes
    assert len([note for note in notes if "default" in note]) == 1


# A field a program misnames.

POSE = {"distance_m": METERS, "force_\xb5N": METERS, "at": _schema({"x_m": METERS, "y_m": METERS})}


def _first(read: str, *, closed: bool) -> str:
    """Return what the critique of a program reading ``read`` off a pose says to do."""
    returns = _schema(
        {**POSE, "at": {**POSE["at"], "additionalProperties": not closed}}, closed=closed
    )
    if not closed:
        returns.pop("additionalProperties", None)
    tools = _read(
        _tool("pose", _schema({"label": TEXT}), returns, reads=True),
        _tool("grasp", _schema({"distance_m": METERS}), _schema({"status": DONE})),
    )
    source = f"c1 = pose(label=label)\nc2 = grasp(distance_m={read})\nreturn c2.status"
    return critique(source, tools, REACH).notes[0].split("lies outside; ")[1]


MICRO = (
    'c1 lists no "force_\\u03bcN": read `c1["force_\\u00b5N"]` for it, since Python reads an '
    "attribute's name in its normal form"
)


@pytest.mark.parametrize(
    ("read", "said", "test"),
    [
        (
            "c1.distance",
            'c1 lists no "distance": read `c1.distance_m` for it',
            'test `if "distance" in c1:` and read `c1.distance` in that branch',
        ),
        (
            "c1.force_\xb5N",
            MICRO,
            'test `if "force_\\u03bcN" in c1:` and read `c1.force_\u03bcN` in that branch',
        ),
        (
            "c1.att.x_m",
            'c1 lists no "att": read `c1.at` for it',
            'test `if "att" in c1:` and read `c1.att.x_m` in that branch',
        ),
        (
            "c1.at.x_mm",
            'c1.at lists no "x_mm": read `c1.at.x_m` for it',
            'test `if "x_mm" in c1.at:` and read `c1.at.x_mm` in that branch',
        ),
    ],
)
def test_a_field_near_one_the_schema_lists_is_named_first(read: str, said: str, test: str) -> None:
    assert _first(read, closed=True) == said
    assert _first(read, closed=False) == f"{said}, or {test}"


def test_a_field_near_none_is_tested_where_a_result_may_hold_it() -> None:
    test = 'test `if "zebra" in c1:` and read `c1.zebra` in that branch'
    assert _first("c1.zebra", closed=False) == test
    assert _first("c1.zebra", closed=True) == (
        'c1 holds no "zebra", and lists "at", "distance_m" and "force_\\u00b5N"'
    )


ITEMS = _tool(
    "look",
    _schema({}),
    _schema({"seen": {"type": "array", "items": _schema({"object_id": OBJECT})}}, closed=False),
    reads=True,
)


@pytest.mark.parametrize(
    ("source", "said"),
    [
        # An item of an array a loop reads, an input, and a name two tools bind.
        (
            "c1 = look()\nfor item in c1.seen:\n    c2 = grasp(object_id=item.object)\nreturn at",
            'item lists no "object": read `item.object_id` for it',
        ),
        (
            "c1 = grasp(object_id=at.object)\nreturn at",
            'at lists no "object": read `at.object_id` for it',
        ),
        ("c1 = grasp(object_id=at.object_id.x)\nreturn at", None),
        # A key no schema lists is known past a test to be there, and what it holds is not.
        (
            (
                "c1 = look()\nif 'pos' in c1:\n    c2 = grasp(object_id=c1.pos.x)\n"
                "    return at\nelse:\n    return at"
            ),
            None,
        ),
        # One name two calls of two tools bind is read as neither's.
        (
            (
                "if at.object_id in ('obj_1',):\n    c1 = look()\n"
                "    c2 = grasp(object_id=c1.statu)\n    return at\nelse:\n"
                "    c1 = grasp(object_id=at.object_id)\n    return at"
            ),
            None,
        ),
    ],
)
def test_the_record_misread_may_be_an_item_or_an_input(source: str, said: str | None) -> None:
    record = _schema({"object_id": OBJECT})
    task = read_task("take", {"at": record}, record)
    notes = critique(source, _read(ITEMS, TAKE), task).notes
    named = [note.split("; ")[-1] for note in notes if " lists no " in note]
    assert named == ([] if said is None else [said])


def test_an_item_of_a_record_no_schema_lists_has_no_name_to_misread() -> None:
    acts = {"name": "act", "inputSchema": _schema({})}
    source = (
        "c1 = act()\nfor item in c1.found.seen:\n    c2 = grasp(object_id=item)\n"
        "    return c2.status\nstop(c1)"
    )
    notes = critique(source, _read(acts, TAKE), read_task("take", {}, DONE)).notes
    assert notes == ("refuted: c1.found.seen is a value the program holds (line 2)",)


# A plan kept out by what a search leaves unsaid.

MEASURE = _tool("measure", _schema({"label": TEXT}), _schema({"distance_m": METERS}), reads=True)
REACHED = _tool("reach", _schema({"distance_m": METERS}), _schema({"status": DONE}))


def _seen(*pairs: tuple[float, float]) -> list[dict[str, Any]]:
    return [
        call
        for read, passed in pairs
        for call in (
            {"tool": "measure", "arguments": {"label": "cup"}, "result": {"distance_m": read}},
            {"tool": "reach", "arguments": {"distance_m": passed}, "result": {"status": "done"}},
        )
    ]


def test_a_plan_mined_types_forbid_names_the_two_slots_they_part() -> None:
    tools = _read(MEASURE, REACHED)
    rounded = mine(_seen((0.3117, 0.31), (0.4288, 0.43)), tools)
    found = plan(tools, REACH, types=rounded)
    assert found.program is None
    assert (
        "; the calls seen show no value of measure.distance_m passed to reach.distance_m, so the "
        "`types` mined from them part the two: a call passing one on as it was read joins them"
    ) in str(found.reason)
    joined = mine(_seen((0.3117, 0.31), (0.4288, 0.4288)), tools)
    assert plan(tools, REACH, types=joined).strong
    assert "the calls seen" not in str(plan(_read(REACHED), REACH).reason)


def test_each_argument_types_part_from_all_a_task_holds_is_named_with_all_of_it() -> None:
    """A distance is the field of an input or a tool's, and a type joins it to one of them."""
    takes = _schema(dict.fromkeys(("after_m", "by_m", "to_m"), METERS), ["by_m", "to_m"])
    tools = _read(MEASURE, _tool("reach", takes, _schema({"status": DONE})))
    task = read_task("reach", {"label": TEXT, "far": _schema({"at_m": METERS})}, DONE)
    given: SlotKey = ("input", "far", ("at_m",))
    read: SlotKey = ("result", "measure", ("distance_m",))
    by: SlotKey = ("argument", "reach", ("by_m",))
    to: SlotKey = ("argument", "reach", ("to_m",))

    def named(path: str) -> str:
        return (
            f"; the calls seen show no value of far.at_m, measure.distance_m passed to {path}, so "
            "the `types` mined from them part the two: a call passing one on as it was read joins "
            "them"
        )

    cases: list[tuple[dict[SlotKey, int], str]] = [
        ({by: 3, to: 3}, named("reach.by_m") + named("reach.to_m")),
        ({by: 1, to: 3}, named("reach.to_m")),
        ({by: 1, to: 2}, ""),
    ]
    for joined, said in cases:
        types = Types({given: 1, read: 2, **joined})
        assert _reasons._typed_apart(tools, task, types) == said


CODE = {"code": {"type": "integer", "minimum": 5}}


@pytest.mark.parametrize(
    ("takes", "required", "task", "named"),
    [
        # `code` keeps the plan out in each, and only a distance has a value the types part it from.
        ({"distance_m": METERS}, ["code", "distance_m"], {}, True),
        ({"distance_m": METERS}, ["code"], {}, False),
        ({"distance_m": METERS}, ["code", "distance_m"], {"distance_m": 0.3}, False),
        ({}, ["code"], {}, False),
    ],
)
def test_types_are_blamed_of_a_required_argument_with_a_value_to_take(
    takes: dict[str, Any], required: list[str], task: dict[str, Any], *, named: bool
) -> None:
    reach = _tool("reach", _schema({**takes, **CODE}, required), _schema({"status": DONE}))
    tools = _read(MEASURE, reach)
    constants = {"reach": task} if task else {}
    asked = read_task("reach", {"label": TEXT}, DONE, constants=constants)
    types = mine(_seen((0.3117, 0.31), (0.4288, 0.43)), _read(MEASURE, REACHED))
    found = plan(tools, asked, types=types)
    assert found.program is None
    assert ("the calls seen" in str(found.reason)) == named


def test_types_that_let_one_value_in_are_not_blamed() -> None:
    reach = _tool("reach", _schema({"distance_m": METERS, **CODE}), _schema({"status": DONE}))
    tools = _read(MEASURE, {**MEASURE, "name": "scan"}, reach)
    calls = [
        call
        for passed in (0.31, 0.43)
        for call in (
            {"tool": "scan", "arguments": {"label": "cup"}, "result": {"distance_m": passed}},
            {"tool": "reach", "arguments": {"distance_m": passed}, "result": {"status": "done"}},
            {"tool": "measure", "arguments": {"label": "cup"}, "result": {"distance_m": 0.3117}},
        )
    ]
    types = mine(calls, tools)
    passed = ("argument", "reach", ("distance_m",))
    assert types.agree(("result", "scan", ("distance_m",)), passed)
    assert not types.agree(("result", "measure", ("distance_m",)), passed)
    found = plan(tools, REACH, types=types)
    assert found.program is None
    assert "the calls seen" not in str(found.reason)


CONFIRM = _tool(
    "confirm",
    _schema({"object_id": OBJECT, "action": {"enum": ["walk", "pick"]}}, ["object_id"]),
    _schema({"yes": {"type": "boolean"}}),
    reads=True,
)
ASKED: dict[str, Any] = {
    "name": "a grasp is confirmed",
    "initial": "unasked",
    "bad": ["refused"],
    "transitions": [
        {
            "from": "unasked",
            "tool": "confirm",
            "arguments": {"properties": {"action": {"const": "pick"}}, "required": ["action"]},
            "result": {"properties": {"yes": {"const": True}}, "required": ["yes"]},
            "to": "asked",
        },
        {"from": "unasked", "tool": "grasp", "to": "refused"},
    ],
}
WAITS = (
    "; policy a grasp is confirmed waits for a call to confirm that names action, an optional "
    "argument the search leaves out: the task may fix it among its `constants`, or read an input "
    "that fills it"
)


def test_a_plan_a_guard_on_an_optional_argument_keeps_out_names_it() -> None:
    tools, policy = _read(CONFIRM, TAKE), read_policy(ASKED)
    found = plan(tools, read_task("pick", {"obj": OBJECT}, DONE), policies=[policy])
    assert found.program is None
    assert str(found.reason).count(WAITS) == 1
    fixed = read_task("pick", {"obj": OBJECT}, DONE, constants={"confirm": {"action": "pick"}})
    told = plan(tools, fixed, policies=[policy])
    assert told.program is not None
    assert "action='pick'" in render(told.program)


def _asked(*more: dict[str, Any], **guard: Any) -> Policy:
    """Return the policy with the guard of its question ``guard``, and the transitions ``more``."""
    first, last = ASKED["transitions"]
    return read_policy({**ASKED, "transitions": [{**first, **guard}, *more, last]})


def _ordered(*transitions: dict[str, Any], name: str = ASKED["name"]) -> Policy:
    """Return the policy ``name`` of ``transitions``, in their order."""
    return read_policy({**ASKED, "name": name, "transitions": [*transitions]})


_ASKS = ASKED["transitions"]
NO = {"properties": {"yes": {"const": False}}, "required": ["yes"]}
PICK = {"properties": {"action": {"const": "pick"}}, "required": ["action"]}
AGAIN = [
    {"from": "unasked", "tool": "confirm", "arguments": PICK, "result": NO, "to": "declined"},
    {**ASKED["transitions"][0], "from": "declined"},
    {"from": "declined", "tool": "grasp", "to": "refused"},
]
ACTION = {"enum": ["walk", "pick"]}


@pytest.mark.parametrize(
    ("policy", "task", "times"),
    [
        (_asked(), {}, 1),
        # A question asked again from another state waits for the same argument.
        (_asked(*AGAIN), {}, 1),
        (_asked(), {"constants": {"confirm": {"action": "pick"}}}, 0),
        (_asked(), {"inputs": {"do": ACTION}, "reads": ["do"]}, 0),
        # An input the task does not say is read fills no optional argument.
        (_asked(), {"inputs": {"do": ACTION}}, 1),
        # The guard is met by a question that names no action.
        (_asked(arguments={"properties": {"action": {"const": "pick"}}}), {}, 0),
        # The question leads to a state that refuses the grasp as well.
        (_asked({"from": "declined", "tool": "grasp", "to": "refused"}, to="declined"), {}, 0),
        # A transition of a tool the library lacks, and one that opens no way, stand before it.
        (_ordered({"from": "unasked", "tool": "wave", "to": "refused"}, *_ASKS), {}, 1),
        (_ordered(*reversed(_ASKS)), {}, 1),
    ],
)
def test_an_optional_argument_is_named_once_and_only_where_nothing_gives_it(
    policy: Policy, task: dict[str, Any], times: int
) -> None:
    """`grasp` takes a code nothing gives, so there is no plan either way."""
    taken = _tool("grasp", _schema({"object_id": OBJECT, **CODE}), _schema({"status": DONE}))
    inputs = {"obj": OBJECT, **task.get("inputs", {})}
    rest = {name: value for name, value in task.items() if name != "inputs"}
    asked = read_task("pick", inputs, DONE, **rest)
    found = plan(_read(CONFIRM, taken), asked, policies=[policy])
    assert found.program is None
    assert str(found.reason).endswith("or take an input that fills it" + WAITS * times)


def test_each_policy_names_the_option_its_own_guard_waits_for() -> None:
    """A question names an action or a code, and the guard takes none with a code."""
    coded = _schema({"object_id": OBJECT, "action": ACTION, **CODE}, ["object_id"])
    either = {**CONFIRM, "inputSchema": {**coded, "anyOf": [PICK, {"required": ["code"]}]}}
    bare = {**_ASKS[0], "arguments": {"not": {"required": ["code"]}}}
    policies = [_ordered(bare, _ASKS[1], name=name) for name in ("a grasp is confirmed", "again")]
    taken = _tool("grasp", _schema({"object_id": OBJECT, **CODE}), _schema({"status": DONE}))
    asked = read_task("pick", {"obj": OBJECT}, DONE)
    found = plan(_read(either, taken), asked, policies=policies)
    assert str(found.reason).endswith(WAITS + WAITS.replace("a grasp is confirmed", "again"))


def test_no_option_is_named_of_a_required_argument_or_of_a_policy_that_refuses_nothing() -> None:
    required = {**CONFIRM, "inputSchema": {**CONFIRM["inputSchema"], "required": ["action"]}}
    coded = _tool("grasp", _schema({"object_id": OBJECT, **CODE}), _schema({"status": DONE}))
    task = read_task("pick", {"obj": OBJECT}, DONE)
    found = plan(_read(required, coded), task, policies=[_asked()])
    assert "waits for a call" not in str(found.reason)
    other = _tool("wave", _schema({}), _schema({"seen": OBJECT}))
    wave = {"from": "unasked", "tool": "wave", "to": "refused"}
    first = ASKED["transitions"][0]
    waves = read_policy({**ASKED, "transitions": [first, wave]})
    found = plan(_read(CONFIRM, coded, other), task, policies=[waves])
    assert "waits for a call" not in str(found.reason)


@pytest.mark.parametrize(
    ("field", "takes", "asked"),
    [
        # A field of another type lies there only where it holds no value, which is not asked.
        ({"type": "string", "pattern": "^[a-z]{300}$"}, {"type": "number"}, 0),
        ({"enum": ["north", "south"]}, {"type": "integer"}, 0),
        ({"type": "integer", "minimum": 3}, {"enum": ["north"]}, 0),
        # A member of the field that the argument refuses tells it.
        ({"type": "string", "pattern": "^lbl_[0-9]+$"}, OBJECT, 0),
        ({"type": "number"}, METERS, 0),
        # A member drawn lies there and another does not, and the set that lies there is asked.
        ({"type": "integer", "minimum": 0, "maximum": 1}, {"type": "number"}, 1),
        ({"enum": [1, "north"]}, {"type": ["string", "integer"]}, 1),
        # A field that may hold any value names no type, and its members tell it.
        (True, METERS, 0),
        # A list of several types names none.
        ({"const": 1, "type": "integer"}, {"enum": [1, "north"]}, 1),
    ],
)
def test_a_field_lies_in_an_argument_by_its_type_and_its_members_before_valgebra_is_asked(
    monkeypatch: pytest.MonkeyPatch, field: object, takes: dict[str, Any], asked: int
) -> None:
    tools = _read(
        _tool("tell", _schema({}), _schema({"one": field})),
        _tool("take", _schema({"x": takes}), DONE),
    )
    told, argument = tools["tell"], tools["take"].argument("x")
    questions = mock.Mock(side_effect=contracts.inside)
    monkeypatch.setattr(contracts, "inside", questions)
    lies = told.result("one").values.relation_to(argument.values) == "subset"
    assert told.fitting(argument) == ((("one",),) if lies else ())
    assert told.fitting(argument) == ((("one",),) if lies else ())
    assert (questions.call_count, lies) == (asked, asked == 1)


def test_no_member_is_drawn_of_a_field_of_another_type_than_the_argument_s() -> None:
    inner = _schema({"code": {"type": "string", "pattern": "^[a-z]{40}$"}})
    tools = _read(
        _tool("tell", _schema({}), _schema({"one": {"type": "object", **inner}})),
        _tool("take", _schema({"x": METERS, "way": {"enum": ["north", "south"]}}), DONE),
    )
    with mock.patch.object(contracts.Slot, "members", side_effect=AssertionError):
        assert tools["tell"].fitting(tools["take"].argument("x")) == ()
    # The text below the record is of the type a list of strings names, and is drawn.
    with (
        pytest.raises(AssertionError),
        mock.patch.object(contracts.Slot, "members", side_effect=AssertionError),
    ):
        tools["tell"].fitting(tools["take"].argument("way"))
    assert tools["tell"].fitting(tools["take"].argument("way")) == ()


def test_two_places_taking_different_fields_name_them_in_the_order_of_the_result() -> None:
    """The first place takes the last field alone, and the second each."""
    far = {"type": "number", "minimum": -1, "maximum": 5}
    tools = _read(
        _tool(
            "locate",
            _schema({"label": TEXT}),
            _schema({"a_m": METERS, "b_m": far, "c_m": METERS}),
            reads=True,
        ),
        _tool("reach", _schema({"to": METERS, "past": far}), _schema({"status": DONE})),
    )
    text = "c1 = locate(label=label)\nc2 = reach(to=c1.a_m, past=c1.a_m)\nreturn c2.status"
    either = (
        "alike: c1.c_m, passed to no call, is proven in place of c1.a_m at reach.to or reach.past"
    )
    assert critique(text, tools, REACH).notes == (
        "alike: c1.b_m, passed to no call, is proven in place of c1.a_m at reach.past",
        either,
    )


def test_a_field_fits_one_place_past_one_that_takes_no_other() -> None:
    fields = {"a_m": METERS, "b_m": {"type": "number"}}
    takes = _schema({"to": METERS, "past": fields["b_m"]})
    tools = _read(
        _tool("locate", _schema({"label": TEXT}), _schema(fields), reads=True),
        _tool("reach", takes, _schema({"status": DONE})),
    )
    text = "c1 = locate(label=label)\nc2 = reach(to=c1.a_m, past=c1.a_m)\nreturn c2.status"
    said = "alike: c1.b_m, passed to no call, is proven in place of c1.a_m at reach.past"
    assert critique(text, tools, REACH).notes == (said,)


def test_a_field_proven_in_place_of_two_is_named_for_each() -> None:
    tools = _read(
        _tool("locate", _schema({"label": TEXT}), _schema(dict.fromkeys(AXES, METERS)), reads=True),
        _tool("reach", _schema({"to": METERS, "past": METERS}), _schema({"status": DONE})),
    )
    text = "c1 = locate(label=label)\nc2 = reach(to=c1.x_m, past=c1.y_m)\nreturn c2.status"
    assert critique(text, tools, REACH).notes == (
        "alike: c1.z_m, passed to no call, is proven in place of c1.x_m at reach.to",
        "alike: c1.z_m, passed to no call, is proven in place of c1.y_m at reach.past",
        "alike: c1.x_m and c1.y_m are proven exchanged, at reach.to and reach.past",
    )


def test_two_arguments_given_one_field_are_named_beside_one_given_an_input() -> None:
    fields, takes = {"at_m": METERS}, {"label": TEXT, "past": METERS, "to": METERS}
    tools = _read(
        _tool("locate", _schema({"label": TEXT}), _schema(fields), reads=True),
        _tool("reach", _schema(takes), _schema({"status": DONE})),
    )
    text = (
        "c1 = locate(label=label)\nc2 = reach(label=label, past=c1.at_m, to=c1.at_m)\n"
        "return c2.status"
    )
    said = "alike: reach.past and reach.to are given one value, c1.at_m"
    assert critique(text, tools, REACH).notes == (said,)


def test_fields_of_two_results_are_exchanged_though_each_has_one_its_argument_takes() -> None:
    tools = _read(
        _tool("left", _schema({"label": TEXT}), _schema({"at_m": METERS}), reads=True),
        _tool("right", _schema({"label": TEXT}), _schema({"at_m": METERS}), reads=True),
        _tool("reach", _schema({"to": METERS, "past": METERS}), _schema({"status": DONE})),
    )
    text = (
        "c1 = left(label=label)\nc2 = right(label=label)\n"
        "c3 = reach(to=c1.at_m, past=c2.at_m)\nreturn c3.status"
    )
    said = "alike: c1.at_m and c2.at_m are proven exchanged, at reach.to and reach.past"
    assert critique(text, tools, REACH).notes == (said,)
