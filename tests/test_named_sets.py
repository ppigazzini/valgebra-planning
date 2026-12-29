"""A set a library names: read, tested by a program, walked, run, listed for a model and noted."""

from __future__ import annotations

import asyncio
import inspect
import itertools
import json
import random
from collections.abc import Hashable
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from valgebra_planning._search import _named_tests, _Search
from valgebra_planning._valgebra import Sampler
from valgebra_planning.cells import Abstraction, abstract
from valgebra_planning.cli import main
from valgebra_planning.codemode import stubs
from valgebra_planning.contracts import Contract, Slot, read_contract, read_sets, read_task
from valgebra_planning.critic import ProgramError, critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.library import read_library
from valgebra_planning.meaning import findings
from valgebra_planning.planner import plan, predicates
from valgebra_planning.policy import read_policy
from valgebra_planning.program import Block, Branch, Ref, Return, render
from valgebra_planning.run import arun, run
from valgebra_planning.vacuity import vacuities
from valgebra_planning.verify import verify

WITHIN = {"type": "number", "minimum": -10, "maximum": 10}
POINT = {"type": "object", "properties": {"x": WITHIN, "y": WITHIN}, "required": ["x", "y"]}


def _reach(limit: float) -> dict[str, Any]:
    """The poses at most ``limit`` meters away whose position lies within the fence."""
    return {
        "type": "object",
        "properties": {"distance": {"type": "number", "maximum": limit}, "position": POINT},
        "required": ["distance", "position"],
    }


OBJECT_ID = {"object_id": {"type": "string"}}
TOOLS_JSON = [
    {
        "name": "pose",
        "inputSchema": {"type": "object", "properties": OBJECT_ID, "required": ["object_id"]},
        "outputSchema": {
            "type": "object",
            "properties": {
                "distance": {"type": "number"},
                "position": {
                    "type": "object",
                    "properties": {"x": {"type": "number"}, "y": {"type": "number"}},
                    "required": ["x", "y"],
                },
            },
            "required": ["distance", "position"],
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "walk",
        "inputSchema": {"type": "object", "properties": OBJECT_ID, "required": ["object_id"]},
        "outputSchema": {
            "type": "object",
            "properties": {"arrived": {"type": "boolean"}},
            "required": ["arrived"],
        },
    },
]
IN_REACH = {
    "name": "in reach",
    "initial": "unknown",
    "bad": ["refused"],
    "per": None,
    "transitions": [
        {"from": "unknown", "tool": "pose", "result": _reach(5), "to": "reachable"},
        {"from": "unknown", "tool": "walk", "to": "refused"},
    ],
}
TASK = {
    "name": "reach it",
    "inputs": OBJECT_ID,
    "goal": {"type": "boolean"},
    "policies": ["in reach"],
    "stops": {"pose": True},
}
SETS = {
    "within_reach": _reach(5),
    "within sight": _reach(6),
    "near": {"type": "number", "maximum": 5},
    "inside": WITHIN,
}


def _library(folder: Path, **files: Any) -> Path:
    """Write a library of a pose and a walk held to `IN_REACH`, a file changed or added."""
    held = {
        "tools": {"tools": TOOLS_JSON},
        "tasks": {"tasks": [TASK]},
        "policies": {"policies": [IN_REACH]},
        "sets": {"sets": SETS},
    }
    for name, document in (held | files).items():
        if document is not None:
            (folder / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    return folder


WHOLE = "c1 = pose(object_id=object_id)\nif {test}:\n    c2 = walk(object_id=object_id)\n"
WHOLE += "    return c2.arrived\nstop(c1)\n"
FIELDS = """\
c1 = pose(object_id=object_id)
if c1.distance in sets.near:
    if c1.position.x in sets.inside:
        if c1.position.y in sets.inside:
            c2 = walk(object_id=object_id)
            return c2.arrived
stop(c1)
"""


@pytest.mark.parametrize(
    ("source", "refuted"),
    [
        (WHOLE.replace("if {test}:\n    ", "").replace("\n    return", "\nreturn"), True),
        (WHOLE.format(test="c1 in sets.within_reach"), False),
        (WHOLE.format(test="not c1 not in sets.within_reach"), False),
        (WHOLE.format(test="c1 not in sets.within_reach"), True),
        (WHOLE.format(test='c1 in sets["within sight"]'), True),
        (FIELDS, False),
        (FIELDS.replace("c1.position.y", "c1.position.x"), True),
    ],
    ids=[
        "no-test",
        "the-whole-record",
        "negated-twice",
        "the-other-side",
        "a-set-wider-than-the-guard",
        "a-field-at-a-time",
        "a-field-left-out",
    ],
)
def test_a_program_testing_a_set_the_library_names_is_held_to_the_policy_past_it(
    source: str, tmp_path: Path, *, refuted: bool
) -> None:
    # The policy's guard and the library's set are two texts: the walk asks valgebra whether the
    # side a test holds on lies inside the guard, so a set that parts from it is no way past it.
    library = read_library(_library(tmp_path))
    (problem,) = library.problems
    body = source.removesuffix("stop(c1)\n") if "if " not in source else source
    checked = critique(
        body, library.tools, problem.task, policies=problem.policies, sets=library.sets
    )
    verdicts = {link.verdict for link in checked.verification.links}
    assert verdicts == ({"proven", "refuted"} if refuted else {"proven"})
    assert checked.weak is not refuted


def test_a_name_the_library_gives_no_set_is_refuted_naming_it(tmp_path: Path) -> None:
    library = read_library(_library(tmp_path))
    source = WHOLE.format(test="c1 in sets.in_reach")
    checked = critique(source, library.tools, library.problems[0].task, sets=library.sets)
    assert checked.notes == ("refuted: sets.in_reach is a set the library names (line 2)",)
    nested = FIELDS.replace("position.x in sets.inside", "position.x in sets.fence")
    checked = critique(nested, library.tools, library.problems[0].task, sets=library.sets)
    [refuted] = [link for link in checked.verification.links if link.verdict == "refuted"]
    assert (refuted.where, refuted.claim) == ("then", "sets.fence is a set the library names")
    # A library naming none reads the name as a tool's, as it reads every other.
    checked = critique(source, library.tools, library.problems[0].task)
    assert checked.notes == ("refuted: sets is a tool (line 2)",)


#: Schemas a set is named by and a value drawn from, nested and not, that overlap in part.
SCHEMAS = st.sampled_from(
    [
        True,
        False,
        {"type": "integer"},
        {"type": "number", "maximum": 5},
        {"type": "integer", "minimum": 3, "maximum": 9},
        {"enum": [1, "a", None]},
        {"type": "string", "pattern": "^a"},
        {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
        {"type": "object", "properties": {"n": {"maximum": 2}}},
        {"anyOf": [{"type": "null"}, {"type": "string", "maxLength": 2}]},
        {"not": {"type": "string"}},
    ]
)
VALUES = st.sampled_from([0, 1, 4, 7, 9.5, "a", "abc", "b", None, True, {}, {"n": 1}, {"n": 7}, []])
#: Programs testing a value, a loop's item and what a loop's body may end the run under.
PROGRAMS = [
    "c1 = get()\nif c1.v in {named}:\n    c2 = send(x=c1.v)\n    return c2\nstop(c1)\n",
    "c1 = get()\nif c1.v not in {named}:\n    c2 = send(x=c1.v)\n    return c2\nstop(c1)\n",
    (
        "c1 = get()\nfor item in c1.all:\n    if item in {named}:\n        stop(item)\n"
        "c2 = send(x=3)\nreturn c2\n"
    ),
]


@settings(max_examples=150, deadline=None)
# A body that may end the run under a test of the set leaves what follows under it, which a run
# reads off the verifier's walk: the constant sent after the loop breaks the rule.
@example(
    set_={"type": "integer", "minimum": 3, "maximum": 9},
    returned={"type": "integer"},
    taken={"type": "integer"},
    value=1,
    which=PROGRAMS[2],
)
@given(set_=SCHEMAS, returned=SCHEMAS, taken=SCHEMAS, value=VALUES, which=st.sampled_from(PROGRAMS))
def test_a_set_the_library_names_tests_as_an_argument_of_its_schema_does(
    set_: Any, returned: Any, taken: Any, value: Any, which: str
) -> None:
    """A name denotes the set its schema does, so a test of it is read as the test of a tool's
    argument of that schema, the type-case on one set (Castagna et al. 2022, §1): the walk gives
    each link one verdict and one counterexample, and a run takes one side."""
    fields = {"v": returned, "all": {"type": "array", "items": returned}}
    listed: list[dict[str, Any]] = [
        {
            "name": "get",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": fields, "required": [*fields]},
        },
        {
            "name": "send",
            "inputSchema": {"type": "object", "properties": {"x": taken}, "required": ["x"]},
            "outputSchema": {},
        },
        {"name": "holder", "inputSchema": {"type": "object", "properties": {"s": set_}}},
    ]
    contracts = {spec["name"]: read_contract(spec) for spec in listed}
    task, sets = read_task("t", {}, True), read_sets({"s": set_})
    rule = read_flow(
        {
            "name": "untold",
            "sources": ["get"],
            "sink": {"tool": "send", "argument": "x"},
            "implicit": True,
        }
    )
    named = read_program(which.format(named="sets.s"))
    argument = read_program(which.format(named="holder.s"))
    walked = verify(argument, contracts, task, flows=[rule])
    assert verify(named, contracts, task, flows=[rule], sets=sets) == walked
    # An argument is tested as an argument, whatever sets the library names beside it.
    beside = read_sets({"other": WITHIN})
    assert verify(argument, contracts, task, flows=[rule], sets=beside) == walked
    tools = {
        "get": lambda: {"v": value, "all": [value]},
        "send": lambda **_: "sent",
        "holder": lambda **_: None,
    }
    ran = run(named, contracts, task, {}, tools, flows=[rule], sets=sets)
    assert ran == run(argument, contracts, task, {}, tools, flows=[rule])
    assert ran == asyncio.run(arun(named, contracts, task, {}, tools, flows=[rule], sets=sets))


NEAR = {"type": "object", "properties": {"distance": {"maximum": 5}}, "required": ["distance"]}
FAR = {
    "type": "object",
    "properties": {"distance": {"exclusiveMinimum": 5}},
    "required": ["distance"],
}


def _rule(*moves: tuple[Any, ...], initial: str = "unknown") -> dict[str, Any]:
    """Return `in reach` moving from a state to one on a call, or on a result in a set."""
    transitions = [
        {"from": source, "tool": tool, "to": target}
        | ({"result": result[0]} if (result := more) else {})
        for source, tool, target, *more in moves
    ]
    return IN_REACH | {"initial": initial, "transitions": transitions}


#: `walk` is allowed past a pose nearer than 5 m, wherever it lies, or refused past one farther.
ALLOWED_NEAR = _rule(("unknown", "pose", "near", NEAR), ("unknown", "walk", "refused"))
REFUSED_FAR = _rule(
    ("asleep", "walk", "refused"),
    ("asleep", "pose", "awake"),
    ("awake", "pose", "far", FAR),
    ("far", "walk", "refused"),
    initial="asleep",
)
WALK_IN = "c1 = pose(object_id=object_id)\nif {test}:\n    c2 = walk({given})\n"
WALK_IN += "    return c2.arrived\nelse:\n    stop({left})"
WALK_OUT = "c1 = pose(object_id=object_id)\nif {test}:\n    stop({left})\nelse:\n"
WALK_OUT += "    c2 = walk({given})\n    return c2.arrived"


def _taking(**fields: Any) -> dict[str, Any]:
    """Return the tools, `walk` taking each of ``fields`` too."""
    pose, walk = json.loads(json.dumps(TOOLS_JSON))
    walk["inputSchema"]["properties"] |= fields
    walk["inputSchema"]["required"] += [*fields]
    return {"tools": [pose, walk]}


@pytest.mark.parametrize(
    ("policy", "named", "written"),
    [
        (IN_REACH, {"r": _reach(5)}, WALK_IN.format(test="c1 in sets.r", left="c1", given="{}")),
        (
            IN_REACH,
            {"a": _reach(1), "b": _reach(4), "c": _reach(5), "d": _reach(9)},
            WALK_IN.format(test="c1 in sets.c", left="c1", given="{}"),
        ),
        (
            IN_REACH,
            {"out of reach": {"not": _reach(5)}},
            WALK_OUT.format(test='c1 in sets["out of reach"]', left="c1", given="{}"),
        ),
        (
            ALLOWED_NEAR,
            {"near": {"type": "number", "maximum": 5}},
            WALK_IN.format(test="c1.distance in sets.near", left="c1.distance", given="{}"),
        ),
        (
            ALLOWED_NEAR,
            {"far": {"type": "number", "exclusiveMinimum": 5}},
            WALK_OUT.format(test="c1.distance in sets.far", left="c1.distance", given="{}"),
        ),
        (REFUSED_FAR, {"far": FAR}, WALK_OUT.format(test="c1 in sets.far", left="c1", given="{}")),
        (
            REFUSED_FAR,
            {
                "beyond": {"properties": {"distance": {"exclusiveMinimum": 2}}},
                "past": {"properties": {"distance": {"exclusiveMinimum": 3}}},
            },
            WALK_OUT.format(test="c1 in sets.past", left="c1", given="{}"),
        ),
        (
            REFUSED_FAR,
            {"near": NEAR},
            WALK_IN.format(test="c1 in sets.near", left="c1", given="{}"),
        ),
    ],
    ids=[
        "the-guard-itself",
        "the-widest-inside-the-guard",
        "what-the-guard-leaves",
        "a-field-s-set",
        "what-a-field-s-guard-leaves",
        "a-set-refused-past",
        "the-narrowest-holding-what-is-refused-past",
        "what-a-set-refused-past-leaves",
    ],
)
@pytest.mark.parametrize("taking", [{}, {"distance": {"type": "number"}}], ids=["object", "field"])
def test_a_plan_tests_a_result_against_the_set_that_settles_a_guard(
    policy: dict[str, Any],
    named: dict[str, Any],
    written: str,
    taking: dict[str, Any],
    tmp_path: Path,
) -> None:
    """A guard listing no members is tested by a set the library names, the widest that suffices
    (Polikarpova et al. 2016, §3.4), and the plan goes on from the side the policy allows."""
    folder = _library(
        tmp_path, tools=_taking(**taking), policies={"policies": [policy]}, sets={"sets": named}
    )
    library = read_library(folder)
    (problem,) = library.problems
    found = plan(library.tools, problem.task, policies=problem.policies, sets=library.sets)
    assert found.program is not None
    given = "".join(f", {field}=c1.{field}" for field in taking)
    assert render(found.program) == written.format("object_id=object_id" + given)
    checked = critique(
        render(found.program),
        library.tools,
        problem.task,
        policies=problem.policies,
        sets=library.sets,
    )
    assert checked.weak
    # Each example of what the stop leaves lies on the side it is on.
    (gap,), ((_, end),) = found.uncovered, [(1, _branch(found.program))]
    values = library.sets[end.argument].values
    assert gap.examples
    assert {values.is_valid(one) for one in gap.examples} == {gap.where == "then"}


def test_a_field_below_a_tested_result_is_passed_on_with_no_test_of_its_own(
    tmp_path: Path,
) -> None:
    """A pose in reach lies inside the fence, so past its test the position fills an argument of
    the fence's set, and is returned where the goal is that set."""
    folder = _library(tmp_path, tools=_taking(to=POINT, distance={"type": "number", "maximum": 5}))
    library = read_library(folder)
    task, policies = library.problems[0].task, library.problems[0].policies
    rules: dict[str, Any] = {"policies": policies, "sets": library.sets}
    found = plan(library.tools, task, **rules)
    assert found.program is not None
    given = "object_id=object_id, to=c1.position, distance=c1.distance"
    assert render(found.program) == WALK_IN.format(
        test="c1 in sets.within_reach", left="c1", given=given
    )
    # No argument takes a distance here, so the set alone brings it inside the goal: a bound of its
    # steps finds the return as a deeper one does, past a tool tried before that it cuts.
    pose, walk = TOOLS_JSON
    named = {"type": "object", "properties": OBJECT_ID, "required": ["object_id"]}
    look = walk | {"name": "look", "outputSchema": named}
    tools = {str(spec["name"]): read_contract(spec) for spec in (pose, walk, look)}
    short = {"type": "number", "maximum": 5}
    for depth in (2, 6):
        returned = plan(tools, read_task("t", OBJECT_ID, short), depth=depth, **rules)
        assert returned.program is not None
        assert render(returned.program) == (
            "c1 = pose(object_id=object_id)\nif c1 in sets.within_reach:\n"
            "    return c1.distance\nelse:\n    stop(c1)"
        )


def _fenced(root: dict[str, Any], anchored: dict[str, Any]) -> dict[str, Any]:
    """Return a set of poses nearer than 5 m whose position a dynamic reference names.

    It binds ``root`` where the pose is read whole, and ``anchored`` where the position is read
    apart from it.
    """
    holder = {
        "$id": "https://example.com/holder",
        "type": "object",
        "properties": {"distance": {"maximum": 5}, "position": {"$dynamicRef": "#node"}},
        "required": ["distance", "position"],
        "$defs": {"leaf": {"$dynamicAnchor": "node", **anchored}},
    }
    defined = {"holder": holder, "root": {"$dynamicAnchor": "node", **root}}
    return {"$id": "https://example.com/root", "$ref": "holder", "$defs": defined}


@pytest.mark.parametrize(
    ("root", "anchored", "fenced"),
    [(POINT, {"type": "object"}, True), ({"type": "object"}, POINT, False)],
    ids=["narrower-within-its-record", "wider-within-its-record"],
)
def test_a_field_below_a_tested_result_is_read_within_the_set(
    root: dict[str, Any], anchored: dict[str, Any], tmp_path: Path, *, fenced: bool
) -> None:
    """A position the set holds within the fence fills an argument of the fence's set, and one it
    leaves anywhere is tested first, whatever its schema denotes apart from the set."""
    sets = {"sets": {"r": _fenced(root, anchored)}}
    folder = _library(
        tmp_path, tools=_taking(to=POINT), policies={"policies": [ALLOWED_NEAR]}, sets=sets
    )
    library = read_library(folder)
    task, policies = library.problems[0].task, library.problems[0].policies
    beyond = {"distance": 1, "position": {"x": 99, "y": 0}}
    assert library.sets["r"].values.is_valid(beyond) is not fenced
    found = plan(library.tools, task, policies=policies, sets=library.sets)
    assert found.program is not None
    assert ("if c1.position in walk.to:" in render(found.program)) is not fenced
    checked = verify(found.program, library.tools, task, policies=policies, sets=library.sets)
    assert {link.verdict for link in checked.links} == {"proven"}


def _cut_by(cells: Abstraction) -> set[Hashable]:
    """Return the sets a library names that cut the cells."""
    names = [name for one in cells.predicates for name in one.names]
    return {name[1] for name in names if isinstance(name, tuple) and name[0] == "set"}


def test_the_cells_are_cut_by_each_named_set_whose_test_decides_a_guard() -> None:
    """A set wider than the guard decides it for the poses outside, one across its bound for none,
    and one of no pose is no test; a guard on a tool the library lacks is asked of no set."""
    across = {"properties": {"distance": {"minimum": 3, "maximum": 8}}}
    named = {"r": _reach(5), "wide": _reach(9), "across": across, "text": {"type": "string"}}
    contracts = {str(spec["name"]): read_contract(spec) for spec in TOOLS_JSON}
    policy = read_policy(
        _rule(
            ("unknown", "pose", "reachable", _reach(5)),
            ("unknown", "gone", "reachable", NEAR),
            ("unknown", "walk", "refused"),
        )
    )
    task = read_task("t", OBJECT_ID, {"type": "boolean"})
    cells = abstract(predicates(contracts, task, [policy], sets=read_sets(named)))
    assert _cut_by(cells) == {"r", "wide"}


def test_a_result_no_schema_describes_is_tested_by_no_named_set() -> None:
    """A tool declaring no output holds a program no value to test, whatever its guard reads."""
    pose, walk = TOOLS_JSON
    undeclared = {key: value for key, value in pose.items() if key != "outputSchema"}
    contracts = {str(spec["name"]): read_contract(spec) for spec in (undeclared, walk)}
    policy = read_policy(_rule(("unknown", "pose", "near", NEAR), ("unknown", "walk", "refused")))
    assert _named_tests(contracts, [policy], read_sets({"near": NEAR})) == {"pose": (), "walk": ()}


def test_two_names_of_one_set_come_before_a_set_neither_holds() -> None:
    """A set is wider than another where it holds it and more, so naming one set twice puts it
    after none it does not lie in."""
    nearer = {"properties": {"distance": {"maximum": 3}}}
    west = {"properties": {"distance": {"maximum": 4}, "position": {"properties": {"x": {}}}}}
    west["properties"]["position"]["properties"]["x"] = {"maximum": 0}
    named = {"a": nearer, "b": nearer, "c": west}
    contracts = {str(spec["name"]): read_contract(spec) for spec in TOOLS_JSON}
    policy = read_policy(_rule(("unknown", "pose", "near", NEAR), ("unknown", "walk", "refused")))
    tests = _named_tests(contracts, [policy], read_sets(named))["pose"]
    assert [test.slot.path[0] for test in tests] == ["a", "b", "c"]


@pytest.mark.parametrize(
    ("guard", "test"),
    [
        ({"type": "object"}, None),
        ({"properties": {"distance": {"enum": [1, 2]}}}, "if c1.distance in (1, 2,):"),
    ],
    ids=["a-guard-every-result-meets", "a-guard-listing-members"],
)
def test_a_guard_told_with_no_named_set_is_tested_against_none(
    guard: dict[str, Any], test: str | None, tmp_path: Path
) -> None:
    policy = _rule(("unknown", "pose", "near", guard), ("unknown", "walk", "refused"))
    named = {"sets": {"these": guard, "near": NEAR}}
    library = read_library(_library(tmp_path, policies={"policies": [policy]}, sets=named))
    task, policies = library.problems[0].task, library.problems[0].policies
    found = plan(library.tools, task, policies=policies, sets=library.sets)
    assert found.program is not None
    written = [line for line in render(found.program).splitlines() if line.startswith("if ")]
    assert written == ([test] if test else [])
    # No cell is cut by a set no test is written of.
    assert not _cut_by(found.abstraction)


def test_a_guard_listing_the_members_of_a_key_a_result_may_lack_is_tested_by_a_named_set(
    tmp_path: Path,
) -> None:
    """No field is held to list the members of, so the set the library names tests the result."""
    pose, walk = json.loads(json.dumps(TOOLS_JSON))
    pose["outputSchema"]["properties"]["said"] = {"enum": ["yes", "no"]}
    guard = {"properties": {"said": {"const": "yes"}}, "required": ["said"]}
    policy = _rule(("unknown", "pose", "near", guard), ("unknown", "walk", "refused"))
    files: dict[str, Any] = {"policies": {"policies": [policy]}, "sets": {"sets": {"yes": guard}}}
    library = read_library(_library(tmp_path, tools={"tools": [pose, walk]}, **files))
    task, policies = library.problems[0].task, library.problems[0].policies
    assert plan(library.tools, task, policies=policies).program is None
    found = plan(library.tools, task, policies=policies, sets=library.sets)
    assert found.program is not None
    given = "object_id=object_id"
    assert render(found.program) == WALK_IN.format(test="c1 in sets.yes", left="c1", given=given)


@pytest.mark.parametrize(
    ("named", "guards", "tests"),
    [
        ({"five": NEAR, "one": {"properties": {"distance": {"maximum": 1}}}}, ("five", "one"), ""),
        ({"short": {"type": "number", "maximum": 5}}, ("distance", "x"), "short"),
    ],
    ids=["two-sets-of-one-result", "one-set-of-two-fields"],
)
def test_each_guard_on_a_result_is_tested_by_the_set_deciding_it(
    named: dict[str, Any], guards: tuple[str, str], tests: str
) -> None:
    """`walk` waits on one guard and `drive` on the other, and a plan toward the result of each
    tests its own."""
    pose, walk = TOOLS_JSON
    drove = {"type": "object", "properties": {"drove": {"type": "null"}}, "required": ["drove"]}
    specs = [pose, walk, walk | {"name": "drive", "outputSchema": drove}]
    contracts = {str(spec["name"]): read_contract(spec) for spec in specs}
    short = {"type": "number", "maximum": 5}
    fields = {
        "distance": {"properties": {"distance": short}},
        "x": {"properties": {"position": {"properties": {"x": short}}}},
    }
    policies = []
    for tool, guard in zip(("walk", "drive"), guards, strict=True):
        allowed = ("unknown", "pose", "near", (named | fields)[guard])
        policies.append(read_policy(_rule(allowed, ("unknown", tool, "refused")) | {"name": tool}))
    written = ["c1.distance in sets.short", "c1.position.x in sets.short"]
    if not tests:
        written = [f"c1 in sets.{guard}" for guard in guards]
    for goal, test in zip(({"type": "boolean"}, {"type": "null"}), written, strict=True):
        task = read_task("t", OBJECT_ID, goal)
        found = plan(contracts, task, policies=policies, sets=read_sets(named))
        assert found.program is not None
        assert f"if {test}:\n" in render(found.program)


def test_a_test_of_a_named_set_narrows_the_fields_below_the_value_it_tests() -> None:
    """The cells each side leaves: the pose's position within the fence where the pose lies in the
    set, and as it was on the other side and in another pose."""
    contracts = {str(spec["name"]): read_contract(spec) for spec in _taking(to=POINT)["tools"]}
    fenced = {"properties": {"position": POINT}}
    task = read_task("t", OBJECT_ID, {"type": "boolean"})
    inside_first = _rule(("unknown", "pose", "in", fenced), ("unknown", "walk", "refused"))
    policies = [read_policy(IN_REACH), read_policy(inside_first)]
    sets = read_sets({"r": _reach(5), "fence": POINT})
    cut = abstract(predicates(contracts, task, policies, sets=sets))
    search = _Search(contracts, cut, frozenset(), sets=sets)
    whole, place, far = (), ("position",), ("distance",)
    paths = {path: search.cells_of(("result", "pose", *path)) for path in (whole, place)}
    paths[far] = search.cells_of(("argument", "pose", "object_id"))
    held = {Ref(pose, path): cells for pose in ("c1", "c2") for path, cells in paths.items()}
    ended = Block((), Return(Ref("c1")))
    inside = search.cells_of(("argument", "walk", "to")) & paths[place]
    assert inside < paths[place]

    then, otherwise = search.narrowed_by(Branch(Ref("c1"), "sets", "r", ended, ended), held)
    assert then.pop(Ref("c1", far)) == frozenset()
    assert then == {Ref("c1"): search.cells_of(("set", "r")), Ref("c1", place): inside}
    assert otherwise == {Ref("c1"): paths[whole] - then[Ref("c1")]}

    field = Ref("c1", place)
    then, otherwise = search.narrowed_by(Branch(field, "sets", "fence", ended, ended), held)
    assert (then, otherwise) == ({field: inside}, {field: paths[place] - inside})


@pytest.mark.parametrize(
    ("named", "guard", "below"),
    [
        ({"r": _reach(5)}, _reach(5), {(), ("position",)}),
        ({"fence": POINT}, {"properties": {"position": POINT}}, {("position",)}),
    ],
    ids=["the-result", "a-field"],
)
def test_the_steps_left_count_a_field_below_a_value_a_named_set_tests(
    named: dict[str, Any], guard: dict[str, Any], below: set[tuple[str, ...]]
) -> None:
    """A test of the value may bring each field below it into the goal, a step after the call."""
    contracts = {str(spec["name"]): read_contract(spec) for spec in TOOLS_JSON}
    policies = [
        read_policy(_rule(("unknown", "pose", "in", guard), ("unknown", "walk", "refused")))
    ]
    task, sets = read_task("t", OBJECT_ID, POINT), read_sets(named)
    cut = abstract(predicates(contracts, task, policies, sets=sets))
    search = _Search(contracts, cut, frozenset(), sets=sets)
    search.named = _named_tests(contracts, policies, sets)
    pose = contracts["pose"]
    paths = [path for path, _ in search.given(pose)]
    told = {path for path, (_, one) in zip(paths, search.tool(pose).fields, strict=True) if one}
    assert told == below


def test_a_return_a_named_set_brings_inside_the_first_goal_is_said_to_reach_it() -> None:
    """A task wants a point within the fence, and takes any where it gets none."""
    contracts = {str(spec["name"]): read_contract(spec) for spec in TOOLS_JSON}
    task = read_task("t", OBJECT_ID, POINT, fallbacks=[{"type": "boolean"}])
    sets = read_sets({"r": _reach(5)})
    found = plan(contracts, task, policies=[read_policy(IN_REACH)], sets=sets)
    assert found.program is not None
    assert "    return c1.position\n" in render(found.program)
    assert found.preferred


def test_a_plan_is_strong_where_a_named_set_tells_both_sides_apart(tmp_path: Path) -> None:
    pose, walk = TOOLS_JSON
    tools = {"tools": [pose, walk, walk | {"name": "drive"}]}
    both = _rule(
        ("unknown", "pose", "near", _reach(5)),
        ("unknown", "pose", "far", {"not": _reach(5)}),
        *((source, tool, "refused") for source, tool in [("unknown", "walk"), ("far", "walk")]),
        *((source, tool, "refused") for source, tool in [("unknown", "drive"), ("near", "drive")]),
    )
    found = {}
    for name, schema in (("near", _reach(5)), ("far", {"not": _reach(5)}), ("less", _reach(3))):
        policies = {"policies": [both]}
        folder = _library(tmp_path, tools=tools, policies=policies, sets={"sets": {name: schema}})
        library = read_library(folder)
        task, policies = library.problems[0].task, library.problems[0].policies
        for weak in (False, True):
            planned = plan(library.tools, task, policies=policies, sets=library.sets, weak=weak)
            found[name, weak] = planned.program and (planned.strong, render(planned.program))
    program = (
        "c1 = pose(object_id=object_id)\nif c1 in sets.{}:\n    c2 = {}(object_id=object_id)\n"
        "    return c2.arrived\nelse:\n    c2 = {}(object_id=object_id)\n    return c2.arrived"
    )
    assert found["near", False] == (True, program.format("near", "walk", "drive"))
    assert found["far", False] == (True, program.format("far", "drive", "walk"))
    # Outside a set smaller than the guard a pose may still be near, which `drive` is refused past.
    assert found["less", False] is None
    assert found["less", True] == (
        False,
        WALK_IN.format(test="c1 in sets.less", left="c1", given="object_id=object_id"),
    )


ANSWERS = ("yes", "no", 1, None)


@pytest.mark.parametrize("elsewhere", [False, True], ids=["stops", "goes-on-elsewhere"])
@pytest.mark.parametrize(
    "listed",
    [some for many in range(1, len(ANSWERS)) for some in itertools.combinations(ANSWERS, many)],
    ids=str,
)
def test_a_guard_a_named_set_tests_is_planned_as_the_one_listing_its_members(
    listed: tuple[Any, ...], *, elsewhere: bool
) -> None:
    """A guard under an ``allOf`` lists no members the search reads and denotes the set it did, so
    tested by a set the library names it is planned as the listing is, and by the set of the other
    answers with its sides changed over."""
    pose, walk = TOOLS_JSON
    answered = {
        "type": "object",
        "properties": {"said": {"enum": [*ANSWERS]}},
        "required": ["said"],
    }
    specs = [pose | {"name": "ask", "inputSchema": {"type": "object"}, "outputSchema": answered}]
    specs += [walk | {"inputSchema": {"type": "object"}}]
    specs += [specs[-1] | {"name": "wait"}] if elsewhere else []
    contracts = {str(spec["name"]): read_contract(spec) for spec in specs}
    task = read_task("t", {}, {"type": "boolean"})
    others = [one for one in ANSWERS if one not in listed]
    members = {"properties": {"said": {"enum": [*listed]}}}
    refused = [("unknown", "walk", "refused"), ("unknown", "wait", "refused")][: 1 + elsewhere]
    found = []
    for guard, named in (
        (members, {}),
        ({"allOf": [members]}, {"these": {"enum": [*listed]}}),
        ({"allOf": [members]}, {"others": {"enum": others}}),
    ):
        spec = _rule(("unknown", "ask", "said", guard), *refused)
        sets = read_sets(named)
        planned = plan(contracts, task, policies=[read_policy(spec)], sets=sets)
        assert planned.program is not None
        end = _branch(planned.program)
        sides = [render(end.then), render(end.otherwise)]
        examples = {one for gap in planned.uncovered for one in gap.examples}
        found.append((planned.strong, sides[::-1] if "others" in named else sides, examples))
    assert found[0] == found[1] == found[2]


def test_a_reason_names_a_guard_no_named_set_settles_the_side_a_call_waits_on(
    tmp_path: Path,
) -> None:
    """A set wider than the guard proves poses outside it unmet, and none met."""
    met = "refuses walk in unknown and allows it past a guard on a result of pose"
    unmet = "allows walk in awake and refuses it past a guard on a result of pose"
    said = (
        "; policy in reach {} that lists no members and no set the library names proves {}, which "
        "the search takes possibly at most, where a program written elsewhere may test it"
    )
    for policy, named, clause in (
        (IN_REACH, {}, said.format(met, "met")),
        (IN_REACH, {"wide": _reach(9)}, said.format(met, "met")),
        (REFUSED_FAR, {}, said.format(unmet, "unmet")),
        (REFUSED_FAR, {"near": NEAR}, None),
        (IN_REACH, {"r": _reach(5)}, None),
    ):
        folder = _library(tmp_path, policies={"policies": [policy]}, sets={"sets": named})
        library = read_library(folder)
        task, policies = library.problems[0].task, library.problems[0].policies
        found = plan(library.tools, task, policies=policies, sets=library.sets, depth=1)
        assert (found.program, found.reason is not None) == (None, True)
        assert (found.reason or "").endswith(clause or "within the bound of 1") or clause is None
        assert clause is not None or "possibly at most" not in (found.reason or "")


def test_a_reason_names_no_guard_on_a_tool_the_library_lacks() -> None:
    contracts = {str(spec["name"]): read_contract(spec) for spec in TOOLS_JSON}
    policy = read_policy(_rule(("unknown", "gone", "near", NEAR), ("unknown", "walk", "refused")))
    task = read_task("t", OBJECT_ID, {"type": "boolean"})
    found = plan(contracts, task, policies=[policy], depth=2)
    assert (found.program, found.reason is not None) == (None, True)
    assert "possibly at most" not in (found.reason or "")


def _contracts(*names: str) -> dict[str, Contract]:
    schema = {"type": "object", "properties": {"to": {"type": "string"}}}
    return {name: read_contract({"name": name, "inputSchema": schema}) for name in names}


def test_a_tool_named_sets_is_refused_where_the_library_names_a_set(tmp_path: Path) -> None:
    said = "a tool is named 'sets', and a program reads sets.near, a set the library names"
    contracts, sets = _contracts("sets"), read_sets({"near": WITHIN})
    task = read_task("t", {"x": WITHIN}, WITHIN)
    program = read_program("return x\n", ["x"])
    asked = [
        lambda: verify(program, contracts, task, sets=sets),
        lambda: run(program, contracts, task, {"x": 1}, {}, sets=sets),
        lambda: asyncio.run(arun(program, contracts, task, {"x": 1}, {}, sets=sets)),
        lambda: plan(contracts, task, sets=sets),
        lambda: stubs(contracts, sets),
        lambda: read_library(
            _library(
                tmp_path,
                tools={"tools": [*TOOLS_JSON, {"name": "sets", "inputSchema": {"type": "object"}}]},
                sets={"sets": {"near": WITHIN}},
            )
        ),
    ]
    for ask in asked:
        with pytest.raises(ValueError, match=f"^{said}$"):
            ask()
    # A library naming none keeps the tool, its argument tested as any other.
    text = "if x in sets.to:\n    return x\nstop(x)\n"
    held_task = read_task("t", {"x": {"type": "string"}}, True)
    held = critique(text, contracts, held_task)
    assert held.accepted
    assert held.verification.count("proven") == 1
    assert run(held.program, contracts, held_task, {"x": "a"}, {}).value == "a"
    assert "def sets(" in stubs(contracts)


def test_a_library_names_no_set_where_the_file_is_absent_or_its_object_empty(
    tmp_path: Path,
) -> None:
    folder = _library(tmp_path, sets=None)
    assert read_library(folder).sets == {}
    (folder / "sets.json").write_text('{"sets": {}}', encoding="utf-8")
    assert read_library(folder, every_rule=False).sets == {}


@pytest.mark.parametrize(
    ("document", "error", "said"),
    [
        (
            {},
            ValueError,
            "sets.json holds no 'sets', an empty object where there is none",
        ),
        (
            {"set": {}},
            ValueError,
            "sets.json: 'set' is no key it reads; it reads sets",
        ),
        (
            {"sets": []},
            TypeError,
            "sets.json: at sets: expected dict, got [] [dict_type]",
        ),
        (
            {"sets": {"near": 5}},
            TypeError,
            None,
        ),
        (
            {"sets": {"near": {"$ref": "#/$defs/none"}}},
            ValueError,
            None,
        ),
    ],
    ids=["no-key", "another-key", "a-list", "a-number-for-a-schema", "an-unread-schema"],
)
def test_a_file_naming_sets_another_way_is_refused_naming_it(
    document: Any, error: type[Exception], said: str | None, tmp_path: Path
) -> None:
    with pytest.raises(error, match=r"sets(\.json|\.near: )") as raised:
        read_library(_library(tmp_path, sets=document))
    assert said is None or str(raised.value) == said


def test_a_file_of_a_list_naming_none_says_to_write_an_empty_list(tmp_path: Path) -> None:
    said = "^tasks.json holds no 'tasks', an empty list where there is none$"
    with pytest.raises(ValueError, match=said):
        read_library(_library(tmp_path, tasks={}))


def test_a_named_set_is_a_slot_no_call_fills_read_against_its_own_document() -> None:
    schema = {"$ref": "#/$defs/day", "$defs": {"day": {"type": "string", "format": "date"}}}
    day = read_sets({"day": schema})["day"]
    assert (day.tool, day.path, day.required, day.asserted) == ("sets", ("day",), False, False)
    assert day.root is day.schema is schema
    assert day.values.is_valid("soon")


def test_a_named_set_reads_format_as_its_library_does(tmp_path: Path) -> None:
    dated = {"sets": {"day": {"type": "string", "format": "date"}}}
    folder = _library(tmp_path, sets=dated)
    assert read_library(folder).sets["day"].values.is_valid("soon")
    _library(folder, sets=dated, tools={"tools": TOOLS_JSON, "assertFormat": True})
    day = read_library(folder).sets["day"]
    assert day.asserted
    assert [day.values.is_valid(text) for text in ("soon", "2026-12-24")] == [False, True]


def _branch(program: Block) -> Branch:
    assert isinstance(program.end, Branch)
    return program.end


@pytest.mark.parametrize(
    ("name", "written"),
    [("near", "sets.near"), ("within sight", 'sets["within sight"]'), ("from", 'sets["from"]')],
)
def test_a_test_of_a_named_set_renders_as_written_and_reads_back(name: str, written: str) -> None:
    text = f"if x in {written}:\n    return x\nelse:\n    stop(x)"
    program = read_program(text, ["x"])
    assert (_branch(program).tool, _branch(program).argument) == ("sets", name)
    assert render(program) == text
    # Python reads `sets` off an input of that name, so the set is read off the tools module.
    with pytest.raises(ProgramError, match="line 1: sets is a task input"):
        read_program(text, ["x", "sets"])
    apart = render(program, held=["x", "sets"])
    assert apart.startswith(f"if x in tools.{written}:")
    assert read_program(apart, ["x", "sets"]) == program


def test_a_program_binding_the_name_sets_are_read_off_is_refused() -> None:
    for written in ("sets.near", 'sets["within sight"]'):
        text = f"sets = pose(object_id=x)\nif x in {written}:\n    return x\nstop(x)\n"
        with pytest.raises(ProgramError, match="line 2: sets is a name the program binds"):
            read_program(text, ["x"])


def test_the_stubs_list_each_named_set_with_the_test_a_program_writes() -> None:
    schemas = {"near": {"type": "string", "pattern": '^\\d"""$'}, 'a"""\U0001f600': True}
    contracts = _contracts("send")
    text = stubs(contracts, read_sets(schemas))
    namespace: dict[str, Any] = {}
    exec(compile(text, "<stubs>", "exec", dont_inherit=True), namespace)  # noqa: S102
    doc = inspect.cleandoc(namespace["sets"].__doc__)
    assert doc.startswith("Sets to test a value against, beside a tool's arguments.\n\n")
    written = f"as JSON Schema: {json.dumps(schemas['near'], sort_keys=True)}"
    assert f"`if value in sets.near:`, {written}" in doc
    # Listed by name, each written as Python spells it; three quotes would end the docstring.
    assert """sets['a\\"\\"\\"\U0001f600']""" in doc
    assert doc.index("sets[") < doc.index("sets.near")
    # The sets stand before the tools, and a library naming none has no class of them.
    assert text.index("class sets") < text.index("def send")
    assert stubs(contracts, {}) == stubs(contracts)
    assert "class sets" not in stubs(contracts)


TWO_APART = {"type": "array", "uniqueItems": True, "minItems": 2}


def _noted(sets: dict[str, Slot], folder: Path, **files: Any) -> list[tuple[str, str, str]]:
    """Return what `check` says of each set but which of them no test parts
    (`tests/test_set_findings.py`)."""
    library = read_library(_library(folder, sets={"sets": sets}, **files))
    notes = [n for n in (*vacuities(library), *findings(library)) if n.where.startswith("set ")]
    said = [(note.where, note.finding, note.certainty) for note in notes]
    return [one for one in said if not one[1].startswith("a test of it parts no value")]


def test_check_notes_a_named_set_no_value_or_every_value_meets_and_a_keyword_misspelled(
    tmp_path: Path,
) -> None:
    named: Any = {
        "never": {"type": "string", "enum": [1]},
        "always": {},
        "near": {"type": "number", "maximun": 5},
        "inside": {"type": "object", "properties": {"x": {"maximun": 5}}},
        "kept": {"type": "number", "maximum": 5, "x-unit": "m"},
        "day": {"type": "string", "minLength": 1, "formatt": "date"},
        # valgebra leaves both open, `uniqueItems` and a step of 0.3 being the companion's own
        # tests: a value drawn shows the first holds one, and 1.5 the second leaves one out.
        "pair": {"$ref": "#/$defs/two", "$defs": {"two": TWO_APART}},
        "off step": {"not": {"type": "number", "multipleOf": 0.3, "minimum": 0.4, "maximum": 1.6}},
    }
    said = "its `maximun` at {} asserts nothing: its draft names no such keyword (maximum?)"
    assert _noted(named, tmp_path) == [
        ("set never", "no value meets it", "proven"),
        ("set always", "every JSON value meets it", "proven"),
        ("set near", said.format("/"), "proven"),
        ("set inside", said.format("/properties/x"), "proven"),
    ]
    # Where the library asserts `format`, a keyword near it is likely one the author meant.
    tools = {"tools": TOOLS_JSON, "assertFormat": True}
    said = "its `formatt` at / asserts nothing: its draft names no such keyword (format?)"
    assert ("set day", said, "proven") in _noted(named, tmp_path, tools=tools)


def test_check_notes_a_keyword_a_named_set_s_draft_ignores(tmp_path: Path) -> None:
    """A set of draft 7 is its `$ref` alone, so it holds 9 whatever maximum is beside it."""
    near = {"$ref": "#/definitions/far", "maximum": 5, "definitions": {"far": {"type": "number"}}}
    older: Any = {"near": {"$schema": "http://json-schema.org/draft-07/schema#", **near}}
    said = "its `maximum` at / asserts nothing: its draft ignores it there"
    assert _noted(older, tmp_path) == [("set near", said, "proven")]
    later: Any = {"near": near}
    assert _noted(later, tmp_path) == []


def test_the_command_line_holds_a_program_to_the_sets_its_library_names(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    program = tmp_path / "program.py"
    program.write_text(WHOLE.format(test="c1 in sets.within_reach"), encoding="utf-8")
    folder = tmp_path / "library"
    folder.mkdir()
    _library(folder)
    assert main(["critique", str(folder), "--task", "reach it", str(program)]) == 1
    assert "5 of 5 links proven" in capsys.readouterr().out
    assert main(["plan", str(folder)]) == 0
    planned = capsys.readouterr().out
    assert "if c1 in sets.within_reach:" in planned
    assert "weak; 5 of 5 links proven" in planned
    assert main(["stubs", str(folder)]) == 0
    assert "if value in sets.within_reach" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("older", "current"),
    [
        (
            {"type": "integer", "minimum": 0, "exclusiveMinimum": True, "maximum": 2},
            {"type": "integer", "exclusiveMinimum": 0, "maximum": 2},
        ),
        (
            {"items": [{"enum": [1]}, {"$ref": "#/definitions/n"}], "additionalItems": False}
            | {"type": "array", "minItems": 2, "definitions": {"n": {"enum": [2, 3]}}},
            {"prefixItems": [{"enum": [1]}, {"$ref": "#/$defs/n"}], "items": False}
            | {"type": "array", "minItems": 2, "$defs": {"n": {"enum": [2, 3]}}},
        ),
        (
            {"$ref": "#/definitions/n", "definitions": {"n": {"enum": ["a", "b"]}}, "enum": ["b"]},
            {"$ref": "#/$defs/n", "$defs": {"n": {"enum": ["a", "b"]}}},
        ),
    ],
    ids=["bound", "tuple", "members"],
)
def test_a_set_an_older_draft_writes_is_read_as_that_draft(
    older: dict[str, Any], current: dict[str, Any]
) -> None:
    """Draft 4 excludes a bound by a flag beside it and lists a tuple's items under `items`, and
    reads no keyword beside a `$ref`, so what a slot lists, draws and opens is read from the schema
    upgraded, against that schema as its document."""
    dated = {"$schema": "http://json-schema.org/draft-04/schema#", **older}
    one, other = (read_sets({"n": schema})["n"] for schema in (dated, current))
    assert one.values.relation_to(other.values) == other.values.relation_to(one.values) == "subset"
    assert one.members() == other.members()
    assert one.listed() == other.listed()
    assert one.alternatives() == other.alternatives()
    drawn = [Sampler(slot.root, random.Random(0)).draw(slot.schema, 8) for slot in (one, other)]
    assert drawn[0] == drawn[1]
    assert all(map(one.values.is_valid, drawn[0]))
