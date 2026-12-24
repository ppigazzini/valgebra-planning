"""A set a library names: read, tested by a program, walked, run, listed for a model and noted."""

from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st

from valgebra_planning.cli import main
from valgebra_planning.codemode import stubs
from valgebra_planning.contracts import Contract, Slot, read_contract, read_sets, read_task
from valgebra_planning.critic import ProgramError, critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.library import read_library
from valgebra_planning.meaning import findings
from valgebra_planning.program import Block, Branch, render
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
    assert checked.notes == ("refuted: sets.in_reach is a set the library names",)
    nested = FIELDS.replace("position.x in sets.inside", "position.x in sets.fence")
    checked = critique(nested, library.tools, library.problems[0].task, sets=library.sets)
    [refuted] = [link for link in checked.verification.links if link.verdict == "refuted"]
    assert (refuted.where, refuted.claim) == ("then", "sets.fence is a set the library names")
    # A library naming none reads the name as a tool's, as it reads every other.
    checked = critique(source, library.tools, library.problems[0].task)
    assert checked.notes == ("refuted: sets is a tool",)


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
    library = read_library(_library(folder, sets={"sets": sets}, **files))
    notes = [*vacuities(library), *findings(library)]
    return [(n.where, n.finding, n.certainty) for n in notes if n.where.startswith("set ")]


def test_check_notes_a_named_set_no_value_or_every_value_meets_and_a_keyword_misspelled(
    tmp_path: Path,
) -> None:
    named: Any = {
        "never": {"type": "string", "enum": [1]},
        "always": {},
        "near": {"type": "number", "maximun": 5},
        "kept": {"type": "number", "maximum": 5, "x-unit": "m"},
        "day": {"type": "string", "minLength": 1, "formatt": "date"},
        # valgebra leaves both open, `uniqueItems` and a step of 0.3 being the companion's own
        # tests: a value drawn shows the first holds one, and 1.5 the second leaves one out.
        "pair": {"$ref": "#/$defs/two", "$defs": {"two": TWO_APART}},
        "off step": {"not": {"type": "number", "multipleOf": 0.3, "minimum": 0.4, "maximum": 1.6}},
    }
    said = "its schema's `maximun` at / asserts nothing: its draft names no such keyword (maximum?)"
    assert _noted(named, tmp_path) == [
        ("set never", "no value meets it", "proven"),
        ("set always", "every JSON value meets it", "proven"),
        ("set near", said, "proven"),
    ]
    # Where the library asserts `format`, a keyword near it is likely one the author meant.
    tools = {"tools": TOOLS_JSON, "assertFormat": True}
    said = "its schema's `formatt` at / asserts nothing: its draft names no such keyword (format?)"
    assert ("set day", said, "proven") in _noted(named, tmp_path, tools=tools)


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
    assert main(["stubs", str(folder)]) == 0
    assert "if value in sets.within_reach" in capsys.readouterr().out
