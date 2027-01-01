from __future__ import annotations

import ast
import dataclasses
import importlib.util
import inspect
import json
from pathlib import Path
from types import ModuleType
from typing import Any, Literal

import pytest
from hypothesis import given
from hypothesis import strategies as st

from valgebra_planning import codemode
from valgebra_planning.codemode import PREAMBLE, feedback, repair, stub, stubs
from valgebra_planning.contracts import read_contract, read_sets, read_task
from valgebra_planning.critic import Critique, ProgramError, critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.library import read_library
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.program import (
    SETS,
    Block,
    Branch,
    Call,
    Ref,
    Return,
    Stop,
    alias,
    aliases,
    named,
    render,
)

EXAMPLE = Path(__file__).parent.parent / "examples" / "parcels"
LISTING = json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))["tools"]
TOOLS = {contract.name: contract for contract in map(read_contract, LISTING)}
SETTLE = next(
    read_task(spec["name"], spec["inputs"], spec["goal"])
    for spec in json.loads((EXAMPLE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    if spec["name"] == "settle a parcel"
)
NAIVE = (
    "c1 = find_parcel(tracking=tracking)\n"
    "c2 = book_return(parcel_id=c1.parcel.parcel_id, state=c1.parcel.state, "
    "weight_g=c1.parcel.weight_g)\n"
    "return c2.label_id\n"
)


def test_the_stubs_are_python_and_carry_each_tool_s_own_schemas() -> None:
    text = stubs(TOOLS)
    module = ast.parse(text)
    functions = {node.name: node for node in module.body if isinstance(node, ast.FunctionDef)}
    assert set(TOOLS) <= set(functions)
    for tool in LISTING:
        doc = ast.get_docstring(functions[tool["name"]]) or ""
        written = doc.split("Arguments, as JSON Schema: ", 1)[1].split("\n", 1)[0]
        assert json.loads(written) == tool["inputSchema"]


def _stubs_of(schema: dict[str, Any]) -> str:
    """The stubs of a tool `t` taking one argument `x` of `schema`."""
    tool = read_contract(
        {
            "name": "t",
            "inputSchema": {"type": "object", "properties": {"x": schema}, "required": ["x"]},
        }
    )
    return stubs({"t": tool})


def _signature(schema: dict[str, Any]) -> str:
    """The stub's signature line for a tool taking one argument `x` of `schema`."""
    return _stubs_of(schema).split("def t(*, ", 1)[1].split(")", 1)[0]


@pytest.mark.parametrize(
    ("schema", "written"),
    [
        ({"type": "string", "enum": ["brief", "full"]}, "x: Literal['brief', 'full']"),
        ({"const": "yes"}, "x: Literal['yes']"),
        ({"type": "string", "enum": ["a", 1]}, "x: Literal['a']"),
        ({"enum": [1, 2.0]}, "x: Literal[1, 2]"),
        ({"enum": [True, 1, None]}, "x: Literal[True, 1, None]"),
        ({"enum": ["a", 1.5]}, "x: Any"),
        ({"type": "number", "enum": [0.5]}, "x: float"),
        ({"type": "boolean"}, "x: bool"),
        ({"enum": [False, True]}, "x: bool"),
        ({"type": "null"}, "x: None"),
        ({"type": "string", "pattern": "^a"}, "x: str"),
    ],
    ids=[
        "enum",
        "const",
        "enum-the-type-filters",
        "integral-numbers",
        "a-boolean-is-no-integer",
        "a-fraction-has-no-literal",
        "a-typed-fraction",
        "boolean",
        "both-booleans-listed",
        "null",
        "no-list",
    ],
)
def test_an_argument_listing_its_values_is_typed_as_their_literal(
    schema: dict[str, Any], written: str
) -> None:
    # A `Literal` holds what PEP 586 allows, and the schema's own keywords choose the members:
    # an `enum` or a `const` filtered by the rest of the schema, as JSON Schema reads it.
    assert _signature(schema) == written


@pytest.mark.parametrize(
    ("declared", "narrowing"),
    [({"type": "string"}, {"minLength": 1}), ({"minLength": 1}, {"type": "string"})],
    ids=["kind first", "kind second"],
)
def test_an_argument_whose_declarations_meet_is_typed_by_the_kind_one_states(
    declared: dict[str, Any], narrowing: dict[str, Any]
) -> None:
    # `s` is declared at the root and again by an `allOf` branch: its schema is the meet of the
    # two, and the kind either states is every value's.
    tool = {
        "name": "u",
        "inputSchema": {
            "type": "object",
            "properties": {"s": declared},
            "required": ["s"],
            "allOf": [{"properties": {"s": narrowing}}],
        },
    }
    assert stub(read_contract(tool)).splitlines()[0] == "def u(*, s: str) -> Any:"


def test_an_argument_listing_two_strings_is_typed_as_their_literals() -> None:
    # Typed `str`, the argument admits "summary" on the page a model reads, and the critic alone
    # says no value of `view` is spelled so.
    get_order = read_contract(
        {
            "name": "get_order",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string", "pattern": "^ord_[0-9]{1,6}$"},
                    "view": {"type": "string", "enum": ["brief", "full"]},
                },
                "required": ["order_id", "view"],
            },
        }
    )
    text = stubs({"get_order": get_order})
    assert "def get_order(*, order_id: str, view: Literal['brief', 'full'])" in text
    ast.parse(text)


def test_a_literal_reads_back_through_pydantic_as_the_values_it_was_written_from(
    tmp_path: Path,
) -> None:
    # The MCP SDK writes a tool's inputSchema with pydantic from the annotations of its
    # function's signature, so a server author's `Literal` is where an `enum` comes from; the
    # stub's own signature, imported as a model's file is, writes it back the same way.
    pydantic = pytest.importorskip("pydantic")
    for index, schema in enumerate(
        (
            {"type": "string", "enum": ["brief", "full"]},
            {"const": "yes"},
            {"enum": [1, "a", None]},
        )
    ):
        folder = tmp_path / str(index)
        folder.mkdir()
        tool = _loaded(_stubs_of(schema), folder).t
        annotation = inspect.signature(tool, eval_str=True).parameters["x"].annotation
        read = pydantic.TypeAdapter(annotation).json_schema()
        assert read.get("enum", [read.get("const")]) == list(
            schema.get("enum", [schema.get("const")])
        )


def test_a_model_s_program_is_repaired_by_the_critique_it_is_handed() -> None:
    planned = plan(TOOLS, SETTLE).program
    assert planned is not None
    told: list[str | None] = []

    def propose(feedback: str | None) -> str:
        told.append(feedback)
        return NAIVE if feedback is None else render(planned)

    repaired = repair(propose, TOOLS, SETTLE)
    assert repaired.accepted
    assert repaired.accept == "strong"
    assert len(repaired.rounds) == 2
    assert told[1] is not None
    assert "refuted: c1.parcel.state <= book_return.state" in told[1]


FENCED = "```python\n{}\n```"


@pytest.mark.parametrize(
    "written",
    [FENCED, "\n  \n~~~\n{}\n~~~\n\n", "  ```\n{}\n  ```", "\ufeff" + FENCED],
    ids=["a language named", "tildes", "indented", "past a byte order mark"],
)
def test_a_program_in_a_code_fence_is_read_as_the_program(written: str) -> None:
    planned = plan(TOOLS, SETTLE).program
    assert planned is not None
    source = render(planned)
    indent = "  " if written.startswith(" ") else ""
    answer = written.format("\n".join(indent + line for line in source.splitlines()))
    repaired = repair(lambda _: answer, TOOLS, SETTLE)
    ((read, checked),) = repaired.rounds
    assert isinstance(checked, Critique)
    assert (repaired.accepted, read.strip(), checked.program) == (True, source.strip(), planned)


@pytest.mark.parametrize(
    ("answer", "line"),
    [
        ("Here it is:\n" + FENCED, 2),
        (FENCED + "\nIt settles the parcel.", 1),
        ("```python\n{}", 1),
        (FENCED + "\n" + FENCED, 1),
    ],
    ids=["after a sentence", "before one", "not closed", "two"],
)
def test_a_code_fence_with_text_around_it_is_refused_by_name(answer: str, line: int) -> None:
    told: list[str | None] = []
    answer = answer.replace("{}", NAIVE.strip())

    def propose(feedback: str | None) -> str:
        told.append(feedback)
        return answer

    repaired = repair(propose, TOOLS, SETTLE, rounds=2)
    assert repaired.rounds[0][0] == answer
    assert told[1] == (
        f"the program is not read: line {line} opens a code fence: send the program alone, with no "
        "fence and no text around it"
    )


def test_a_program_in_a_code_fence_is_refused_at_the_line_the_answer_holds() -> None:
    refused = repair(lambda _: FENCED.format("import os"), TOOLS, SETTLE, rounds=1)
    ((_, checked),) = refused.rounds
    assert isinstance(checked, str)
    assert checked.startswith("line 2: ")


def test_a_fence_a_program_writes_in_a_text_is_the_program_s() -> None:
    """The program is read as it stands, so a line of its text opens no fence."""
    text = "```\na\n```"
    taken = {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}
    tools = {"say": read_contract({"name": "say", "inputSchema": taken})}
    task = read_task("say", {"q": {"type": "string"}}, {"type": "string"})
    source = f'c1 = say(text="""{text}""")\nreturn q\n'
    repaired = repair(lambda _: source, tools, task)
    assert repaired.accepted
    assert repaired.rounds[0][0] == source


def test_a_program_the_reader_refuses_is_handed_back_as_the_reason() -> None:
    told: list[str | None] = []

    def propose(feedback: str | None) -> str:
        told.append(feedback)
        return "import os\n" if feedback is None else NAIVE

    repaired = repair(propose, TOOLS, SETTLE, rounds=2)
    assert not repaired.accepted
    assert told[1] is not None
    assert told[1].startswith("the program is not read: line 1")


def test_text_python_cannot_parse_is_handed_back_as_the_reason() -> None:
    # A proposal that is no Python spends a round as any program the reader refuses does,
    # its reason naming the proposal's own line.
    told: list[str | None] = []

    def propose(feedback: str | None) -> str:
        told.append(feedback)
        return "c1 = find_parcel(\nreturn c1\n" if feedback is None else NAIVE

    repaired = repair(propose, TOOLS, SETTLE, rounds=2)
    assert len(repaired.rounds) == 2
    assert told[1] is not None
    assert told[1].startswith("the program is not read: line 1: '(' was never closed")


def test_the_rounds_run_out_on_a_program_never_mended() -> None:
    repaired = repair(lambda _: NAIVE, TOOLS, SETTLE, rounds=3)
    assert not repaired.accepted
    assert len(repaired.rounds) == 3


@pytest.mark.parametrize("accept", ["strong", "weak"])
def test_rounds_ending_on_a_program_the_reader_refuses_meet_neither_mode(
    accept: Literal["strong", "weak"],
) -> None:
    # A refused proposal is no program, so no critique says whether it is weak or proven.
    repaired = repair(lambda _: "import os\n", TOOLS, SETTLE, rounds=2, accept=accept)
    assert [isinstance(checked, str) for _, checked in repaired.rounds] == [True, True]
    assert not repaired.met
    assert not repaired.accepted


OBJECT_ID = {"type": "string", "pattern": "^obj_[0-9]+$"}
REACH = {"type": "number", "minimum": 0.2, "maximum": 0.6}


def _closed(properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": sorted(properties),
        "additionalProperties": False,
    }


METERS = _closed({"unit": {"const": "m"}, "value": {"type": "number", "minimum": 0, "maximum": 20}})
PICKING = {
    contract.name: contract
    for contract in map(
        read_contract,
        [
            {
                "name": "detect_object",
                "inputSchema": _closed({"name": {"type": "string"}}),
                "outputSchema": _closed(
                    {"status": {"enum": ["found", "not_found"]}, "object_id": OBJECT_ID}
                ),
            },
            {
                "name": "estimate_pose",
                "inputSchema": _closed({"object_id": OBJECT_ID}),
                "outputSchema": _closed({"distance": METERS}),
            },
            {
                "name": "grasp",
                "inputSchema": _closed(
                    {
                        "object_id": OBJECT_ID,
                        "distance": {
                            **METERS,
                            "properties": {"unit": {"const": "m"}, "value": REACH},
                        },
                    }
                ),
                "outputSchema": _closed(
                    {"grasp_id": {"type": "string", "pattern": "^grs_[0-9]+$"}}
                ),
            },
        ],
    )
}
OUT_OF_REACH = {"properties": {"distance": {"not": {"properties": {"value": REACH}}}}}
NOT_FOUND = {"properties": {"status": {"const": "not_found"}}}
GRASPED = {"type": "string", "pattern": "^grs_[0-9]+$"}
PLANNED = """\
c1 = detect_object(name=name)
c2 = estimate_pose(object_id=c1.object_id)
if c2.distance in grasp.distance:
    c3 = grasp(object_id=c1.object_id, distance=c2.distance)
    return c3.grasp_id
else:
    stop(c2.distance)
"""
FOUND_FIRST = """\
c1 = detect_object(name=name)
if c1.status in ("found",):
    c2 = estimate_pose(object_id=c1.object_id)
    if c2.distance in grasp.distance:
        c3 = grasp(object_id=c1.object_id, distance=c2.distance)
        return c3.grasp_id
    else:
        stop(c2.distance)
else:
    stop(c1.status)
"""
IN_REACH_STOPPED = """\
c1 = detect_object(name=name)
c2 = estimate_pose(object_id=c1.object_id)
if c2.distance in grasp.distance:
    stop(c2.distance)
else:
    c3 = estimate_pose(object_id=c1.object_id)
    if c3.distance in grasp.distance:
        c4 = grasp(object_id=c1.object_id, distance=c3.distance)
        return c4.grasp_id
    else:
        stop(c3.distance)
"""
NOTHING_GRASPED = "c1 = detect_object(name=name)\nstop(c1)\n"


def _picking(stops: dict[str, Any]) -> Any:
    return read_task("pick", {"name": {"type": "string"}}, GRASPED, stops=stops)


@pytest.mark.parametrize(
    ("source", "stops", "weak"),
    [
        (PLANNED, {}, False),
        (PLANNED, {"estimate_pose": OUT_OF_REACH}, True),
        (FOUND_FIRST, {"estimate_pose": OUT_OF_REACH}, False),
        (FOUND_FIRST, {"estimate_pose": OUT_OF_REACH, "detect_object": NOT_FOUND}, True),
        (IN_REACH_STOPPED, {"estimate_pose": OUT_OF_REACH}, False),
        (NOTHING_GRASPED, {"estimate_pose": OUT_OF_REACH, "detect_object": NOT_FOUND}, False),
    ],
    ids=["no-stops", "planned", "not-found-untolerated", "both", "in-reach", "nothing"],
)
def test_a_weak_program_stops_only_where_its_task_tolerates(
    source: str, stops: dict[str, Any], *, weak: bool
) -> None:
    checked = critique(source, PICKING, _picking(stops))
    assert not checked.accepted
    assert checked.verified
    assert checked.weak is weak


def test_repair_accepts_a_weak_program_where_asked_and_stays_strict_by_default() -> None:
    task = _picking({"estimate_pose": OUT_OF_REACH})

    def proposing() -> Any:
        proposals = iter([NOTHING_GRASPED, PLANNED, PLANNED])
        return lambda _: next(proposals)

    weakly = repair(proposing(), PICKING, task, accept="weak")
    assert len(weakly.rounds) == 2
    # The rounds end on a program the weak mode meets, which strict acceptance reads as not met.
    assert weakly.met
    assert not weakly.accepted
    strictly = repair(proposing(), PICKING, task)
    assert len(strictly.rounds) == 3
    assert not strictly.accepted
    assert not strictly.met
    note = critique(PLANNED, PICKING, task).notes
    assert note == ("uncovered: c2.distance (at else); the task tolerates it",)


@pytest.mark.parametrize(
    "written",
    [
        "try:\n    c1 = a()\n    c2 = b()\nexcept ToolError:\n    stop(c0)\nreturn c2\n",
        "try:\n    c1 = a()\nexcept ToolError:\n    stop(c0)\nelse:\n    pass\nreturn c1\n",
        "try:\n    c1 = a()\nexcept ToolError:\n    stop(c0)\nfinally:\n    pass\nreturn c1\n",
        (
            "try:\n    c1 = a()\nexcept ToolError:\n    stop(c0)\nexcept ValueError:\n"
            "    stop(c0)\nreturn c1\n"
        ),
    ],
    ids=["two-calls", "else", "finally", "two-handlers"],
)
def test_the_preamble_says_what_a_try_holds_and_the_reader_refuses_the_rest(written: str) -> None:
    # The preamble a model reads names the one shape the reader takes, so a model is told the
    # language before it writes a `try` the reader refuses at its line.
    told = " ".join(PREAMBLE.split())
    assert "one call in `try:`/`except ToolError:`, the call alone in the `try`" in told
    with pytest.raises(ProgramError, match=r"^line 1: a try holds one call and one"):
        read_program(written)


def test_the_preamble_says_what_a_loop_binds_and_the_reader_refuses_the_rest() -> None:
    # The preamble names the scope the reader holds a loop's names to, so a model is told before
    # it reads the last item past the loop, which the reader refuses at the loop's line.
    told = " ".join(PREAMBLE.split())
    assert "each name the loop binds read in the iteration binding it" in told
    with pytest.raises(ProgramError, match=r"^line 2: the loop's item it is read past the loop"):
        read_program("c1 = f()\nfor it in c1.items:\n    c2 = g(s=it)\nreturn it\n")


def test_the_preamble_names_the_loop_a_poll_is_and_no_other_wait() -> None:
    told = " ".join(PREAMBLE.split())
    assert "`for _ in range(10):` a number of times" in told
    assert "There is no `while`: a poll is a counted loop returning under its test." in told
    read_program(
        "for _ in range(10):\n    c1 = f()\n    if c1 in (1,):\n        return c1\nstop(x)\n"
    )


@pytest.mark.parametrize("test", ["c1.n not in (1,)", "c1.n != 1", "'n' not in c1"])
def test_the_preamble_names_the_negated_tests_the_reader_reads(test: str) -> None:
    told = " ".join(PREAMBLE.split())
    assert "on an object, each also negated, `not in` or `!=`," in told
    read_program(f"c1 = f()\nif {test}:\n    return c1\nstop(c1)\n")


def test_the_preamble_s_program_is_one_the_critic_reads_and_proves() -> None:
    written = PREAMBLE.split("A program for another task reads:\n\n", 1)[1].split('"""', 1)[0]
    source = "\n".join(line.removeprefix("    ") for line in written.strip("\n").splitlines())
    status = {"enum": ["shipped", "lost"]}
    order = {"type": "string", "pattern": "^ord_[0-9]+$"}
    shop = {
        contract.name: contract
        for contract in map(
            read_contract,
            [
                {
                    "name": "find_order",
                    "inputSchema": _closed({"order_id": order}),
                    "outputSchema": _closed({"order_id": order, "status": status}),
                },
                {
                    "name": "send_notice",
                    "inputSchema": _closed({"order_id": order, "status": {"const": "shipped"}}),
                    "outputSchema": _closed({"notice_id": {"type": "string"}}),
                },
            ],
        )
    }
    task = read_task("notify", {"order_id": order}, {"type": "string"}, stops={"find_order": {}})
    checked = critique(source, shop, task)
    assert checked.verified
    assert checked.weak


@pytest.mark.parametrize(
    ("source", "says"),
    [
        (
            "c1 = find_parcel(tracking=tracking)\nnotify(email=c1.parcel.contact)\nreturn 1\n",
            "line 2: a call's result is bound to a name: `c2 = notify(...)`",
        ),
        (
            "from typing import Any\nc1 = find_parcel(tracking=tracking)\nreturn 1\n",
            "line 1: the tools are given: write the program alone",
        ),
        (
            "c1 = find_parcel(tracking=tracking)\nstop(c1)\nreturn 1\n",
            "line 2: a `stop` ends its path",
        ),
        (
            "c1 = find_parcel(tracking=tracking)\nreturn c1.parcels[0]\n",
            "an array's items by a loop, `for item in c1.items:`",
        ),
    ],
    ids=["bare-call", "import", "stop-first", "index"],
)
def test_a_program_error_names_the_form_the_reader_reads(source: str, says: str) -> None:
    with pytest.raises(ProgramError) as refused:
        read_program(source)
    assert says in str(refused.value)


@pytest.mark.parametrize(
    ("name", "called"),
    [
        ("find_parcel", "find_parcel"),
        ("g1.grasp", "g1_grasp"),
        ("get-run", "get_run"),
        ("class", "class_"),
        ("__debug__", "__debug___"),
        ("debug", "debug"),
        ("3d.scan", "_3d_scan"),
        ("stop", "stop_"),
        ("Literal", "Literal_"),
        ("list", "list_"),
        ("a.stop", "a_stop"),
    ],
)
def test_a_name_python_does_not_spell_is_called_by_its_alias(name: str, called: str) -> None:
    assert alias(name) == called
    assert called.isidentifier()


def test_a_dotted_library_is_planned_written_and_read_back_by_its_aliases() -> None:
    # MCP allows dots in a tool's name, and a proxy may prefix each with its server's.
    dotted = {
        f"parcels.{name}": dataclasses.replace(contract, name=f"parcels.{name}")
        for name, contract in TOOLS.items()
    }
    planned = plan(dotted, SETTLE).program
    assert planned is not None
    text = render(planned)
    assert "parcels_find_parcel(" in text
    assert "parcels." not in text
    checked = critique(text, dotted, SETTLE)
    assert checked.accepted
    assert {call.tool for call in checked.program.calls} <= set(dotted)
    written = stubs(dotted)
    ast.parse(written)
    assert "def parcels_find_parcel(" in written
    assert "The tool 'parcels.find_parcel', called by this name." in written


#: Argument names a schema may hold that no Python keyword spells, and two one does.
NAMES = [
    "from",
    "reply-to",
    "",
    "x y",
    "a.b",
    "q\"'",
    "n\n",
    "\u2028",
    "\U0001f600",
    "\ufb01",
    "__debug__",
    "to",
    "é",
]


def _posting(values: dict[str, Any]) -> dict[str, Any]:
    """Return a listing whose `post.send` takes every one of `NAMES`, and a reader of a value."""
    specs: list[dict[str, Any]] = [
        {
            "name": "post.send",
            "inputSchema": {
                "type": "object",
                "properties": dict.fromkeys(NAMES, values),
                "required": NAMES,
                "additionalProperties": False,
            },
            "outputSchema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
            },
        }
    ]
    return {contract.name: contract for contract in map(read_contract, specs)}


def test_an_argument_python_does_not_spell_is_planned_written_and_read_back() -> None:
    tools = _posting({"type": "string"})
    task = read_task("t", {"u": {"type": "string"}}, {"type": "boolean"})
    planned = plan(tools, task).program
    assert planned is not None
    text = render(planned)
    assert named(read_program(text), aliases(tools)) == planned
    assert critique(text, tools, task).accepted
    written = stubs(tools)
    # From 3.13 the compiler cleans a docstring, which no lone surrogate survives: one JSON escape
    # of a name past the Basic Multilingual Plane, read as Python's, is two.
    compile(written, "<stubs>", "exec", dont_inherit=True)
    # `__debug__` is passed by name too: Python's compiler refuses it as a parameter.
    assert "def post_send(*, to: str, é: str, **named: Any)" in written
    assert 'Passed by name in a dictionary, as **{"": x}: ' in written


def test_the_test_a_critique_asks_for_is_one_the_reader_reads() -> None:
    # The claim names the tool and the argument as the listing does, and no program does.
    tools = _posting({"enum": ["a", "b"]})
    task = read_task("t", {"u": {"type": "string"}}, {"type": "boolean"})
    passed = ", ".join(f"{json.dumps(name)}: u" for name in NAMES if name != "\U0001f600")
    call = f'c1 = post_send(**{{{passed}, "\U0001f600": u}})'
    notes = critique(f"{call}\nreturn c1.ok\n", tools, task).notes
    asked = [note.partition("test `")[2].partition(":`")[0] for note in notes]
    assert 'if u in post_send["from"]' in asked
    assert "if u in post_send.to" in asked
    for test in asked:
        text = f"{test}:\n    {call}\n    return c1.ok\nelse:\n    stop(u)\n"
        end = named(read_program(text), aliases(tools)).end
        assert isinstance(end, Branch)
        assert end.tool == "post.send"
        assert critique(text, tools, task).verified


@given(names=st.lists(st.text(max_size=6), unique=True, min_size=1, max_size=4))
def test_every_name_a_program_writes_reads_back(names: list[str]) -> None:
    held = Ref("c", tuple(names))
    ends = Block((), Return(Ref("c1"))), Block((), Stop(Ref("c1")))
    call = Call("t", tuple((name, held) for name in names), "c1")
    for end in (
        Branch(Ref("c1", (names[0],)), "t", names[-1], *ends),
        Branch(held, "", "", *ends, key=names[0]),
    ):
        block = Block((call,), end)
        if end.key or end.tool:
            assert read_program(render(block)) == block


@pytest.mark.parametrize(
    ("source", "says"),
    [
        ("c1 = f(**held)\nreturn c1\n", "a call passes every argument by name"),
        ("c1 = f(**{1: u})\nreturn c1\n", "a call passes every argument by name"),
        ("c1 = f(**{**u})\nreturn c1\n", "a call passes every argument by name"),
        ('c1 = f(a=u, **{"a": u})\nreturn c1\n', "the argument 'a' is passed twice"),
        ('c1 = f(**{"a": u}, a=u)\nreturn c1\n', "the argument 'a' is passed twice"),
        ('c1 = f(**{"a": u, "a": u})\nreturn c1\n', "the argument 'a' is passed twice"),
        ('if "" in u:\n    return u\nelse:\n    stop(u)\n', "an empty one is none"),
    ],
)
def test_an_argument_the_reader_cannot_name_is_refused_by_its_line(source: str, says: str) -> None:
    with pytest.raises(ProgramError, match="line 1: ") as refused:
        read_program(source)
    assert says in str(refused.value)


def test_a_listing_s_infinity_is_left_out_of_the_test_a_plan_writes() -> None:
    tools = {
        "look": read_contract(
            {
                "name": "look",
                "inputSchema": {"type": "object"},
                "outputSchema": {
                    "type": "object",
                    "properties": {"v": {"enum": [1, 2, 1e400]}},
                    "required": ["v"],
                },
            }
        )
    }
    planned = plan(tools, read_task("t", {}, {"enum": [1, 1e400]})).program
    assert planned is not None
    assert isinstance(planned.end, Branch)
    assert planned.end.values == (1,)
    assert read_program(render(planned)) == planned


@pytest.mark.parametrize("names", [["g1.grasp", "g1_grasp"], ["a-b", "a.b"], ["class", "class_"]])
def test_two_tools_one_alias_spells_are_refused_naming_both(names: list[str]) -> None:
    with pytest.raises(ValueError, match="are both called"):
        aliases(names)


def _tool(name: str, inputs: dict[str, Any], outputs: dict[str, Any]) -> Any:
    """Return a tool taking ``inputs``, every one required, and returning ``outputs``."""
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
            "outputSchema": {"type": "object", "properties": outputs, "required": [*outputs]},
        }
    )


def test_the_stubs_name_each_rule_a_program_is_held_to_and_why_it_holds() -> None:
    steps = [{"from": "in", "tool": "look", "to": "out"}]
    policy = {"initial": "in", "bad": ["out"], "transitions": steps}
    policies = [
        read_policy({"name": "no look", "reason": 'say """no"""\r\n  and why\x00\n', **policy}),
        read_policy({"name": "a rule", **policy}),
    ]
    sink = {"tool": "walk", "argument": "n"}
    flow = {"name": "a flow", "sources": ["look"], "sink": sink, "reason": "it leaks"}
    flows = [read_flow(flow)]
    tools = {"look": _tool("look", {}, {"n": {"type": "integer"}})}
    sets = read_sets({"few": {"maximum": 3}})
    told = stubs(tools, sets, policies=policies, flows=flows)
    heading = "\n\n# Rules a program is held to:\n"
    first = '# - no look: say \\"\\"\\"no\\"\\"\\"\n#     and why\\u0000\n# - a rule\n'
    before, after = stubs(tools, sets).split(f"\n\nclass {SETS}:")
    assert told == f"{before}{heading}{first}# - a flow: it leaks\n\n\nclass {SETS}:{after}"
    exec(compile(told, "<stubs>", "exec", dont_inherit=True), {})  # noqa: S102
    # Named without a set, the rules come before the tools.
    alone = stubs(tools).replace("\n\ndef look", f"{heading}{first}\n\ndef look")
    assert stubs(tools, policies=policies) == alone


def test_a_library_one_alias_spells_twice_is_refused_by_stubs_and_by_plan() -> None:
    twins = {name: _tool(name, {}, {"n": {"type": "integer"}}) for name in ("a.b", "a-b")}
    with pytest.raises(ValueError, match=r"'a-b' and 'a\.b' are both called 'a_b'"):
        stubs(twins)
    with pytest.raises(ValueError, match=r"'a-b' and 'a\.b' are both called 'a_b'"):
        plan(twins, read_task("n", {}, {"type": "integer"}))


def test_a_tool_named_as_the_stubs_bind_a_name_is_written_by_its_alias() -> None:
    # A tool named `Literal` beside one whose argument lists its values: the stubs bind
    # `Literal` from typing, which a function named so would shadow under every later hint.
    listed = {"hand": {"enum": ["left", "right"]}}
    tools = {
        "Literal": _tool("Literal", {}, {"n": {"type": "integer"}}),
        "pick": _tool("pick", listed, {"n": {"type": "integer"}}),
        "stop": _tool("stop", {}, {"n": {"type": "integer"}}),
    }
    text = stubs(tools)
    namespace: dict[str, Any] = {}
    # Compiled as a model's file is, with no annotation of this module's future imports.
    exec(compile(text, "<stubs>", "exec", dont_inherit=True), namespace)  # noqa: S102
    assert {"Literal_", "pick", "stop_"} <= set(namespace)
    for name in ("Literal_", "pick", "stop_"):
        inspect.get_annotations(namespace[name], eval_str=False)
    assert inspect.get_annotations(namespace["pick"])["hand"] == Literal["left", "right"]
    program = read_program("c1 = stop_()\nreturn c1.n\n")
    assert critique(render(program), tools, read_task("n", {}, {"type": "integer"})).accepted


def test_an_attribute_call_is_refused_where_its_last_name_was_read() -> None:
    with pytest.raises(ProgramError, match="line 1: a tool is called by its name"):
        read_program("c1 = g1.find_parcel(tracking=tracking)\nreturn c1\n")
    assert read_program("c1 = tools.find_parcel(tracking=tracking)\nreturn c1\n")


def test_a_library_whose_aliases_collide_is_refused_at_load(tmp_path: Path) -> None:
    listing = json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))
    twin = next(tool for tool in listing["tools"] if tool["name"] == "find_parcel")
    listing["tools"].append({**twin, "name": "find-parcel"})
    (tmp_path / "tools.json").write_text(json.dumps(listing), encoding="utf-8")
    (tmp_path / "tasks.json").write_text('{"tasks": []}', encoding="utf-8")
    with pytest.raises(ValueError, match="'find_parcel' and 'find-parcel' are both called"):
        read_library(tmp_path)


def test_a_program_of_tools_each_called_by_its_name_is_kept_as_it_is() -> None:
    """A block shared by two paths stays shared where no alias is written in it."""
    program = read_program('if x in ("a",):\n    c1 = look(x=x)\nc2 = say(x=x)\nreturn c2\n')
    assert named(program, aliases(["look", "say"])) is program
    moved = named(program, aliases(["look", "g1.say"]))
    assert moved == program
    assert moved is not program


def test_a_stub_says_what_its_tool_does_and_whether_a_retry_may_call_it() -> None:
    # A stub opens with the tool's title and description, as its server lists them, and says it
    # is read-only, which the preamble's retry reads; a backslash stays as it is, three quotes
    # are written as their escape, which the raw docstring holds, and the stub still compiles.
    words = 'Return an order\'s total.\nA path like C:\\x and """quotes""" stay.'
    shown = words.replace('"""', '\\"\\"\\"')
    spec = {
        "name": "get_total",
        "title": "Total of an order",
        "description": words,
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}},
            "required": ["order_id"],
        },
        "outputSchema": {"type": "object", "properties": {"total": {"type": "number"}}},
    }
    written = stub(read_contract(spec))
    namespace: dict[str, Any] = {}
    exec(f"from typing import Any\n{written}", namespace)  # noqa: S102 - the stub's own text
    # From 3.13 the compiler strips a docstring's indentation, and below it `__doc__` keeps it:
    # `cleandoc` reads the two alike.
    doc = inspect.cleandoc(namespace["get_total"].__doc__)
    assert doc.startswith(f"Total of an order\n\n{shown}\n\nRead-only.\n\n")
    # An idempotent tool says so, and one neither read-only nor idempotent says neither.
    for hinted, kind in (({"idempotentHint": True}, "Idempotent.\n\n"), ({}, "")):
        written = stub(read_contract({**spec, "annotations": hinted}))
        namespace = {}
        exec(f"from typing import Any\n{written}", namespace)  # noqa: S102 - the stub's own text
        said = f"Total of an order\n\n{shown}\n\n{kind}Arguments, as JSON Schema:"
        assert inspect.cleandoc(namespace["get_total"].__doc__).startswith(said)


def _schema_line(prefix: str, schema: dict[str, Any]) -> str:
    return f"    {prefix}, as JSON Schema: {json.dumps(schema, sort_keys=True)}\n"


_FOUND_IN = {
    "type": "object",
    "properties": {"q": {"type": "string"}, "from": {"type": "integer"}},
    "required": ["q", "from"],
}
_FOUND_IN["properties"] |= {"limit": {"type": "integer"}, "x": {}}
_FOUND_OUT = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
_UNSPELLED_IN = {
    "type": "object",
    "properties": {"class": {"type": "boolean"}, "to-do": {"type": "number"}},
    "required": ["class"],
}


@pytest.mark.parametrize(
    ("spec", "written"),
    [
        (
            {
                "name": "find-it",
                "description": "Find a thing.\nIt is \\ found.",
                "inputSchema": _FOUND_IN,
                "outputSchema": _FOUND_OUT,
            },
            "def find_it(*, q: str, limit: int = ..., x: Any = ..., **named: Any)"
            " -> dict[str, Any]:\n"
            '    r"""Passed by name in a dictionary, as **{"from": x}: "from".\n'
            "\n"
            "    The tool 'find-it', called by this name.\n"
            "\n"
            "    Find a thing.\n"
            "    It is \\ found.\n"
            "\n"
            + _schema_line("Arguments", _FOUND_IN)
            + "\n"
            + _schema_line("Returns", _FOUND_OUT)
            + '    """\n'
            "    ...\n",
        ),
        (
            {"name": "ping", "inputSchema": {"type": "object"}},
            (
                "def ping() -> Any:\n"
                '    r"""Arguments, as JSON Schema: {"type": "object"}\n'
                "\n"
                "    Returns no value a program can read.\n"
                '    """\n'
                "    ...\n"
            ),
        ),
        (
            {"name": "look", "description": "Look at   it.  ", "inputSchema": _UNSPELLED_IN},
            "def look(**named: Any) -> Any:\n"
            '    r"""Passed by name in a dictionary, as **{"class": x}: "class", "to-do".\n'
            "\n"
            "    Look at   it.\n"
            "\n" + _schema_line("Arguments", _UNSPELLED_IN) + "\n"
            "    Returns no value a program can read.\n"
            '    """\n'
            "    ...\n",
        ),
    ],
    ids=["found", "bare", "unspelled"],
)
def test_a_stub_writes_each_argument_by_its_kind_and_each_schema_whole(
    spec: dict[str, Any], written: str
) -> None:
    """Required arguments come first, an optional one defaulting to `...`; an argument Python
    does not spell is passed by name in a dictionary and named first in the docstring; the
    description is kept, escaped, its spaces at each line's end cut; and a tool returning no
    output set says so."""
    assert stub(read_contract(spec)) == written


def test_an_argument_typed_by_a_list_of_kinds_is_hinted_as_any() -> None:
    maybe = {
        "type": "object",
        "properties": {"v": {"type": ["string", "null"]}},
        "required": ["v"],
    }
    written = stub(read_contract({"name": "maybe", "inputSchema": maybe}))
    assert written.startswith("def maybe(*, v: Any) -> Any:\n")


def test_an_argument_whose_all_of_names_no_kind_is_hinted_as_any() -> None:
    assert _signature({"allOf": [{"minimum": 0}]}) == "x: Any"


def test_a_critique_is_handed_back_as_its_notes_a_line_each_or_as_accepted() -> None:
    task = read_task("send", {"x": {"type": "string"}}, {"type": "string"})
    assert feedback(critique("return x\n", {}, task)) == "accepted"
    noted = critique('if x in ("a",):\n    return y\nreturn z\n', {}, task)
    assert feedback(noted) == (
        "refuted: y is a value the program holds (at then, line 2)\n"
        "refuted: z is a value the program holds (at else, line 3)"
    )


@pytest.mark.parametrize(
    ("text", "written"),
    [
        ("a \\ b", "a \\ b"),
        ('say """hi"""', 'say \\"\\"\\"hi\\"\\"\\"'),
        ("first\n  second", "first\n      second"),
        ("first\r  second\r\nthird", "first\n      second\n    third"),
        ("a\x0cb\u2028c\nd", "a\\fb\\u2028c\n    d"),
        ("\x1b[2Jcalled", "\\u001b[2Jcalled"),
        ("a\x7fb\x9bc\u202ed", "a\\u007fb\\u009bc\\u202ed"),
        ("a\n\tb\tc", "a\n    \tb\tc"),
        ("first\n", "first"),
        ("first\nsecond\n", "first\n    second"),
        ("first \nsecond", "first\n    second"),
        ("plain", "plain"),
        ("naïve — plain", "naïve — plain"),
    ],
    ids=[
        "a-backslash",
        "three-quotes",
        "a-later-line",
        "each-python-line-end",
        "no-other-line-end",
        "a-code-that-clears-a-screen",
        "what-no-screen-prints",
        "a-tab",
        "a-last-line-s-end",
        "a-later-line-s-end",
        "a-space-at-a-line-s-end",
        "plain",
        "plain-beyond-ascii",
    ],
)
def test_a_description_is_escaped_and_its_later_lines_indented_in_a_docstring(
    text: str, written: str
) -> None:
    """Three quotes are escaped, so the stub parses, even on one line, and a backslash stands as
    written, the docstring being raw. A line ends where Python's source ends one, at LF, CR LF or
    CR, never at a form feed or a line separator `str.splitlines` splits on, and a later line
    keeps its own indent past the docstring's. What no screen prints is its escape, so a server's
    words clear no screen and hide from no reader."""
    assert codemode._docstring(text) == written


def _loaded(text: str, folder: Path) -> ModuleType:
    """Return stubs ``text`` imported as a model's file is, written to ``folder``."""
    path = folder / "stubs.py"
    path.write_text(text, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("stubs", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


#: A name past the Basic Multilingual Plane, three quotes and a backslash, as a raw docstring
#: holds them: the name as it is, each quote and backslash escaped as ``repr`` writes it.
_PAST = 'a\\"\\"\\"\U0001f600'


@pytest.mark.parametrize(
    ("spec", "said"),
    [
        ({"name": "f", "description": "a\x00b"}, "a\\u0000b"),
        ({"name": "f", "title": "a\x00"}, "a\\u0000"),
        ({"name": "f", "description": "a\ud800b"}, "a\\ud800b"),
        ({"name": "f", "description": "a\rb"}, "a\nb\n\nArguments, as JSON Schema: "),
        ({"name": 'f"""g'}, 'The tool \'f\\"\\"\\"g\', called by this name.'),
        (
            {"name": "f", "inputSchema": {"type": "object", "properties": {'a"""\U0001f600': {}}}},
            f"Passed by name in a dictionary, as **{{'{_PAST}': x}}: '{_PAST}'.",
        ),
    ],
    ids=[
        "nul-description",
        "nul-title",
        "lone-surrogate",
        "a-carriage-return",
        "quotes-in-a-name",
        "quotes-past-the-plane",
    ],
)
def test_a_stub_compiles_whatever_its_listing_s_words_hold(
    spec: dict[str, Any], said: str, tmp_path: Path
) -> None:
    """Python compiles no source holding NUL or a lone surrogate, and three quotes end a
    docstring: each is written as its escape, which the raw docstring holds as written. A
    carriage return ends a line in Python's source, so the line after it is indented as the
    docstring's own are."""
    listed = {"inputSchema": {"type": "object"}} | spec
    contract = read_contract(listed)
    stubbed = _loaded(stubs({contract.name: contract}), tmp_path)
    doc = getattr(stubbed, alias(contract.name)).__doc__
    assert doc is not None
    assert inspect.cleandoc(doc).startswith(said)


@pytest.mark.parametrize(
    ("names", "parameters"),
    [
        (["a-b"], "**named: Any"),
        (["named"], "*, named: str = ..."),
        (["a-b", "named"], "*, named: str = ..., **named_: Any"),
        (["a-b", "named", "named_"], "*, named: str = ..., named_: str = ..., **named__: Any"),
        (["a-b", "named_"], "*, named_: str = ..., **named: Any"),
    ],
)
def test_the_arguments_python_does_not_spell_are_taken_under_a_name_no_argument_has(
    names: list[str], parameters: str, tmp_path: Path
) -> None:
    schema = {"type": "object", "properties": {name: {"type": "string"} for name in names}}
    listing = stubs({"tag": read_contract({"name": "tag", "inputSchema": schema})})
    assert f"def tag({parameters}) -> Any:" in listing
    assert callable(_loaded(listing, tmp_path).tag)


@pytest.mark.parametrize(
    "schema",
    [
        {"type": "object", "properties": {"\U0001f600": {"type": "string"}}},
        {"type": "object", "properties": {"n": {"const": "\U0001f600"}}},
        {"type": "object", "properties": {"n": {"type": "string", "pattern": "^\\d+$"}}},
        {"type": "object", "properties": {"n": {"const": 'a"b'}}},
        {"type": "object", "properties": {"n": {"enum": ["a\nb", "c"]}}},
    ],
    ids=["a-name-past-the-plane", "a-constant-past-it", "a-backslash", "a-quote", "a-line-s-end"],
)
def test_a_stub_s_docstring_holds_each_schema_as_json_reads_it_back(
    schema: dict[str, Any], tmp_path: Path
) -> None:
    """The docstring is raw, so the one Python builds is the text a model reads: each schema's JSON
    as `json.dumps` writes it, escapes included. Read as Python's escapes, `\\ud83d\\ude00` is
    two lone surrogates, which no docstring compiles with from 3.13, and `"a\\"b"` no JSON."""
    contract = read_contract({"name": "f", "inputSchema": schema, "outputSchema": schema})
    text = stubs({"f": contract})
    doc = inspect.cleandoc(_loaded(text, tmp_path).f.__doc__ or "")
    for said in ("Arguments", "Returns"):
        written = doc.split(f"{said}, as JSON Schema: ", 1)[1].split("\n", 1)[0]
        assert written in text
        assert json.loads(written) == schema
