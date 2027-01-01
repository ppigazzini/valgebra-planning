from __future__ import annotations

import itertools
import json
import math
import random
import re
from collections.abc import Callable
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from jsonschema import Draft202012Validator
from open_sets import UNMET

from valgebra_planning import contracts as contracts_module
from valgebra_planning._valgebra import (
    Compiler,
    Sampler,
    Unsupported,
    ValidationError,
    anything,
    closed,
    compile_schema,
    complement,
    intersection,
    nothing,
    read_tool,
)
from valgebra_planning.cells import EDGES
from valgebra_planning.codemode import stub
from valgebra_planning.contracts import (
    ANY_JSON,
    FINITE,
    RESULT_DEPTH,
    SENT,
    Contract,
    Failure,
    Slot,
    Stream,
    _properties,
    apart,
    branch_slots,
    declared,
    failed,
    failures,
    field_slot,
    fixes,
    having,
    inside,
    item_slots,
    keys_read,
    listed,
    meet,
    nonfinite,
    parting,
    read_contract,
    read_postcondition,
    read_sets,
    read_task,
    record_of,
    sides,
    unclashed,
    unread,
    unsent,
)
from valgebra_planning.critic import critique, read_program
from valgebra_planning.library import asserts_format, read_library, reads_closed
from valgebra_planning.planner import plan
from valgebra_planning.program import render
from valgebra_planning.run import run
from valgebra_planning.verify import verify

LOOKUP = {
    "name": "find_order",
    "inputSchema": {
        "type": "object",
        "properties": {
            "order_id": {"type": "string", "pattern": "^ord_[0-9]+$"},
            "verbose": {"type": "boolean"},
        },
        "required": ["order_id"],
    },
    "outputSchema": {
        "type": "object",
        "properties": {
            "order": {
                "type": "object",
                "properties": {
                    "status": {"enum": ["open", "shipped"]},
                    "total": {"type": "integer", "minimum": 0},
                    "note": {"type": "string"},
                },
                "required": ["status", "total"],
            },
            "trace": {"type": "string"},
        },
        "required": ["order"],
    },
}


def test_each_argument_is_a_slot_and_says_whether_it_is_required() -> None:
    contract = read_contract(LOOKUP)
    order_id = contract.argument("order_id")
    assert order_id.required
    assert (order_id.tool, order_id.path) == ("find_order", ("order_id",))
    assert order_id.values.is_valid("ord_12")
    assert not order_id.values.is_valid("12")
    assert not contract.argument("verbose").required
    with pytest.raises(KeyError):
        contract.argument("absent")


def test_a_result_slot_is_each_guaranteed_field_and_the_whole_result() -> None:
    contract = read_contract(LOOKUP)
    paths = {slot.path for slot in contract.results}
    assert paths == {(), ("order",), ("order", "status"), ("order", "total")}
    assert contract.result("order", "status").values.is_valid("open")
    assert not contract.result("order", "total").values.is_valid(-1)
    # An optional field is not guaranteed, so no slot stands for it.
    with pytest.raises(KeyError):
        contract.result("trace")


def test_a_result_is_read_to_a_bounded_depth() -> None:
    def nested(depth: int) -> object:
        if depth == 0:
            return {"type": "integer"}
        return {"type": "object", "properties": {"x": nested(depth - 1)}, "required": ["x"]}

    spec = {"name": "deep", "inputSchema": {"type": "object"}, "outputSchema": nested(6)}
    longest = max(len(slot.path) for slot in read_contract(spec).results)
    assert longest == RESULT_DEPTH


def test_a_tool_with_no_output_schema_guarantees_no_result() -> None:
    spec = {"name": "notify", "inputSchema": {"type": "object", "properties": {}}}
    contract = read_contract(spec)
    assert contract.results == ()
    assert contract.returns is None


def test_a_reference_resolves_where_the_tool_wrote_it() -> None:
    spec = {
        "name": "ref",
        "inputSchema": {
            "type": "object",
            "$ref": "#/$defs/args",
            "$defs": {
                "args": {
                    "type": "object",
                    "properties": {"id": {"$ref": "#/$defs/id"}},
                    "required": ["id"],
                },
                "id": {"type": "string", "maxLength": 3},
            },
        },
    }
    slot = read_contract(spec).argument("id")
    assert slot.values.is_valid("abc")
    assert not slot.values.is_valid("abcd")


def test_an_older_draft_is_read_as_it_means() -> None:
    spec = {
        "name": "old",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"pair": {"type": "array", "items": [{"type": "integer"}]}},
        },
    }
    pair = read_contract(spec).argument("pair").values
    assert pair.is_valid([1, "anything after the first"])
    assert not pair.is_valid(["a"])


def test_an_input_schema_relating_arguments_is_not_plain() -> None:
    assert read_contract(LOOKUP).plain
    related = {
        "name": "pay",
        "inputSchema": {
            "type": "object",
            "properties": {"card": {"type": "string"}, "iban": {"type": "string"}},
            "oneOf": [{"required": ["card"]}, {"required": ["iban"]}],
        },
    }
    contract = read_contract(related)
    assert not contract.plain
    assert contract.accepts.is_valid({"card": "x"})
    assert not contract.accepts.is_valid({"card": "x", "iban": "y"})


def test_a_required_name_no_property_declares_still_has_a_slot() -> None:
    spec = {"name": "bare", "inputSchema": {"type": "object", "required": ["anything"]}}
    slot = read_contract(spec).argument("anything")
    assert slot.required
    assert slot.values.is_valid([1, {"a": None}])


def test_a_tool_the_companion_refuses_is_refused() -> None:
    with pytest.raises(Unsupported):
        read_contract({"name": "no_input"})
    with pytest.raises(Unsupported):
        read_contract({"name": "scalar", "inputSchema": {"type": "string"}})


@pytest.mark.parametrize(("keep_first", "drawn"), [(False, 4), (True, 2)])
def test_a_draw_kept_is_the_draw_and_leaves_the_stream_where_it_left_it(
    monkeypatch: pytest.MonkeyPatch, *, keep_first: bool, drawn: int
) -> None:
    # A stream's state is its seed's and its draws', so a draw met a second time on one path, or
    # the first time on a stream that keeps its first, is kept by the path: read again, the
    # values and the state after them are the draw's, and a value a caller writes changes no
    # later read.
    monkeypatch.setattr("valgebra_planning.contracts._KEPT", {})
    monkeypatch.setattr("valgebra_planning.contracts._MET", set())
    text = {"type": "string", "maxLength": 5120}
    schema = {"type": "object", "properties": {"s": text}, "required": ["s"]}
    fresh = random.Random(3)
    expected = [Sampler(schema, fresh).draw(schema, 4) for _ in range(2)]
    after = fresh.getstate()
    calls: list[object] = []
    draw = Sampler.draw

    def counted(self: Sampler, schema: Any, tries: int) -> list[Any]:
        calls.append(schema)
        return draw(self, schema, tries)

    monkeypatch.setattr(Sampler, "draw", counted)
    for _ in range(3):
        stream = Stream(("seed", 3), random.Random(3), keep_first=keep_first)
        values = [stream.draw(schema, schema, 4) for _ in range(2)]
        assert values == expected
        assert stream.rng.getstate() == after
        values[0][0]["s"] = "written"
    assert len(calls) == drawn


def test_a_task_s_inputs_read_as_one_object_resolve_its_references() -> None:
    # An MCP tool's `inputSchema` is one object: each property it requires is an input read
    # under the object's root, so `#/$defs/email` resolves, and one it does not require is named
    # and not held. Read one by one, the reference named nothing in the document.
    email = {"type": "string", "pattern": "^[^@]+@[^@]+$"}
    schema = {
        "type": "object",
        "$defs": {"email": email},
        "properties": {"email": {"$ref": "#/$defs/email"}, "note": {"type": "string"}},
        "required": ["email"],
    }
    task = read_task("reach", schema, {"type": "string"}, reads=["email"])
    assert set(task.held) == {"email"}
    assert task.optional == frozenset({"note"})
    (whole,) = task.held["email"]
    assert whole.values.is_valid("a@b")
    assert not whole.values.is_valid("nope")
    with pytest.raises(ValueError, match="'note', which is an input it does not require"):
        read_task("reach", schema, {"type": "string"}, reads=["note"])
    with pytest.raises(Unsupported):
        read_task("reach", {"email": {"$ref": "#/$defs/email"}}, {"type": "string"})


def test_a_task_holds_a_required_input_no_property_declares_as_a_contract_does() -> None:
    # A required name no property declares takes the set `additionalProperties` gives it, as
    # `read_contract` reads the same schema's argument; beside `patternProperties`, any value.
    inputs = {
        "type": "object",
        "properties": {"b": {"type": "integer"}},
        "required": ["a", "b"],
        "additionalProperties": {"type": "string"},
    }
    task = read_task("t", inputs, {"type": "string"}, reads=["a"])
    assert sorted(task.held) == ["a", "b"]
    contract = read_contract({"name": "tool", "inputSchema": inputs})
    assert task.held["a"][0].schema == contract.argument("a").schema == {"type": "string"}
    assert critique("return a\n", {}, task).verification.proven
    patterned = {**inputs, "patternProperties": {"^a": {"type": "integer"}}}
    assert read_task("t", patterned, True).held["a"][0].schema is True


def _reused(levels: int, leaf: object) -> dict[str, Any]:
    """Return an object schema whose ``p`` reuses one definition ``2 ** (levels - 1)`` times.

    The definition reached last requires ``v``, of the schema ``leaf``.
    """
    defined = {"D0": {"type": "object", "properties": {"v": leaf}, "required": ["v"]}}
    for level in range(1, levels):
        defined[f"D{level}"] = {
            "type": "object",
            "properties": {name: {"$ref": f"#/$defs/D{level - 1}"} for name in ("a", "b")},
        }
    named = {"$ref": f"#/$defs/D{levels - 1}"}
    return {"type": "object", "$defs": defined, "properties": {"p": named}, "required": ["p"]}


#: An object whose ``p`` reuses one definition 8,192 times: read inline, each use a copy, it is
#: past valgebra's limit, and valgebra-jsonschema reads it as a predicate over each definition.
PAST_LIMIT = _reused(14, {"type": "integer"})


def _deep(leaf: object, levels: int = 14) -> dict[str, Any]:
    """Return a value of ``p`` in `_reused`'s schema of ``levels``, reaching ``v`` through ``a``."""
    value: dict[str, Any] = {"v": leaf}
    for _ in range(levels - 1):
        value = {"a": value}
    return value


def test_a_slot_past_valgebra_s_limit_holds_the_set_valgebra_jsonschema_reads() -> None:
    # Each slot is the set the companion reads the whole document as, wherever it sits.
    member, apart = _deep(1), _deep("x")
    whole = compile_schema(PAST_LIMIT)
    tool = {"name": "t", "inputSchema": PAST_LIMIT, "outputSchema": PAST_LIMIT}
    contract = read_contract(tool)
    fields = [
        contract.argument("p"),
        contract.results[0].below("p"),
        read_task("t", PAST_LIMIT, True).held["p"][0],
    ]
    records = [contract.results[0], read_task("t", {"p": PAST_LIMIT}, True).held["p"][0]]
    for value in (member, apart, {}, "s"):
        assert [slot.values.is_valid(value) for slot in fields] == [
            whole.is_valid({"p": value})
        ] * 3
        assert [slot.values.is_valid({"p": value}) for slot in records] == [
            whole.is_valid({"p": value})
        ] * 2
    shut = read_contract(tool, closed_results=True).results[0].values
    assert shut.is_valid({"p": member})
    assert not shut.is_valid({"p": member, "q": 1})


@pytest.mark.parametrize("side", ["inputSchema", "outputSchema"])
def test_a_format_no_library_may_assert_is_refused_by_its_tool_and_its_schema(side: str) -> None:
    """Read as a note it refuses nothing, so the schema is at fault for the assertion asked."""
    noted = {"type": "object", "properties": {"u": {"format": "made-up"}}}
    spec = {"name": "t", "inputSchema": {"type": "object"}, side: noted}
    assert read_contract(spec).name == "t"
    said = f"tool 't', {side}: keyword 'format' holds 'made-up', which is not asserted here"
    with pytest.raises(Unsupported, match=f"^{said}$"):
        read_contract(spec, assert_format=True)


@pytest.mark.parametrize("asserted", [False, True], ids=["annotated", "asserted"])
def test_a_slot_past_valgebra_s_limit_reads_format_as_the_library_asks(*, asserted: bool) -> None:
    # The fallback reads the schema with the contract's own reading of `format`; a string leaf
    # is fewer nodes than an integer's, so one more level is past the limit.
    emails = _reused(15, {"type": "string", "format": "email"})
    with pytest.raises(Unsupported, match=r"^valgebra refuses the schema: schema is too large"):
        Compiler(emails, assert_format=asserted).compile(emails["properties"]["p"])
    slot = read_contract({"name": "t", "inputSchema": emails}, assert_format=asserted).argument("p")
    assert slot.values.is_valid(_deep("a@example.com", 15))
    assert slot.values.is_valid(_deep("no address", 15)) is not asserted


@pytest.mark.parametrize(
    ("given", "verdict"),
    [
        (PAST_LIMIT, "proven"),
        pytest.param(
            _reused(14, {"type": "integer", "minimum": 0}), "undecided", marks=pytest.mark.left_open
        ),
        pytest.param(
            {"type": "object", "properties": {"p": {"type": "string"}}},
            "refuted",
            marks=pytest.mark.left_open,
        ),
    ],
    ids=["the-same-past-the-limit", "past-the-limit", "of-another-kind"],
)
def test_a_link_into_a_slot_past_valgebra_s_limit_reads_what_its_kind_decides(
    given: dict[str, Any], verdict: str
) -> None:
    # Held as a predicate, the slot's set decides a link by its kind alone: a string is no
    # object, and whether one object set lies inside another is left undecided, though every
    # integer at least 0 is an integer. The same schema read twice is one set, proven inside itself.
    contract = read_contract({"name": "t", "inputSchema": PAST_LIMIT})
    task = read_task("t", {**given, "required": ["p"]}, True)
    links = critique("c1 = t(p=p)\nreturn c1\n", {"t": contract}, task).verification.links
    assert [link.verdict for link in links if link.claim.startswith("p <=")] == [verdict]


def test_a_task_holds_its_inputs_as_slots_and_its_goal_as_a_set() -> None:
    task = read_task(
        "refund",
        {
            "email": {"type": "string", "format": "email"},
            "order": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        },
        {"type": "string", "pattern": "^re_"},
    )
    assert {slot.path for slot in task.held["email"]} == {()}
    assert {slot.path for slot in task.held["order"]} == {(), ("id",)}
    assert task.held["email"][0].values.is_valid("a@b")
    assert task.goal.is_valid("re_1")
    assert not task.goal.is_valid("ch_1")
    assert task.goal_schema == {"type": "string", "pattern": "^re_"}


@pytest.mark.parametrize(
    "schema",
    [
        {"properties": {"a": {"type": "integer"}}, "required": ["a"]},
        {
            "type": ["object", "integer"],
            "properties": {"a": {"type": "integer"}},
            "required": ["a"],
        },
    ],
    ids=["untyped", "object-or-integer"],
)
@pytest.mark.parametrize("form", ["mapping", "object"])
def test_a_task_input_holds_a_field_only_where_valgebra_proves_every_value_carries_it(
    schema: dict[str, object], form: str
) -> None:
    # The walk reads `properties` and `required` alone, and a schema that does not say it is an
    # object admits a value with no field: an input's field is kept as a result's is, only where
    # valgebra proves the whole set inside the set selecting it.
    inputs = (
        {"x": schema}
        if form == "mapping"
        else {"type": "object", "properties": {"x": schema}, "required": ["x"]}
    )
    task = read_task("t", inputs, {"type": "integer"})
    assert [slot.path for slot in task.held["x"]] == [()]
    checked = critique("return x.a\n", {}, task)
    assert not checked.verification.proven
    assert checked.verification.links[0].verdict == "refuted"
    typed = {**schema, "type": "object"}
    task = read_task("t", {"x": typed}, {"type": "integer"})
    assert [slot.path for slot in task.held["x"]] == [(), ("a",)]
    assert critique("return x.a\n", {}, task).verification.proven


def test_an_input_a_string_may_be_holds_no_field_and_a_run_on_the_string_refuses_the_read() -> None:
    # Selecting a field asks it to be defined, which a union with a string is not (Castagna
    # 2023, §3.2.2): the read is refuted, and the string the input admits is its witness.
    either = {
        "anyOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            {"type": "string"},
        ]
    }
    task = read_task("t", {"x": either}, {"type": "integer"})
    assert [slot.path for slot in task.held["x"]] == [()]
    checked = critique("return x.a\n", {}, task)
    assert [link.verdict for link in checked.verification.links] == ["refuted"]
    assert run(checked.program, {}, task, {"x": "hello"}, {}).outcome == "refused"
    assert run(checked.program, {}, task, {"x": {"a": 1}}, {}).outcome == "returned"


def test_a_field_reached_through_a_dynamic_reference_is_held_in_no_narrower_set() -> None:
    # Compiled apart, `sub`'s `$dynamicRef` binds the holder's string anchor, where a member
    # entering through the root binds the root's object one: the field is not held at all.
    holder = {
        "$id": "https://example.com/holder",
        "type": "object",
        "properties": {"sub": {"anyOf": [{"$dynamicRef": "#node"}, {"type": "integer"}]}},
        "required": ["sub"],
        "$defs": {"leaf": {"$dynamicAnchor": "node", "type": "string", "maxLength": 1}},
    }
    root = {
        "$id": "https://example.com/root",
        "$dynamicAnchor": "node",
        "type": "object",
        "properties": {"t": {"$ref": "holder"}},
        "required": ["t"],
        "$defs": {"holder": holder},
    }
    goal = {"anyOf": [{"type": "string", "maxLength": 1}, {"type": "integer"}]}
    task = read_task("t", {"x": root}, goal)
    assert ("t", "sub") not in [slot.path for slot in task.held["x"]]
    checked = critique("return x.t.sub\n", {}, task)
    assert not checked.verification.proven
    member = {"t": {"sub": {"t": {"sub": 5}}}}
    assert task.held["x"][0].values.is_valid(member)
    assert run(checked.program, {}, task, {"x": member}, {}).outcome == "refused"


#: Inputs some of whose values lack `a`, or carry it outside the integers, beside inputs
#: every value of which carries it: a field is read as a result's is, whatever the form.
READ_INPUTS: list[dict[str, Any]] = [
    {"properties": {"a": {"type": "integer"}}, "required": ["a"]},
    {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
    {"type": "object", "properties": {"a": {"type": "integer"}}},
    {"type": ["object", "integer"], "properties": {"a": {"type": "integer"}}, "required": ["a"]},
    {"type": "object", "properties": {"a": {"type": ["integer", "string"]}}, "required": ["a"]},
    {
        "anyOf": [
            {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
            {"type": "string"},
        ]
    },
    {
        "type": "object",
        "properties": {
            "b": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
        },
        "required": ["b"],
    },
    {
        "type": "object",
        "properties": {"b": {"properties": {"a": {"type": "integer"}}, "required": ["a"]}},
        "required": ["b"],
    },
]
JSON_VALUES = st.recursive(
    st.none() | st.booleans() | st.integers(-2, 2) | st.text("ab", max_size=1),
    lambda inner: st.lists(inner, max_size=2) | st.dictionaries(st.sampled_from("ab"), inner),
    max_leaves=6,
)


@settings(max_examples=300, deadline=None)
@given(
    schema=st.sampled_from(READ_INPUTS),
    path=st.sampled_from(["a", "b.a"]),
    values=st.lists(JSON_VALUES, min_size=1, max_size=12),
)
def test_a_proven_read_of_an_input_s_field_is_refused_by_no_run(
    *, schema: dict[str, Any], path: str, values: list[object]
) -> None:
    task = read_task("t", {"x": schema}, {"type": "integer"})
    checked = critique(f"return x.{path}\n", {}, task)
    if not checked.verification.proven:
        return
    whole = task.held["x"][0].values
    for value in (value for value in values if whole.is_valid(value)):
        outcome = run(checked.program, {}, task, {"x": value}, {}).outcome
        assert outcome != "refused", (schema, path, value)


@pytest.mark.parametrize(
    ("output", "member", "outsider"),
    [
        ({"type": "array", "items": {"type": "string"}}, ["a"], {"a": 1}),
        ({"type": "string", "minLength": 1}, "a", ""),
    ],
    ids=["array", "string"],
)
def test_an_output_that_is_not_an_object_is_one_result_slot(
    output: dict[str, object], member: object, outsider: object
) -> None:
    # MCP 2026-07-28 admits any JSON value as a result: the whole value is the one slot.
    contract = read_contract(
        {"name": "t", "inputSchema": {"type": "object", "properties": {}}, "outputSchema": output}
    )
    (slot,) = contract.results
    assert slot.path == ()
    assert slot.values.is_valid(member)
    assert not slot.values.is_valid(outsider)


#: A task whose input bears a tool's name: its value would read as that tool's result.
POSING = read_task("posing", {"find_order": {"type": "string"}}, {"type": "string"})
POSED = {"find_order": read_contract(LOOKUP)}


@pytest.mark.parametrize(
    "meet",
    [
        lambda: verify(read_program("return find_order\n"), POSED, POSING),
        lambda: critique("return find_order\n", POSED, POSING),
        lambda: plan(POSED, POSING),
        lambda: run(read_program("return find_order\n"), POSED, POSING, {"find_order": "x"}, {}),
    ],
    ids=["verify", "critique", "plan", "run"],
)
def test_a_task_naming_an_input_as_a_tool_is_refused_wherever_it_meets_the_tools(
    meet: Callable[[], object],
) -> None:
    with pytest.raises(ValueError, match="names an input as a tool: find_order"):
        meet()


def test_a_library_whose_task_names_an_input_as_a_tool_is_refused(tmp_path: Path) -> None:
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [LOOKUP]}), encoding="utf-8")
    task = {"name": "posing", "inputs": {"find_order": {"type": "string"}}, "goal": {}}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    with pytest.raises(ValueError, match="names an input as a tool: find_order"):
        read_library(tmp_path)


#: Input names no program spells, and what Python reads each as.
UNSPELLED = [
    ("class", "which Python reads as a keyword"),
    ("a-b", "which is no Python identifier"),
    ("", "which is no Python identifier"),
    ("\N{MATHEMATICAL FRAKTUR CAPITAL U}", "which Python reads as 'U'"),
    ("\ufb01x", "which Python reads as 'fix'"),
    ("__debug__", "which Python reads as its constant"),
]


@pytest.mark.parametrize(
    ("name", "why"), UNSPELLED, ids=["keyword", "hyphen", "empty", "fraktur", "ligature", "debug"]
)
def test_a_task_input_no_program_spells_is_refused_naming_what_python_reads(
    name: str, why: str
) -> None:
    # A program holds an input by its name, and Python reads none of these as that name.
    said = f"task 't': no program spells its input {name!r}, {why}"
    whole = {"type": "object", "properties": {name: {"type": "string"}}, "required": [name]}
    for inputs in ({name: {"type": "string"}}, whole):
        with pytest.raises(ValueError, match=f"^{re.escape(said)}$"):
            read_task("t", inputs, {"type": "string"})


@pytest.mark.parametrize("name", ["stop", "retry", "ToolError"])
def test_a_task_input_named_as_a_name_of_the_program_s_language_is_refused(name: str) -> None:
    """A program spells `stop`, `retry` and `ToolError` as the language's own, and has no other
    spelling of them, so an input so named is what Python would call or test an error against
    there: the planner wrote each in a weak program, which the reader then refused. Held by no
    program, as one not required is, the name is no input's."""
    said = f"task 't' names an input as a name of the program's language: {name}"
    whole = {"type": "object", "properties": {name: {"type": "string"}}, "required": [name]}
    for inputs in ({name: {"type": "string"}}, whole):
        with pytest.raises(ValueError, match=f"^{re.escape(said)}$"):
            read_task("t", inputs, {"type": "string"})
    unheld = {"type": "object", "properties": {name: {}, "ok": {}}, "required": ["ok"]}
    assert read_task("t", unheld, {"type": "string"}).optional == {name}


def test_a_task_input_named_by_no_text_is_refused() -> None:
    inputs: Any = {1: {"type": "string"}}
    with pytest.raises(ValueError, match=r"^task 't': no program spells its input 1, which is no"):
        read_task("t", inputs, {"type": "string"})


def test_a_task_holds_each_input_python_spells_and_names_one_it_does_not_require() -> None:
    # A soft keyword is a name, and an input not required is held by no program.
    for name in ("match", "_", "é", "U", "fix", "__debug", "debug__"):
        assert list(read_task("t", {name: {"type": "string"}}, {"type": "string"}).held) == [name]
    names = [name for name, _ in UNSPELLED]
    properties = {name: {} for name in [*names, "ok"]}
    whole = {"type": "object", "properties": properties, "required": ["ok"]}
    task = read_task("t", whole, {"type": "string"})
    assert list(task.held) == ["ok"]
    assert task.optional == frozenset(names)


def test_a_library_whose_task_holds_an_input_no_program_spells_is_refused(tmp_path: Path) -> None:
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [LOOKUP]}), encoding="utf-8")
    task = {"name": "posing", "inputs": {"order-id": {"type": "string"}}, "goal": {}}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    with pytest.raises(ValueError, match="no program spells its input 'order-id'"):
        read_library(tmp_path)


#: Key names a record may hold, a trailing `?` among them, as a JSON key may carry one.
KEYS = st.text(alphabet="ab?", min_size=1, max_size=3)
INTEGER = compile_schema({"type": "integer"})


@settings(max_examples=300, deadline=None)
@given(
    typed=st.dictionaries(KEYS, st.booleans(), max_size=3),
    value=st.dictionaries(KEYS, st.one_of(st.integers(-2, 2), st.text(max_size=1)), max_size=4),
    closed=st.booleans(),
)
def test_a_record_holds_the_objects_carrying_each_key_as_written(
    *, typed: dict[str, bool], value: dict[str, object], closed: bool
) -> None:
    # Each field takes integers or anything; the record is read against its definition.
    fields = {key: INTEGER if integral else anything for key, integral in typed.items()}
    inside = all(
        key in value and (not integral or isinstance(value[key], int))
        for key, integral in typed.items()
    ) and (not closed or set(value) <= set(typed))
    assert record_of(fields, closed=closed).is_valid(value) == inside


#: Field sets holding a record inside, each read otherwise were the records inside closed.
NESTED: list[dict[str, Any]] = [
    {"required": ["a"]},
    {"required": ["a?"]},
    {"not": {"required": ["a"]}},
    {"not": {"properties": {"a": {"type": "integer"}}}},
    {"not": {"maxProperties": 1}},
    {"oneOf": [{"required": ["a"]}, {"required": ["b"]}]},
    {"oneOf": [{"required": ["a"]}, {"properties": {"b": {"type": "integer"}}}]},
    {"if": {"required": ["a"]}, "then": {"const": {"a": 1}}},
    {"dependentRequired": {"a": ["b"]}},
    {"dependentSchemas": {"a": {"required": ["b"]}}},
    {"properties": {"a": {"type": "object", "not": {"required": ["b"]}}}, "required": ["a"]},
]
INNER = st.dictionaries(
    KEYS, st.one_of(st.integers(-1, 1), st.text(max_size=1), st.just({"b": 1})), max_size=3
)


@settings(max_examples=600, deadline=None)
@given(
    schema=st.sampled_from(NESTED),
    value=INNER,
    key=st.sampled_from(["f", "f?"]),
    beside=st.booleans(),
    closed=st.booleans(),
)
def test_a_record_s_field_lies_in_the_set_it_is_given(
    *, schema: dict[str, Any], value: dict[str, Any], key: str, beside: bool, closed: bool
) -> None:
    """A record says which keys it holds, and nothing of the records inside its fields' sets."""
    values = compile_schema({"type": "object", **schema})
    record = record_of({key: values, **({"g": INTEGER} if beside else {})}, closed=closed)
    held = {key: value, **({"g": 1} if beside else {})}
    assert record.is_valid(held) == values.is_valid(value)
    assert record.is_valid({**held, "more": 1}) == (not closed and values.is_valid(value))


def _embedded(inner: dict[str, object], *, required: bool) -> dict[str, Any]:
    """Return an output whose `a` is a resource of its own, its `T` apart from the root's."""
    key: dict[str, object] = {"required": ["k"]} if required else {}
    return {
        "$id": "https://example.com/root",
        "type": "object",
        "$defs": {"T": {"type": "object", "properties": {"k": {"type": "string"}}, **key}},
        "properties": {
            "a": {
                "$id": "https://example.com/inner",
                "$defs": {"T": {"type": "object", "properties": {"k": {"type": "integer"}}, **key}},
                **inner,
            }
        },
        "required": ["a"],
    }


def _bound(output: object, source: str) -> dict[str, tuple[str, tuple[object, ...]]]:
    """Return each link of ``source``, binding `get`'s result to `use`, with its verdict."""
    tools = {
        "get": read_contract(
            {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output}
        ),
        "use": read_contract(
            {
                "name": "use",
                "inputSchema": {
                    "type": "object",
                    "properties": {"k": {"type": "string"}},
                    "required": ["k"],
                },
            }
        ),
    }
    links = verify(read_program(source), tools, read_task("use", {}, True)).links
    return {link.claim: (link.verdict, link.counterexample) for link in links}


def test_a_result_field_through_its_resource_s_own_definitions_is_a_slot_of_that_set() -> None:
    # `a`'s `#/$defs/T` is its resource's, an integer `k`, where the root's holds a string: the
    # walk resolves it against the base of the schema holding it, and `k` is the integers' slot.
    output = _embedded({"$ref": "#/$defs/T"}, required=True)
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output})
    assert ("a", "k") in [slot.path for slot in get.results]
    assert get.result("a", "k").values.is_valid(1)
    assert not get.result("a", "k").values.is_valid("x")
    verdict, found = _bound(output, "r = get()\nu = use(k=r.a.k)\nreturn r")["r.a.k <= use.k"]
    assert verdict == "refuted"
    assert all(isinstance(value, int) for value in found)


def test_a_field_read_its_record_refuses_takes_any_value() -> None:
    output = _embedded({"$ref": "#/$defs/T"}, required=False)
    source = 'r = get()\nif "k" in r.a:\n    u = use(k=r.a.k)\n    return r\nreturn r'
    verdict, found = _bound(output, source)["r.a.k <= use.k"]
    assert verdict != "proven"
    assert all(isinstance(value, int) for value in found)


def test_a_loop_over_items_the_walk_misreads_is_asked_of_the_array() -> None:
    # The walk resolves `T` from the document's root, a string; the array's own resource says
    # an integer. The walk's reading is dropped, and the array is asked: no item is a string.
    output = _embedded({"type": "array", "items": {"$ref": "#/$defs/T"}}, required=False)
    output["$defs"] = {"T": {"type": "string"}}
    output["properties"]["a"]["$defs"] = {"T": {"type": "integer"}}
    links = _bound(output, "r = get()\nfor k in r.a:\n    u = use(k=k)\nreturn r")
    verdict, found = links["k <= use.k"]
    assert verdict == "refuted"
    assert all(isinstance(value, int) for value in found)
    assert links["return r <= goal"] == ("proven", ())


ASKED = {"name": "posing", "inputs": {"id": {"type": "string"}}, "goal": {}}


@pytest.mark.parametrize(
    ("files", "refused", "match"),
    [
        ({"tasks.json": {"tasks": [{**ASKED, "dept": 9}]}}, ValueError, "'dept' is no key"),
        ({"tasks.json": {"tasks": [{**ASKED, "depth": 0}]}}, ValueError, "'depth' is a positive"),
        ({"tasks.json": {"tasks": [{**ASKED, "depth": "9"}]}}, ValueError, "'depth' is a positive"),
        ({"tasks.json": {"task": [ASKED]}}, ValueError, "tasks.json: 'task' is no key"),
        ({"tasks.json": {"tasks": [{**ASKED, "errors": "yes"}]}}, TypeError, "'errors' is true"),
        ({"tools.json": {"tools": [LOOKUP], "trusted": "true"}}, TypeError, "'trusted' is true"),
        ({"policies.json": {"policy": []}}, ValueError, "policies.json: 'policy' is no key"),
        ({"tasks.json": {"tasks": [{**ASKED, "goals": [{}]}]}}, ValueError, "one of the two"),
        (
            {"tasks.json": {"tasks": [{"name": "p", "inputs": {}, "goals": []}]}},
            TypeError,
            "`goals` is a list",
        ),
    ],
    ids=[
        "task-key",
        "depth-0",
        "depth-str",
        "file-key",
        "errors",
        "trusted",
        "policies-file-key",
        "goal-and-goals",
        "no-goals",
    ],
)
def test_a_library_file_holding_a_key_no_reader_reads_is_refused_by_name(
    tmp_path: Path, files: dict[str, object], refused: type[Exception], match: str
) -> None:
    written = {"tools.json": {"tools": [LOOKUP]}, "tasks.json": {"tasks": [ASKED]}} | files
    for name, document in written.items():
        (tmp_path / name).write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(refused, match=match):
        read_library(tmp_path)


def test_a_task_s_goals_are_read_in_the_order_it_prefers_them(tmp_path: Path) -> None:
    first, second = {"type": "integer"}, {"type": "string"}
    ordered = {"name": "p", "inputs": {}, "goals": [first, second]}
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [LOOKUP]}), encoding="utf-8")
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [ordered]}), encoding="utf-8")
    (problem,) = read_library(tmp_path).problems
    assert [schema for _, schema in problem.task.preferred] == [first, second]
    assert problem.task.goal.is_valid(1)
    assert problem.task.goal.is_valid("a")
    assert not problem.task.goal.is_valid(None)


def test_a_task_s_depth_is_read_with_the_task(tmp_path: Path) -> None:
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [LOOKUP]}), encoding="utf-8")
    (tmp_path / "tasks.json").write_text(
        json.dumps({"tasks": [{**ASKED, "depth": 9}, {**ASKED, "name": "undeclared"}]}),
        encoding="utf-8",
    )
    first, second = read_library(tmp_path).problems
    assert (first.depth, second.depth) == (9, None)


UUID = {"type": "string", "format": "uuid"}
GRASP_BY_ID = {
    "name": "grasp",
    "inputSchema": {"type": "object", "properties": {"object_id": UUID}, "required": ["object_id"]},
    "outputSchema": {
        "type": "object",
        "properties": {
            "ok": {"type": "boolean"},
            "held": {"type": "object", "properties": {"id": UUID}},
        },
        "required": ["ok", "held"],
    },
}
HEARD = {
    "name": "grasp what was heard",
    "inputs": {"heard": {"type": "string"}},
    "goal": {"type": "boolean"},
}


def test_a_format_is_read_as_an_assertion_in_every_set_a_contract_holds_where_asked() -> None:
    annotated, asserted = read_contract(GRASP_BY_ID), read_contract(GRASP_BY_ID, assert_format=True)
    spoken = {"object_id": "the red cup please"}
    assert annotated.accepts.is_valid(spoken)
    assert not asserted.accepts.is_valid(spoken)
    assert not asserted.argument("object_id").values.is_valid("the red cup please")
    # A field read from a result's slot later is read alike.
    held = next(slot for slot in asserted.results if slot.path == ("held",))
    assert held.asserted
    assert not field_slot(held, "id").values.is_valid("the red cup please")
    assert field_slot(
        next(s for s in annotated.results if s.path == ("held",)), "id"
    ).values.is_valid("the red cup please")


def test_a_refusal_under_a_dynamic_reference_names_where_the_value_fails() -> None:
    """A list whose items the dynamic scope resolves to texts, and a tree each of whose children is
    the strict one, refuse an integer at its index: by the keyword that refuses it where one is
    found, and by valgebra's code where none is."""
    texts = {
        "$id": "https://example.com/texts",
        "$ref": "list",
        "$defs": {
            "list": {
                "$id": "list",
                "type": "array",
                "items": {"$dynamicRef": "#item"},
                "$defs": {"any": {"$dynamicAnchor": "item"}},
            },
            "text": {"$dynamicAnchor": "item", "type": "string"},
        },
    }
    tree = {
        "$id": "https://example.com/strict",
        "$dynamicAnchor": "node",
        "$ref": "tree",
        "$defs": {
            "tree": {
                "$id": "tree",
                "$dynamicAnchor": "node",
                "type": "object",
                "properties": {"children": {"items": {"$dynamicRef": "#node"}}},
            }
        },
    }
    names = frozenset({"children"})
    assert failures(compile_schema(texts), ["a", 1], names, texts) == "[1]: string_type"
    assert failures(compile_schema(tree), {"children": [{}, 1]}, names, tree) == (
        "children[1]: $dynamicRef"
    )


@pytest.mark.left_open
@pytest.mark.parametrize("asserted", [True, False])
def test_a_listed_name_is_held_to_the_format_beside_the_list_where_asserted(
    *, asserted: bool
) -> None:
    """`use` takes records whose names are a listed address, "x" being none: a record carrying "x"
    is inside its argument's set only where `format` annotates."""
    names = {"type": "object", "propertyNames": {"enum": ["a@b.c", "x"], "format": "email"}}
    given = {"type": "object", "properties": {"x": True}, "additionalProperties": False}

    def taking(schema: dict[str, Any]) -> dict[str, Any]:
        return {"type": "object", "properties": {"m": schema}, "required": ["m"]}

    tools: list[dict[str, Any]] = [
        {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": taking(given)},
        {"name": "use", "inputSchema": taking(names), "outputSchema": {"type": "object"}},
    ]
    read = {tool["name"]: read_contract(tool, assert_format=asserted) for tool in tools}
    assert read["use"].accepts.is_valid({"m": {"x": 1}}) is not asserted
    task = read_task("t", {}, {"type": "object"}, assert_format=asserted)
    program = read_program("c1 = look()\nc2 = use(m=c1.m)\nreturn c2")
    (link,) = [one for one in verify(program, read, task).links if one.claim == "c1.m <= use.m"]
    assert link.verdict == ("refuted" if asserted else "proven")
    unread = "no validator asserts the `format` of use.m, which c1.m may not hold"
    assert link.assumed == (() if asserted else (unread,))


def test_a_library_asserting_format_tests_free_text_before_it_fills_an_id(tmp_path: Path) -> None:
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [HEARD]}), encoding="utf-8")
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [GRASP_BY_ID]}), encoding="utf-8")
    assert not asserts_format(tmp_path)
    loose = read_library(tmp_path)
    unguarded = plan(loose.tools, loose.problems[0].task)
    assert unguarded.strong
    assert unguarded.program is not None
    assert render(unguarded.program) == "c1 = grasp(object_id=heard)\nreturn c1.ok"
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": [GRASP_BY_ID], "assertFormat": True}), encoding="utf-8"
    )
    assert asserts_format(tmp_path)
    strict = read_library(tmp_path)
    guarded = plan(strict.tools, strict.problems[0].task)
    assert not guarded.strong
    assert guarded.program is not None
    assert render(guarded.program).startswith("if heard in grasp.object_id:\n")


def test_a_live_server_s_tools_are_trusted_where_the_library_says_so(tmp_path: Path) -> None:
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [ASKED]}), encoding="utf-8")
    (tmp_path / "tools.json").write_text("{}", encoding="utf-8")
    live = {"find_order": read_contract(LOOKUP)}
    assert not read_library(tmp_path, live).tools["find_order"].trusted
    (tmp_path / "tools.json").write_text(json.dumps({"trusted": True}), encoding="utf-8")
    assert read_library(tmp_path, live).tools["find_order"].trusted


DETECTED_ID = {"type": "string", "pattern": "^obj_[0-9]+$"}
GRASPED_ID = {"type": "string", "pattern": "^grs_[0-9]+$"}
METERS = {
    "type": "object",
    "properties": {
        "unit": {"const": "m"},
        "value": {"type": "number", "minimum": 0, "maximum": 20},
    },
    "required": ["unit", "value"],
}


def _listed(name: str, arguments: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "inputSchema": {"type": "object", "properties": arguments, "required": [*arguments]},
        "outputSchema": {"type": "object", "properties": result, "required": [*result]},
        "annotations": {"readOnlyHint": True},
    }


DETECTED = _listed(
    "detect_object",
    {"name": {"type": "string"}},
    {"object_id": DETECTED_ID, "confidence": {"type": "number", "minimum": 0, "maximum": 1}},
)
POSE_SPEC = _listed("estimate_pose", {"object_id": DETECTED_ID}, {"distance": METERS})
REACHED = {
    **METERS,
    "properties": {**METERS["properties"], "value": {"minimum": 0.2, "maximum": 0.6}},
}
PICKED = _listed("grasp", {"object_id": DETECTED_ID, "distance": REACHED}, {"grasp_id": GRASPED_ID})
FOUND = {"object_id": "obj_1", "confidence": 0.5}


def test_a_result_read_closed_holds_no_key_its_schema_does_not_declare() -> None:
    shut = read_contract(DETECTED, closed_results=True)
    assert shut.returns is not None
    assert shut.declared is not None
    assert shut.returns.is_valid(FOUND)
    assert not shut.returns.is_valid({**FOUND, "unit": "m"})
    assert shut.declared.is_valid({**FOUND, "unit": "m"})
    assert shut.result().values.is_valid(FOUND)
    assert not shut.result().values.is_valid({**FOUND, "unit": "m"})
    # A field keeps the set its record declares.
    assert shut.result("confidence").schema == read_contract(DETECTED).result("confidence").schema
    assert read_contract(DETECTED).declared is None


def test_an_inherited_result_read_closed_admits_the_server_s_result() -> None:
    base = {"type": "object", "properties": {"object_id": DETECTED_ID}, "required": ["object_id"]}
    inherited = {
        "$defs": {"Base": base},
        "allOf": [{"$ref": "#/$defs/Base"}],
        "properties": {"confidence": {"type": "number"}},
        "required": ["confidence"],
    }
    shut = read_contract({**DETECTED, "outputSchema": inherited}, closed_results=True)
    assert shut.returns is not None
    assert shut.returns.is_valid(FOUND)
    assert not shut.returns.is_valid({**FOUND, "unit": "m"})
    assert shut.returns.relation_to(nothing) == "not_subset"
    # `additionalProperties` sees no property the `allOf` declares, and empties the result.
    adjacent = compile_schema({**inherited, "additionalProperties": False})
    assert adjacent.relation_to(nothing) == "subset"


def test_a_whole_result_read_closed_fills_no_argument_its_declared_keys_miss() -> None:
    task = read_task("pick", {"name": {"type": "string"}}, GRASPED_ID)
    listing = [DETECTED, POSE_SPEC, PICKED]
    loose = {c.name: c for c in map(read_contract, listing)}
    found = plan(loose, task)
    assert found.program is not None
    assert "distance=c1)" in render(found.program)
    shut = {c.name: c for c in (read_contract(t, closed_results=True) for t in listing)}
    found = plan(shut, task)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = detect_object(name=name)\n"
        "c2 = estimate_pose(object_id=c1.object_id)\n"
        "if c2.distance in grasp.distance:\n"
        "    c3 = grasp(object_id=c1.object_id, distance=c2.distance)\n"
        "    return c3.grasp_id\n"
        "else:\n"
        "    stop(c2.distance)"
    )
    assert "c2.distance -> grasp.distance, from the output of estimate_pose read closed" in (
        found.assumed
    )
    links = verify(found.program, shut, task).links
    assert all(link.verdict == "proven" for link in links)
    bound = [link for link in links if link.claim.startswith("c2.distance <=")]
    assert bound
    assert all(link.assumed == ("the output of estimate_pose read closed",) for link in bound)


def test_a_library_reads_results_closed_where_it_says_so(tmp_path: Path) -> None:
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [DETECTED]}), encoding="utf-8")
    assert not reads_closed(tmp_path)
    assert read_library(tmp_path).tools["detect_object"].declared is None
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": [DETECTED], "closedResults": True}), encoding="utf-8"
    )
    assert reads_closed(tmp_path)
    assert read_library(tmp_path).tools["detect_object"].declared is not None
    shut = {"detect_object": read_contract(DETECTED, closed_results=True)}
    assert read_library(tmp_path, shut).tools["detect_object"].declared is not None
    with pytest.raises(ValueError, match="these tools were read open: detect_object"):
        read_library(tmp_path, {"detect_object": read_contract(DETECTED)})


def test_a_result_the_companion_cannot_close_is_refused_naming_its_tool() -> None:
    wide = {
        "anyOf": [
            {"type": "object", "properties": {f"k{i}": {"type": "integer"}}, "required": [f"k{i}"]}
            for i in range(8)
        ]
    }
    read_contract({**DETECTED, "outputSchema": wide})
    with pytest.raises(Unsupported, match="tool 'detect_object': its output schema read closed"):
        read_contract({**DETECTED, "outputSchema": wide}, closed_results=True)


def test_an_argument_record_over_a_result_read_closed_names_the_assumption() -> None:
    related = {
        **PICKED,
        "inputSchema": {**PICKED["inputSchema"], "dependentRequired": {"distance": ["object_id"]}},
    }
    task = read_task("pick", {"name": {"type": "string"}}, GRASPED_ID)
    source = (
        "c1 = detect_object(name=name)\n"
        "c2 = estimate_pose(object_id=c1.object_id)\n"
        "if c2.distance in grasp.distance:\n"
        "    c3 = grasp(object_id=c1.object_id, distance=c2.distance)\n"
        "    return c3.grasp_id\n"
        "stop(c2.distance)\n"
    )
    for closing, assumed in ((False, ()), (True, ("the output of detect_object read closed",))):
        listed = [read_contract(t, closed_results=closing) for t in (DETECTED, POSE_SPEC, related)]
        links = verify(read_program(source), {c.name: c for c in listed}, task).links
        (record,) = [link for link in links if link.claim.startswith("the arguments of grasp")]
        assert record.verdict == "proven"
        assert record.assumed[:1] == assumed


def test_a_required_argument_only_additional_properties_bounds_takes_its_set() -> None:
    """A required name no property declares lies in `additionalProperties` (Core, 10.3.2.3).

    It took any value, so a speed over the cap was proven to fill it; read from
    `additionalProperties`, it is refuted. Beside `patternProperties` the name may match a
    pattern, and the contract is no plain one, so the record link holds the whole.
    """
    capped = {"type": "number", "maximum": 2}
    root = {
        "type": "object",
        "properties": {"joint": {"type": "string"}},
        "required": ["joint", "speed"],
        "additionalProperties": capped,
    }
    done = {"type": "object", "properties": {"done": {"type": "boolean"}}, "required": ["done"]}
    move = read_contract({"name": "move_joint", "inputSchema": root, "outputSchema": done})
    assert move.argument("speed").schema == capped
    speed = read_contract(
        {
            "name": "read_speed",
            "inputSchema": {"type": "object"},
            "outputSchema": {
                "type": "object",
                "properties": {"v": {"type": "number"}},
                "required": ["v"],
            },
        }
    )
    checked = verify(
        read_program("c0 = read_speed()\nc1 = move_joint(joint=j, speed=c0.v)\nreturn c1.done\n"),
        {"move_joint": move, "read_speed": speed},
        read_task("t", {"j": {"type": "string"}}, {"type": "boolean"}),
    )
    verdicts = {link.claim: link.verdict for link in checked.links}
    assert verdicts["c0.v <= move_joint.speed"] == "refuted"
    patterned = {**root, "patternProperties": {"^s": {"type": "number"}}}
    loose = read_contract({"name": "move_joint", "inputSchema": patterned, "outputSchema": done})
    assert loose.argument("speed").schema is True
    assert not loose.plain


def test_a_task_fixing_an_argument_it_reads_fresh_is_refused() -> None:
    # A constant is written into the program and read at no time, so it is never fresh.
    with pytest.raises(ValueError, match=r"grasp\.distance is fixed to a constant and read fresh"):
        read_task(
            "t",
            {},
            True,
            constants={"grasp": {"distance": 0.3}},
            fresh={"grasp": ["distance"]},
        )
    read_task("t", {}, True, constants={"grasp": {"distance": 0.3}}, fresh={"grasp": ["force"]})


class _Rows(list[Any]):
    """A list a caller's own class holds, as a JSON array."""


class _Fields(dict[str, Any]):
    """A dict a caller's own class holds, as a JSON object."""


#: JSON values as Python's readers return them, infinities and NaN among their numbers, and
#: integers past the float range, which they read whole; lists and dicts a caller's own class
#: holds, which a contract's set holds as JSON's.
_READ = st.recursive(
    st.none()
    | st.booleans()
    | st.integers()
    | st.integers(10**308, 10**310)
    | st.floats(allow_nan=True, allow_infinity=True)
    | st.text(max_size=3),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.lists(inner, max_size=3).map(_Rows)
        | st.dictionaries(st.text(max_size=3), inner, max_size=3)
        | st.dictionaries(st.text(max_size=3), inner, max_size=3).map(_Fields)
    ),
    max_leaves=12,
)


@settings(max_examples=400, deadline=None)
@given(_READ)
def test_the_finite_values_are_those_holding_no_number_that_is_not_finite(value: Any) -> None:
    # The set the gate reads and the walk a task's constants are read by are one set, and the
    # walk's path leads to the number it returns.
    found = nonfinite(value)
    assert FINITE.is_valid(value) == (found is None)
    if found is not None:
        path, number = found
        here = value
        for step in path:
            here = here[step]
        assert here is number
        assert not math.isfinite(number)


#: A text as Python holds one, a lone surrogate among its characters.
_ANY_TEXT = st.text(st.sampled_from("ab\u00e9\U0001f600\ud800\udfff"), max_size=3)
_HELD = st.recursive(
    st.none() | st.integers() | st.floats() | _ANY_TEXT,
    lambda inner: st.lists(inner, max_size=3) | st.dictionaries(_ANY_TEXT, inner, max_size=3),
    max_leaves=8,
)


@settings(max_examples=400, deadline=None)
@given(_HELD)
def test_a_value_a_request_carries_is_one_its_utf_8_text_reads_back_as(value: Any) -> None:
    """`unsent` names what stands in the way, a number before a text."""
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=False).encode()
    except ValueError:  # An infinity, or `UnicodeEncodeError` for a lone surrogate.
        assert not SENT.is_valid(value)
        number = "a number its server reads as null"
        written = "a text holding a lone surrogate, which no request carries"
        assert unsent(value, frozenset()).endswith(number if nonfinite(value) else written)
    else:
        assert SENT.is_valid(value)
        assert json.loads(text) == value


@pytest.mark.parametrize(
    ("value", "told"),
    [
        ({"text": "\ud800"}, "text: a text holding"),
        ({"text": ["a", "\u00e9\udfff"]}, "text[1]: a text holding"),
        ({"text": {"\ud800": 1}}, "text.*: a text holding"),
        ({"text": 1, "\ud800": 1}, "*: a text holding"),
        ({"text": "\ud800", "n": math.inf}, "n: a number"),
        ({"other": "\ud800"}, "*: a text holding"),
        ({"text": ("a",)}, "a value JSON does not write"),
    ],
    ids=[
        "a field",
        "an item",
        "a key below",
        "a key",
        "a number first",
        "a name withheld",
        "no JSON",
    ],
)
def test_what_no_request_carries_is_named_by_its_place(value: Any, told: str) -> None:
    assert unsent(value, frozenset({"text", "n"})).startswith(told)


@pytest.mark.parametrize(
    ("value", "held"),
    [
        (math.inf, "inf"),
        (-math.inf, "-inf"),
        (math.nan, "nan"),
        ([1, {"a": math.inf}], "inf"),
        ([{"a": math.inf}, [1]], "inf"),
        (json.loads("1e999"), "inf"),
    ],
    ids=["infinity", "below", "nan", "nested", "beside-a-list", "past-the-float-range"],
)
def test_a_task_fixing_an_argument_to_a_number_no_program_writes_is_refused(
    value: Any, held: str
) -> None:
    # Python reads 1e999 as inf, and the planner wrote it as `inf`, a name the program does not
    # hold, in a plan it called strong.
    refused = (
        rf"^task 't' fixes walk\.x to a value holding {re.escape(held)}, which no program "
        "writes: a constant is a finite JSON number$"
    )
    with pytest.raises(ValueError, match=refused):
        read_task("t", {}, True, constants={"walk": {"x": value}})
    read_task("t", {}, True, constants={"walk": {"x": 1e308}})


#: A tool taking rows that each hold a name and a number in bounds, and no other key.
SEARCH = read_contract(
    {
        "name": "search",
        "inputSchema": {
            "type": "object",
            "properties": {
                "rows": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string", "maxLength": 8},
                            "balance": {"type": "number", "minimum": -1000, "maximum": 1000},
                        },
                        "required": ["name", "balance"],
                        "additionalProperties": False,
                    },
                }
            },
            "required": ["rows"],
            "additionalProperties": False,
        },
    }
)


def test_a_refusal_of_a_value_failing_everywhere_lists_three_failures() -> None:
    rows = [{"name": f"t{n}", "balance": 5000} for n in range(1800)]
    named = SEARCH.names()
    assert failures(SEARCH.accepts, {"rows": rows}, named, SEARCH.schemas[0]) == (
        "rows[0].balance: maximum 1000; rows[1].balance: maximum 1000; "
        "rows[2].balance: maximum 1000"
    )
    two = [*rows[:2], {"name": "t", "balance": 0}]
    assert failures(SEARCH.accepts, {"rows": two}, named) == (
        "rows[0].balance: union_error; rows[1].balance: union_error"
    )


#: The arguments of a listing: an integer bounded below and a string one of two values.
RUNS = {
    "type": "object",
    "properties": {"limit": {"type": "integer", "minimum": 1}, "kind": {"enum": ["open", "paid"]}},
    "additionalProperties": False,
}


def _of(**properties: Any) -> dict[str, Any]:
    """Return a schema of arguments whose ``properties`` may point at a month's days."""
    return {"type": "object", "properties": properties, "$defs": {"month": MONTH}}


MONTH = {"type": "integer", "maximum": 31}
_SEVENS = "days: multipleOf 7"
#: Two records told apart by a tag: one that neither lists is refused by both alike.
_PLACED = {
    "oneOf": [
        {"type": "object", "properties": {"on": {"const": tag}}, "required": ["on"]}
        for tag in ("shelf", "floor")
    ]
}


@pytest.mark.parametrize(
    ("schema", "arguments", "named"),
    [
        (RUNS, {"limit": 0}, "limit: minimum 1"),
        (RUNS, {"kind": "void"}, 'kind: enum ["open", "paid"]'),
        (RUNS, {"limit": 0, "kind": "void"}, 'kind: enum ["open", "paid"]; limit: minimum 1'),
        (RUNS, {"limit": 2, "secret": "s3cr3t"}, "*: additionalProperties"),
        (
            {**RUNS, "$schema": "http://json-schema.org/draft-07/schema#"},
            {"limit": 0},
            "limit: minimum 1",
        ),
        (
            {"type": "object", "properties": {"runs": {"type": "array", "items": RUNS}}},
            {"runs": [{"limit": 1}, {"limit": 0}]},
            "runs[1].limit: minimum 1",
        ),
        (
            {"type": "object", "properties": {"kind": {"const": {"limit": 1}}}},
            {"kind": {"limit": 0}},
            'kind.*: const {"limit": 1}',
        ),
        (_of(days={"type": ["integer", "null"]}), {"days": "x"}, 'days: type ["integer", "null"]'),
        (_of(days={"$ref": "#/$defs/month"}), {"days": 40}, "days: maximum 31"),
        (_of(days={"allOf": [{"minimum": 1}, {"multipleOf": 7}]}), {"days": 8}, _SEVENS),
        (_of(to={"pattern": "^a"}), {"to": "b"}, "to: pattern"),
        (_of(to={"not": {"type": "string"}}), {"to": "b"}, "to: not"),
        (_of(to={"enum": ["x" * 76]}), {"to": "b"}, f'to: enum ["{"x" * 76}"]'),
        (_of(to={"enum": ["x" * 77]}), {"to": "b"}, "to: enum"),
        (_of(to={"const": "caf\u00e9 \ud800"}), {"to": "b"}, r'to: const "caf\u00e9 \ud800"'),
        (_of(to={"type": "array", "minItems": 1}), {"to": []}, "to: minItems 1"),
        (_of(to={"const": None}), {"to": 0}, "to: const null"),
        (_of(to=_PLACED), {"to": {"on": "void"}}, "to.on: oneOf"),
        (
            _of(to={"properties": {"day": MONTH}, "unevaluatedProperties": False}),
            {"to": {"day": 40, "secret": 1}},
            "to.day: maximum 31; to.*: unevaluatedProperties",
        ),
    ],
)
def test_a_refusal_names_the_keyword_a_failure_breaks_and_no_value(
    schema: dict[str, Any], arguments: dict[str, Any], named: str
) -> None:
    # An integer's bound fails in valgebra as a union of two kinds, so its code names no bound.
    contract = read_contract(
        {"name": "list_runs", "inputSchema": schema, "outputSchema": {"type": "object"}}
    )
    written = contract.refused(arguments)
    assert written == named
    assert not {"void", "s3cr3t", "secret"} & set(re.split(r"[^a-z0-9]+", written))


@pytest.mark.parametrize("levels", [3, 100])
def test_a_list_holding_one_part_too_many_is_refused_however_deep_its_parts(levels: int) -> None:
    """valgebra's walk stops in a part of 100 levels, which is then counted neither in nor out."""
    named = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    part = {"allOf": [named], "properties": {"kid": {"$ref": "#/$defs/part"}}}
    one = {
        "type": "array",
        "contains": {"$ref": "#/$defs/part"},
        "minContains": 0,
        "maxContains": 1,
    }
    schema = {"type": "object", "properties": {"kit": one}, "$defs": {"part": part}}
    contract = read_contract({"name": "pack", "inputSchema": schema, "outputSchema": schema})
    held: dict[str, Any] = {"name": "a"}
    for _ in range(levels):
        held = {"name": "a", "kid": held}
    for values in (contract.accepts, contract.returns):
        assert values is not None
        assert [values.is_valid({"kit": [1, *[held] * many]}) for many in (1, 2)] == [True, False]


#: A keyword of each kind a refusal names the value of, and a value outside every set it draws.
_ASKED = (
    st.builds(lambda n: {"maximum": n}, st.integers(-9, 9) | st.floats(-9, 9))
    | st.builds(lambda n: {"type": "array", "minItems": n}, st.integers(1, 9))
    | st.builds(lambda n: {"type": "array", "maxItems": 0, "minItems": n}, st.just(0))
    | st.builds(lambda text: {"const": text}, st.text(max_size=90))
    | st.builds(lambda texts: {"enum": texts}, st.lists(st.text(max_size=20), min_size=1))
    | st.sampled_from([{"type": "boolean"}, {"type": ["null", "boolean"]}])
)


@given(asked=_ASKED, one=st.integers(10, 10**6), other=st.integers(10, 10**6))
@settings(deadline=None)
def test_a_refusal_s_bound_is_the_contract_s_whatever_value_it_refuses(
    asked: dict[str, Any], one: int, other: int
) -> None:
    """Two values refused at one place by one keyword are refused in one text."""
    contract = read_contract({"name": "put", "inputSchema": _of(v=asked)})
    values: list[Any] = [one, other]
    if "maxItems" in asked:
        values = [[one], [other, other]]
    written, again = (contract.refused({"v": value}) for value in values)
    assert written == again
    (failure,) = failed(
        contract.accepts, {"v": values[0]}, contract.names(), contract.schemas[False]
    )
    keyword = failure.keyword
    assert keyword is not None
    told = json.dumps(asked[keyword])
    told = told[1:-1] if keyword == "type" and isinstance(asked["type"], str) else told
    assert failure.bound == (told if len(told) <= 80 else None)
    assert written == f"v: {keyword}" + ("" if failure.bound is None else f" {failure.bound}")


@given(
    rows=st.lists(
        st.dictionaries(
            st.sampled_from(["name", "balance", "secret"]),
            st.integers(-2000, 2000) | st.text(max_size=12) | st.none(),
        )
        | st.integers(),
        max_size=6,
    )
)
@settings(deadline=None)
def test_a_refusal_lists_the_first_three_failures_the_full_report_holds(rows: list[Any]) -> None:
    arguments = {"rows": rows}
    try:
        SEARCH.accepts.validate(arguments)
    except ValidationError as error:
        full = error.errors
    else:
        full = []
    written = [
        "".join(
            f"[{step}]" if isinstance(step, int) else f".{'*' if step == 'secret' else step}"
            for step in cast("tuple[str | int, ...]", failure["path"])
        ).removeprefix(".")
        + f": {failure['code']}"
        for failure in full
    ]
    expected = "; ".join(written[:3]) if full else "no failure valgebra names"
    assert failures(SEARCH.accepts, arguments, SEARCH.names()) == expected


@pytest.mark.parametrize("schema", [{"const": 1e400}, {"enum": [1e400]}])
def test_a_constant_past_the_float_range_is_proven_inside_no_other(schema: dict[str, Any]) -> None:
    # `json.loads` reads 1e400 as an infinity. Read as no value, the constant would lie inside
    # every argument, and a link passing it on would be proven.
    read: dict[str, Any] = {
        "name": "read_level",
        "inputSchema": {"type": "object"},
        "outputSchema": {"type": "object", "properties": {"v": schema}, "required": ["v"]},
    }
    write: dict[str, Any] = {
        "name": "write_level",
        "inputSchema": {"type": "object", "properties": {"v": {"const": 0}}, "required": ["v"]},
        "outputSchema": {
            "type": "object",
            "properties": {"done": {"type": "boolean"}},
            "required": ["done"],
        },
    }
    tools = {tool["name"]: read_contract(tool) for tool in (read, write)}
    program = read_program("c0 = read_level()\nc1 = write_level(v=c0.v)\nreturn c1.done\n")
    checked = verify(program, tools, read_task("t", {}, {"type": "boolean"}))
    verdicts = {link.claim: link.verdict for link in checked.links}
    assert verdicts["c0.v <= write_level.v"] == "refuted"


def _returning(schema: dict[str, Any]) -> Contract:
    """Return a tool whose result is ``schema``."""
    return read_contract(
        {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": schema}
    )


def test_the_fields_a_program_may_read_are_listed_once() -> None:
    """The result and a field it guarantees come first, then the one a test of its key opens."""
    inner = {"type": "object", "properties": {"b": TOTAL}}
    look = _returning({"type": "object", "properties": {"r": inner}, "required": ["r"]})
    assert [slot.path for slot in look.returned()] == [(), ("r",), ("r", "b")]
    assert look.returned() is look.returned()
    assert _returning(TOTAL).returned() == _returning(TOTAL).results


def _record_schema(**properties: object) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": sorted(properties)}


STATUS = {"enum": ["open", "lost"]}
TOTAL = {"type": "integer", "minimum": 0, "maximum": 9}
NULL = {"type": "null"}
PLAIN_FIELDS = _record_schema(status=STATUS, total=TOTAL, note={"type": "string", "pattern": "^n"})


def test_a_contract_shows_a_value_of_its_fields_members() -> None:
    """The record of the fields it guarantees comes first, then it with each key it may hold."""
    look = _returning(_record_schema(order=PLAIN_FIELDS, count=TOTAL))
    (shown,) = look.shown()
    assert shown["count"] == 0
    assert shown["order"]["status"] == "open"
    assert shown["order"]["note"].startswith("n")
    assert look.result().values.is_valid(shown)
    wider = _record_schema(status=STATUS)
    wider["properties"]["more"] = TOTAL
    assert list(_returning(wider).shown()) == [{"status": "open"}, {"status": "open", "more": 0}]
    assert list(_returning({"type": "string", "pattern": "^n$"}).shown()) == ["n"]
    assert list(_returning({"type": "object"}).shown()) == [{}]


def test_a_contract_shows_nothing_of_a_field_with_no_member_known() -> None:
    empty = {"type": "integer", "minimum": 5, "maximum": 4}
    assert list(_returning(_record_schema(status=STATUS, total=empty)).shown()) == []


@pytest.mark.parametrize(
    ("schema", "members"),
    [
        ({"enum": ["lost", 2, None]}, ("lost", 2, None)),
        ({"const": 0.5}, (0.5,)),
        ({"type": "integer", "minimum": 3, "maximum": 9}, (3, 9, 6)),
        ({"type": "number", "exclusiveMinimum": 0.5, "maximum": 4}, (4, 2)),
        ({"type": "string", "minLength": 4, "maxLength": 4}, None),
        ({"type": "array", "minItems": 3, "items": TOTAL}, None),
    ],
    ids=["enum", "const", "range", "open", "length", "array"],
)
def test_a_slot_s_members_are_those_its_schema_names(
    schema: dict[str, Any], members: tuple[Any, ...] | None
) -> None:
    """Where it names none, one is drawn, and each lies in the slot's set."""
    slot = _returning(_record_schema(at=schema)).result("at")
    found = slot.members()
    assert found
    assert all(map(slot.values.is_valid, found))
    assert members is None or found[: len(members)] == members
    assert slot.members() is found


@pytest.mark.parametrize(
    ("schema", "members", "every"),
    [
        ({"enum": ["lost", 2, None]}, ("lost", 2, None), True),
        ({"const": True}, (True,), True),
        ({"type": "boolean"}, (True, False), True),
        ({"type": ["null", "boolean"]}, (None, True, False), True),
        ({"$ref": "#/$defs/Ended"}, ("done", "lost"), True),
        ({"allOf": [{"type": "string"}, {"$ref": "#/$defs/Ended"}]}, ("done", "lost"), True),
        ({"$ref": "#/$defs/Ended", "enum": ["lost", "late"]}, ("lost",), True),
        ({"anyOf": [{"$ref": "#/$defs/Ended"}, NULL]}, ("done", "lost", None), True),
        ({"oneOf": [{"enum": [1, "a"]}, {"enum": [True, "b"]}]}, (1, "a", True, "b"), True),
        ({"anyOf": [{"enum": ["a", "b"]}, {"enum": ["b", "c"]}]}, ("a", "b", "c"), True),
        ({"anyOf": [{"type": "string"}, NULL]}, (None,), False),
        ({"type": ["string", "null"], "pattern": "^a"}, (None,), False),
        ({"type": ["string", "null"], "not": NULL}, (), False),
        ({"anyOf": [{"oneOf": [{"const": ""}, {"pattern": "^a"}]}, NULL]}, ("", None), False),
        ({"anyOf": [{"pattern": "^a"}, {"const": "b"}], "oneOf": [{"enum": ["b"]}]}, ("b",), True),
        (
            {"type": ["string", "null"], "anyOf": [{"const": "b"}, {"minLength": 2}]},
            (None, "b"),
            False,
        ),
        (
            {"anyOf": [{"const": "b"}, {"minLength": 2}], "allOf": [{"type": ["string", "null"]}]},
            ("b", None),
            False,
        ),
        ({"type": "string"}, (), False),
        ({}, (), False),
        (True, (), False),
    ],
    ids=[
        "enum",
        "const",
        "boolean",
        "null-or-boolean",
        "referenced",
        "applied",
        "beside-a-reference",
        "referenced-or-null",
        "one-of",
        "listed-twice",
        "text-or-null",
        "types",
        "null-refused",
        "nested",
        "either-keyword",
        "types-beside-a-branch",
        "a-branch-beside-types",
        "text",
        "anything",
        "true",
    ],
)
def test_the_members_a_schema_lists_are_read_through_its_references_and_its_alternatives(
    schema: Any, members: Any, every: Any
) -> None:
    """Each is a value of the slot's set, and where the schema lists them all the set is theirs."""
    shape = _record_schema(at=schema) | {"$defs": {"Ended": {"enum": ["done", "lost"]}}}
    slot = _returning(shape).result("at")
    found = slot.alternatives()
    assert found == (members, every)
    assert list(map(type, found[0])) == list(map(type, members))
    if every:
        assert slot.values.relation_to(compile_schema({"enum": list(found[0])})) == "subset"
    assert slot.alternatives() is found


def test_a_listed_value_its_asserted_format_refuses_is_neither_listed_nor_a_member() -> None:
    """The schema lists it, and the set read with formats asserted holds it not."""
    dated = {"enum": ["soon", "2026-11-25"], "format": "date"}
    spec = {"name": "look", "inputSchema": {"type": "object"}}
    look = read_contract({**spec, "outputSchema": _record_schema(on=dated)}, assert_format=True)
    assert look.result("on").listed() == ("2026-11-25",)
    assert look.result("on").members() == ("2026-11-25",)
    assert read_contract({**spec, "outputSchema": _record_schema(on=dated)}).result(
        "on"
    ).listed() == ("soon", "2026-11-25")


def test_a_declared_field_s_slot_is_read_once_and_an_undeclared_one_is_not_kept() -> None:
    """The schema's properties bound what a slot keeps, whatever keys programs read."""
    whole = _returning(PLAIN_FIELDS).result()
    assert field_slot(whole, "total") is field_slot(whole, "total")
    assert field_slot(whole, "total").path == ("total",)
    assert field_slot(whole, "other") is not field_slot(whole, "other")
    assert replace(whole) == whole
    assert field_slot(replace(whole), "total") is not field_slot(whole, "total")


@pytest.mark.parametrize(
    "values",
    [[1], [True], [1.5], ["a", None], [[1, {"a": 1}]], [float("inf")], [10**400], [], ["\ud83d"]],
    ids=["one", "true", "fraction", "text", "nested", "infinite", "large", "none", "surrogate"],
)
def test_a_listed_set_is_the_enum_s_whether_its_text_was_read_or_not(values: list[Any]) -> None:
    """Equal texts list one set: `1` and `true` are two."""
    assert listed(values) == compile_schema({"enum": values})
    assert listed(tuple(values)) is listed(values)
    assert listed([1]) != listed([True])


def test_a_test_s_sides_and_an_inclusion_are_those_asked_afresh() -> None:
    weight = compile_schema({"type": "integer", "minimum": 1, "maximum": 30})
    light = compile_schema({"type": "integer", "minimum": 1, "maximum": 10})
    kept, left = sides(weight, light)
    assert kept == intersection(weight, light)
    assert left == intersection(weight, complement(light))
    assert sides(weight, light) is sides(weight, light)
    for values, target in itertools.product((weight, light, kept, left), repeat=2):
        assert inside(values, target) == values.relation_to(target)
        assert meet(values, target) == intersection(values, target).relation_to(nothing)
        assert apart(values, target) == (meet(values, target) == "subset")


def test_a_refusal_names_each_line_once_and_gives_each_failure_by_its_parts() -> None:
    # Two keys the contract does not name read alike, so the refusal names them once; `failed`
    # gives each failure, its path, keyword, location and code, and never the keys themselves.
    schema = {
        "type": "object",
        "properties": {"run_id": {"type": "string"}},
        "additionalProperties": False,
    }
    values = compile_schema(schema)
    value = {"x": 1, "y": 2, "run_id": 3}
    named = frozenset({"run_id"})
    assert failures(values, value, named, schema) == "run_id: type string; *: additionalProperties"
    extra = Failure((None,), "additionalProperties", "/additionalProperties", "extra_forbidden")
    assert list(failed(values, value, named, schema)) == [
        Failure(("run_id",), "type", "/properties/run_id/type", "string_type", "string"),
        extra,
        extra,
    ]
    assert [one.keyword for one in failed(values, value, named)] == [None, None, None]


#: A document as written in an older draft, which the companion's sampler refuses: it reads a
#: document upgraded, as `read_contract`, `read_task` and `read_sets` upgrade each they read.
OLDER = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "string",
    "pattern": "^ord_[0-9]+$",
}


def test_a_slot_the_sampler_cannot_draw_from_has_no_member_and_leaves_the_seed_s_stream() -> None:
    # No value the schema names lies in the set, and none is drawn, so the slot knows no member;
    # its stream draws nothing and is left at the seed's state, for a walk to draw on from.
    slot = Slot("look", ("id",), OLDER, compile_schema(OLDER), required=True, root=OLDER)
    assert slot.values.is_valid("ord_1")
    assert slot.members() == ()
    values, state = slot.stream(7, 4)
    assert values == ()
    assert state == random.Random(7).getstate()
    assert slot.stream(7, 4) == (values, state)


def test_a_slot_the_sampler_cannot_draw_from_holds_the_value_its_const_names() -> None:
    """A value the schema names is tried before any draw, so the slot knows it undrawn."""
    named = OLDER | {"const": "ord_7"}
    slot = Slot("look", ("id",), named, compile_schema(named), required=True, root=named)
    assert slot.stream(7, 4)[0] == ()
    assert slot.members() == ("ord_7",)


def test_a_draw_the_sampler_refuses_raises_and_no_draw_after_it_is_kept(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A refused draw may leave the stream anywhere, so its path no longer names the state: each
    # stream drawing after one is a path of its own, never met twice, and nothing is kept.
    kept: dict[tuple[Any, ...], object] = {}
    monkeypatch.setattr("valgebra_planning.contracts._KEPT", kept)
    monkeypatch.setattr("valgebra_planning.contracts._MET", set())
    text = {"type": "string", "maxLength": 8}
    for _ in range(2):
        stream = Stream(("seed", 3), random.Random(3))
        with pytest.raises(Unsupported, match="draft-07"):
            stream.draw(OLDER, OLDER, 4)
        assert stream.named == ()
        assert stream.draw(text, text, 4)
    assert kept == {}
    # The same draw on the seed's path, met twice, is kept.
    for _ in range(2):
        Stream(("seed", 3), random.Random(3)).draw(text, text, 4)
    assert len(kept) == 1


def _chained(links: int) -> dict[str, Any]:
    """Return an output whose field ``a`` names its record through ``links`` bare references."""
    defs: dict[str, Any] = {f"r{at}": {"$ref": f"#/$defs/r{at + 1}"} for at in range(1, links)}
    defs[f"r{links}"] = _record_schema(id={"type": "string"})
    return {**_record_schema(a={"$ref": "#/$defs/r1"}), "$defs": defs}


def test_a_field_behind_any_chain_of_bare_references_is_a_slot_of_its_set() -> None:
    # The walk follows bare references any length, to a cycle: twelve deep, the record's field is
    # a slot as two deep, holding its own set.
    near, far = _returning(_chained(2)), _returning(_chained(12))
    assert [slot.path for slot in near.results] == [(), ("a",), ("a", "id")]
    assert [slot.path for slot in far.results] == [(), ("a",), ("a", "id")]
    assert far.result("a").values.is_valid({"id": "x"})
    assert not far.result("a").values.is_valid({"id": 5})
    assert not field_slot(near.result("a"), "id").values.is_valid(5)
    assert not field_slot(far.result("a"), "id").values.is_valid(5)


def test_a_field_naming_its_own_resource_s_definitions_is_a_slot_of_that_set() -> None:
    # `k` names `#/$defs/K` of the resource `a` sits in, which the companion reads under that
    # resource's base, compiled whole or apart: `k` is a slot of the integers, beside `n`.
    inner = {
        "$id": "https://example.com/inner",
        **_record_schema(k={"$ref": "#/$defs/K"}, n={"type": "string"}),
        "$defs": {"K": {"type": "integer"}},
    }
    look = _returning(_record_schema(a=inner))
    assert [slot.path for slot in look.results] == [(), ("a",), ("a", "k"), ("a", "n")]
    assert look.result("a", "k").values.is_valid(1)
    assert not look.result("a", "k").values.is_valid("x")
    assert look.result().values.is_valid({"a": {"k": 1, "n": "x"}})
    assert not look.result().values.is_valid({"a": {"k": "x", "n": "x"}})


#: A list holding itself, which no JSON text writes.
_LOOP: list[Any] = []
_LOOP.append(_LOOP)


@pytest.mark.parametrize(
    "value", [Decimal("1.5"), {1, 2}, _LOOP], ids=["decimal", "set", "circular"]
)
def test_a_value_no_json_text_holds_is_refused_as_its_enum_is(value: object) -> None:
    with pytest.raises(Unsupported) as direct:
        compile_schema({"enum": [value]})
    with pytest.raises(Unsupported) as read:
        listed([value])
    assert str(read.value) == str(direct.value)


@pytest.mark.parametrize(
    ("keyword", "value", "said"),
    [
        ("required", "a", "keyword 'required' holds 'a'"),
        ("minProperties", "x", "minProperties 'x' is not a non-negative integer"),
    ],
)
def test_an_inputs_object_no_schema_may_be_is_refused_as_a_tool_s_inputs_are(
    keyword: str, value: str, said: str
) -> None:
    # Its properties were listed and the object never compiled: a `required` that is no list
    # read as no input required, and the task as holding none.
    inputs = {"type": "object", "properties": {"a": {"type": "string"}}, "required": ["a"]}
    inputs[keyword] = value
    with pytest.raises(Unsupported, match=said):
        read_task("t", inputs, {"type": "string"})
    with pytest.raises(Unsupported, match=said):
        read_contract({"name": "t", "inputSchema": inputs})


def _referenced(count: int) -> dict[str, Any]:
    """Return an object schema a root reaches through ``count`` bare references."""
    defs: dict[str, Any] = {f"r{i}": {"$ref": f"#/$defs/r{i + 1}"} for i in range(count - 1)}
    defs[f"r{count - 1}"] = {
        "type": "object",
        "properties": {"a": {"type": "string"}},
        "required": ["a"],
    }
    return {"$ref": "#/$defs/r0", "$defs": defs}


@pytest.mark.parametrize("count", [1, 2, 9, 40])
def test_a_chain_of_references_is_read_beside_type_object_and_refused_bare(count: int) -> None:
    # MCP 2026-07-28 gives an `inputSchema` the literal `type: "object"`, and the SDK client
    # refuses a listing whose root is a bare `$ref`: the library path refuses it as well, and
    # reads the chain once the root states the literal beside it. A task's inputs are this
    # package's own form, and a bare chain is read as their one schema.
    chain = _referenced(count)
    listing = {"name": "t", "inputSchema": {"type": "object", **chain}}
    (argument,) = read_contract(listing).arguments
    assert (argument.tool, argument.path, argument.required) == ("t", ("a",), True)
    assert argument.values.is_valid("x")
    assert not argument.values.is_valid(1)
    with pytest.raises(Unsupported, match=r'root does not state type: "object"$'):
        read_contract({"name": "t", "inputSchema": chain})
    task = read_task("t", chain, True)
    assert (list(task.held), task.optional) == (["a"], frozenset())
    assert task.held["a"][0].values == argument.values


@pytest.mark.parametrize(
    "root",
    [_referenced(1), {"type": ["object"], "properties": {"a": {"type": "string"}}}],
    ids=["bare-reference", "type-list"],
)
def test_a_library_listing_a_tool_whose_root_states_no_literal_object_is_refused(
    tmp_path: Path, root: dict[str, Any]
) -> None:
    # The MCP SDK client refuses a listing holding either root, and the library path refuses it.
    tools = {"tools": [{"name": "t", "inputSchema": root}]}
    (tmp_path / "tools.json").write_text(json.dumps(tools), encoding="utf-8")
    with pytest.raises(Unsupported, match='root does not state type: "object"'):
        read_library(tmp_path)


#: The definitions a root names its arguments through.
_ARGUMENTS: dict[str, Any] = {
    "args": {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
        "required": ["a"],
    }
}
#: Roots stating `type: "object"`, each naming its arguments in a form of its own, with the names
#: every record holds: a plain root, one requiring a name no property declares, a `$ref` and an
#: `allOf` beside the literal, a property an `allOf` narrows, a `oneOf` of records, a dependency,
#: and an `allOf` no object meets.
ROOT_FORMS: dict[str, tuple[dict[str, Any], set[str]]] = {
    "plain": (
        {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "required": ["a"],
        },
        {"a"},
    ),
    "undeclared": (
        {
            "type": "object",
            "properties": {"b": {"type": "integer"}},
            "required": ["a", "b"],
            "additionalProperties": {"type": "string"},
        },
        {"a", "b"},
    ),
    "reference": ({"type": "object", "$ref": "#/$defs/args", "$defs": _ARGUMENTS}, {"a"}),
    "all-of": (
        {
            "type": "object",
            "allOf": [{"$ref": "#/$defs/args"}, {"required": ["b"]}],
            "$defs": _ARGUMENTS,
        },
        {"a", "b"},
    ),
    "narrowed": (
        {
            "type": "object",
            "properties": {"k": {"enum": ["x", "y", "z"]}},
            "required": ["k"],
            "allOf": [{"properties": {"k": {"enum": ["x", "y"]}}}],
        },
        {"k"},
    ),
    "one-of": (
        {
            "type": "object",
            "oneOf": [
                {
                    "properties": {"k": {"const": "x"}, "x": {"type": "string"}},
                    "required": ["k", "x"],
                },
                {
                    "properties": {"k": {"const": "y"}, "y": {"type": "integer"}},
                    "required": ["k", "y"],
                },
            ],
        },
        {"k"},
    ),
    "dependent": (
        {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"type": "integer"}},
            "dependentRequired": {"a": ["b"]},
        },
        set(),
    ),
    "empty": (
        {
            "type": "object",
            "allOf": [
                {"properties": {"a": {"type": "string"}}, "additionalProperties": False},
                {"properties": {"b": {"type": "integer"}}, "required": ["b"]},
            ],
        },
        set(),
    ),
}


@pytest.mark.parametrize("form", ROOT_FORMS)
def test_each_root_form_is_read_alike_by_read_contract_read_task_and_read_tool(form: str) -> None:
    # One reading lists a root's names, the companion's, each name's set the meet of what every
    # branch says there (Attouche et al. 2024, §4.5): a plain root names its arguments itself, in
    # the sets the companion lists. A name is required where every record holds it, as each
    # branch of the `oneOf` requires `k`, and a root no object meets names none.
    root, holding = ROOT_FORMS[form]
    contract = read_contract({"name": "t", "inputSchema": root})
    task = read_task("t", root, True)
    arguments = {slot.path[0]: slot.values for slot in contract.arguments}
    listed = Compiler(root).properties()
    assert set(arguments) == set(listed)
    for name, values in listed.items():
        held = arguments[name]
        assert values.relation_to(held) == held.relation_to(values) == "subset"
    assert contract.accepts == read_tool({"name": "t", "inputSchema": root}).arguments
    assert {slot.path[0] for slot in contract.arguments if slot.required} == holding
    assert contract.plain is (form in {"plain", "undeclared"})
    assert {var: slots[0].values for var, slots in task.held.items()} == {
        name: arguments[name] for name in holding
    }
    assert task.optional == frozenset(arguments) - holding


#: An object whose `r` one `allOf` branch declares, `r` required: through the branch, through a
#: `$ref` beside `type: "object"`, and declared at the root and narrowed and required by branches.
COMPOSED = {
    "all-of": {
        "type": "object",
        "allOf": [{"properties": {"r": {"type": "integer"}}, "required": ["r"]}],
    },
    "reference": {
        "type": "object",
        "$ref": "#/$defs/out",
        "$defs": {"out": {"properties": {"r": {"type": "integer"}}, "required": ["r"]}},
    },
    "narrowed": {
        "type": "object",
        "properties": {"r": {"type": "integer"}},
        "allOf": [{"required": ["r"]}, {"properties": {"r": {"minimum": 0}}}],
    },
}


@pytest.mark.parametrize("form", COMPOSED)
def test_a_result_s_field_is_read_from_every_object_holding_of_the_result(form: str) -> None:
    # Each object an `allOf` or a `$ref` applies holds of every result, so a field one declares
    # and one requires is a slot, `below` reads it, and its set is the meet of its declarations:
    # where a branch narrows `r` to at least 0, -1 is no member.
    output = COMPOSED[form]
    contract = read_contract(
        {"name": "g", "inputSchema": {"type": "object"}, "outputSchema": output}
    )
    whole = contract.result()
    assert [slot.path for slot in contract.results] == [(), ("r",)]
    assert whole.declared() == ("r",)
    for slot in (contract.result("r"), field_slot(whole, "r")):
        assert slot.values.is_valid(2)
        assert not slot.values.is_valid("2")
        assert slot.values.is_valid(-1) is (form != "narrowed")


def test_a_task_input_s_field_one_declaration_requires_is_a_slot_of_every_declaration() -> None:
    # `a` is declared by a branch narrowing `n` and by the `$ref`'s target, which requires `n`:
    # `a.n` is a slot, holding the integers the target gives and the branch narrows to 0 and up.
    row = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    narrowing = {"properties": {"a": {"properties": {"n": {"minimum": 0}}}}}
    root = {
        "type": "object",
        "$ref": "#/$defs/args",
        "allOf": [narrowing],
        "$defs": {"args": {"properties": {"a": row}, "required": ["a"]}},
    }
    held = read_task("t", root, True).held["a"]
    assert [slot.path for slot in held] == [(), ("n",)]
    assert held[1].values.is_valid(3)
    assert not held[1].values.is_valid(-1)


def test_an_item_an_all_of_branch_declares_is_a_slot_with_its_fields() -> None:
    # The array's `items` sits in a branch: the item, and the field it requires, are slots.
    item = {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]}
    output = {
        "type": "object",
        "properties": {"xs": {"type": "array"}},
        "required": ["xs"],
        "allOf": [{"properties": {"xs": {"items": item}}}],
    }
    contract = read_contract(
        {"name": "g", "inputSchema": {"type": "object"}, "outputSchema": output}
    )
    items = item_slots(contract.result("xs"))
    assert [slot.path for slot in items] == [("xs", "[]"), ("xs", "[]", "k")]
    assert items[0].values.is_valid({"k": "a"})
    assert not items[0].values.is_valid({"k": 1})


def test_an_item_two_objects_declare_is_a_slot_of_their_meet_and_none_beside_a_prefix() -> None:
    # The array's own `items` requires `k`, and a branch narrows `k`: the item's `k` holds the
    # meet. A branch giving `prefixItems` reads the first items apart, so no item is a slot.
    item = {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]}
    narrowing = {"items": {"properties": {"k": {"enum": ["a", "b"]}}}}
    array = {"type": "array", "items": item, "allOf": [narrowing]}
    output = {"type": "object", "properties": {"xs": array}, "required": ["xs"]}
    contract = read_contract(
        {"name": "g", "inputSchema": {"type": "object"}, "outputSchema": output}
    )
    items = item_slots(contract.result("xs"))
    assert [slot.path for slot in items] == [("xs", "[]"), ("xs", "[]", "k")]
    assert items[1].values.is_valid("a")
    assert not items[1].values.is_valid("c")
    prefixed = {**array, "allOf": [narrowing, {"prefixItems": [{"type": "object"}]}]}
    output = {"type": "object", "properties": {"xs": prefixed}, "required": ["xs"]}
    contract = read_contract(
        {"name": "g", "inputSchema": {"type": "object"}, "outputSchema": output}
    )
    assert item_slots(contract.result("xs")) == ()


def test_a_name_two_objects_require_and_none_declares_takes_both_additional_schemas() -> None:
    # Each object's `additionalProperties` holds of every key it does not name, `z` among them.
    integers = {"required": ["z"], "additionalProperties": {"type": "integer"}}
    nonnegative = {"required": ["z"], "additionalProperties": {"minimum": 0}}
    root = {"type": "object", "allOf": [integers, nonnegative]}
    contract = read_contract({"name": "t", "inputSchema": root})
    assert contract.argument("z").schema == {"allOf": [{"type": "integer"}, {"minimum": 0}]}


def test_a_task_input_a_reference_lists_holds_the_fields_its_schema_guarantees() -> None:
    # An input the companion lists through a `$ref` holds the set it reads at the name, and the
    # slot of each field the declaring schema requires below, as a mapping's input does.
    row = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    args = {"properties": {"a": row}, "required": ["a"]}
    root = {"type": "object", "$ref": "#/$defs/args", "$defs": {"args": args}}
    held = read_task("t", root, True).held["a"]
    assert [slot.path for slot in held] == [(), ("n",)]
    field = read_task("t", {"a": row}, True).held["a"][1].values
    assert held[1].values.relation_to(field) == field.relation_to(held[1].values) == "subset"


def test_a_task_input_a_branch_of_the_root_makes_an_object_holds_the_fields_it_requires() -> None:
    # The root declares `p` without saying it is an object, which admits a value with no field;
    # its `anyOf` says it is one. The set read at the name is the meet of every keyword, and
    # `a` is held where valgebra proves that set inside the set selecting it, as the root's own
    # declaration alone holds no field.
    declared = {"properties": {"a": {"type": "integer"}}, "required": ["a"]}
    root = {
        "type": "object",
        "properties": {"p": declared},
        "required": ["p"],
        "anyOf": [{"properties": {"p": {"type": "object"}}}],
    }
    assert [slot.path for slot in read_task("t", root, True).held["p"]] == [(), ("a",)]
    assert [slot.path for slot in read_task("t", {"p": declared}, True).held["p"]] == [()]


def test_a_name_an_all_of_narrows_lists_the_values_its_set_holds() -> None:
    # The root's own `properties` lists `z`, which the branch beside it refuses: the slot draws
    # from the root's spelling, and lists and shows only what its set holds.
    contract = read_contract({"name": "t", "inputSchema": ROOT_FORMS["narrowed"][0]})
    assert contract.argument("k").listed() == ("x", "y")
    assert "k: Literal['x', 'y']" in stub(contract)


def test_an_argument_draws_from_a_schema_an_object_holding_of_every_record_gives() -> None:
    # The set is the companion's, and a sampler starts from the meet of every property the
    # objects holding of every record declare, one declaration itself; else from what such an
    # object's `additionalProperties` gives a name it requires; else from `true`, as for a name
    # only a branch of a `oneOf` declares.
    root = {
        "type": "object",
        "required": ["a", "d"],
        "allOf": [
            {"properties": {"a": {"type": "string"}}},
            {
                "properties": {"a": {}},
                "required": ["c"],
                "additionalProperties": {"type": "integer"},
            },
        ],
    }
    contract = read_contract({"name": "t", "inputSchema": root})
    assert [(s.path[0], s.schema, s.required) for s in contract.arguments] == [
        ("a", {"allOf": [{"type": "string"}, {}]}, True),
        ("c", {"type": "integer"}, True),
        ("d", True, True),
    ]
    reference = read_contract({"name": "t", "inputSchema": ROOT_FORMS["reference"][0]})
    assert reference.argument("a").schema is _ARGUMENTS["args"]["properties"]["a"]
    union = read_contract({"name": "t", "inputSchema": ROOT_FORMS["one-of"][0]})
    assert [slot.schema for slot in union.arguments] == [True, True, True]


def test_an_object_two_branches_apply_is_read_once(monkeypatch: pytest.MonkeyPatch) -> None:
    # A chain of definitions each applying the next twice is read an object at a time, its
    # references resolved once for each object holding one, not twice more at each link.
    resolved: list[str] = []
    resolve = Compiler.resolve

    def counted(self: Compiler, reference: str, *, within: object = None) -> object:
        resolved.append(reference)
        return resolve(self, reference, within=within)

    monkeypatch.setattr(Compiler, "resolve", counted)
    twice = [{"$ref": "#/$defs/d1"}, {"$ref": "#/$defs/d1"}]
    defs = {"d0": {"allOf": twice}, "d1": {"properties": {"a": {"type": "string"}}}}
    root = {"type": "object", "allOf": [{"$ref": "#/$defs/d0"}] * 2, "$defs": defs}
    assert contracts_module._applying(Compiler(root), root) == ({"a": {"type": "string"}}, set())
    assert resolved == ["#/$defs/d0", "#/$defs/d1", "#/$defs/d1"]


def test_a_call_to_a_tool_no_object_meets_is_refuted() -> None:
    contract = read_contract({"name": "t", "inputSchema": ROOT_FORMS["empty"][0]})
    links = critique("c1 = t()\nreturn c1\n", {"t": contract}, read_task("t", {}, True))
    assert ("the arguments of t <= its input schema", "refuted") in [
        (link.claim, link.verdict) for link in links.verification.links
    ]


#: The schemas a task gives an input it passes on as an argument.
GIVEN = [{"type": "string"}, {"type": "integer"}, {"const": "x"}, {"const": "y"}, {}]


def test_no_call_proven_on_a_root_form_passes_a_record_python_jsonschema_refuses() -> None:
    # Each task gives one or two names an input of one of `GIVEN`'s sets and calls the tool with
    # them. Where every link is proven, each record of the edge values and the constants its
    # inputs hold is one python-jsonschema accepts: a plain root's arguments alone, any other's
    # whole record proven inside the input set. Every root but the empty one proves a call.
    pool = [*EDGES, "x", "y"]
    proving: set[str] = set()
    for form, (root, _) in ROOT_FORMS.items():
        contract = read_contract({"name": "t", "inputSchema": root, "outputSchema": {}})
        oracle = Draft202012Validator(root)
        for size in (1, 2):
            for names in itertools.combinations("abkxy", size):
                for schemas in itertools.product(GIVEN, repeat=size):
                    task = read_task("t", dict(zip(names, schemas, strict=True)), True)
                    called = ", ".join(f"{name}={name}" for name in names)
                    program = f"c1 = t({called})\nreturn c1\n"
                    if not critique(program, {"t": contract}, task).verification.proven:
                        continue
                    proving.add(form)
                    held = [task.held[name][0].values for name in names]
                    for record in itertools.product(*([*filter(s.is_valid, pool)] for s in held)):
                        assert oracle.is_valid(dict(zip(names, record, strict=True))), (
                            form,
                            record,
                        )
    assert proving == set(ROOT_FORMS) - {"empty"}


def test_a_task_s_inputs_refused_name_how_they_were_read() -> None:
    # A schema is an object or a boolean, so inputs holding a list are one schema, and inputs
    # holding schemas alone a schema for each input: the refusal says which it read.
    with pytest.raises(Unsupported, match=r"^task 't' reads its inputs as one schema: keyword"):
        read_task("t", {"type": "object", "required": "a"}, True)
    with pytest.raises(Unsupported, match=r"^task 't' reads its input 'a' by its own schema: "):
        read_task("t", {"a": {"$ref": "#/$defs/none"}}, True)


def test_a_node_whose_properties_or_required_is_malformed_lists_no_property() -> None:
    # Every caller compiles the node first, and the companion refuses a `properties` that is no
    # object and a `required` that is no list, so no listing reaches this: the guard keeps such a
    # node from naming a property declared or an input required.
    assert _properties({"properties": ["a"], "required": ["a"]}) == ({}, frozenset())
    assert _properties({"properties": {"a": {}}, "required": "a"}) == ({}, frozenset())
    assert _properties({"properties": {"a": {}}, "required": ["a", 1]}) == (
        {"a": {}},
        frozenset({"a"}),
    )


@pytest.mark.left_open
def test_a_root_past_valgebra_s_limit_lists_what_the_objects_holding_of_every_record_name() -> None:
    # The companion reads no meet past valgebra's limit, and valgebra leaves undecided whether
    # every record holds `a`: the names the root and the object its `$ref` applies declare are
    # listed, each in the set it compiles to alone, required where one of them requires it, and
    # the whole record's link decides the rest.
    # They come in the order the companion lists names, sorted, though the root declares `c`
    # before its reference's.
    defs = PAST_LIMIT["$defs"]
    held = {**defs, "D13": {**defs["D13"], "required": ["a"]}}
    declared = {"c": {"type": "integer"}}
    root = {"type": "object", "properties": declared, "$ref": "#/$defs/D13", "$defs": held}
    with pytest.raises(Unsupported, match="schema is too large"):
        Compiler(root).properties()
    assert inside(compile_schema(root), having("a")) == "undecided"
    contract = read_contract({"name": "t", "inputSchema": root})
    assert [(s.path, s.required) for s in contract.arguments] == [
        (("a",), True),
        (("b",), False),
        (("c",), False),
    ]
    assert not contract.plain
    assert contract.argument("a").values.is_valid(_deep(1, 13))
    assert not contract.argument("a").values.is_valid(_deep("x", 13))
    assert read_task("t", root, True).held["a"][0].values.is_valid(_deep(1, 13))


def test_a_key_a_branch_of_the_result_alone_names_is_one_the_result_may_lack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The result's own keys are read through each branch, one every value carries left out, and
    a record below the root, or a root past valgebra's limit, reads none."""
    one, two = _record_schema(a=TOTAL), _record_schema(b=TOTAL)
    either = _returning({"type": "object", "anyOf": [one, two]})
    assert [(slot.path, slot.required) for slot in branch_slots(either.result())] == [
        (("a",), True),
        (("b",), True),
    ]
    assert [slot.values.is_valid(1) for slot in branch_slots(either.result())] == [True, True]
    assert [[slot.path for slot in one.opened] for one in either.optional()] == [[("a",)], [("b",)]]
    both = _returning({"type": "object", "anyOf": [one, _record_schema(a=TOTAL, b=TOTAL)]})
    assert [slot.path for slot in branch_slots(both.result())] == [("b",)]
    plain = _returning(one)
    monkeypatch.setattr(contracts_module.Compiler, "properties", None)
    assert branch_slots(plain.result()) == ()
    monkeypatch.undo()
    below = _returning({"type": "object", "properties": {"r": {"anyOf": [one, two]}}})
    assert [[slot.path for slot in one.opened] for one in below.optional()] == [[("r",)]]
    inner = {"type": "object", "properties": {"a": TOTAL}}
    rooted = {"type": "object", "properties": {"r": inner, "s": TOTAL}, "anyOf": [one, two]}
    assert [
        (one.record.path, [slot.path for slot in one.opened])
        for one in _returning(rooted).optional()
    ] == [((), [("r",)]), ((), [("s",)]), ((), [("a",)]), ((), [("b",)]), (("r",), [("r", "a")])]
    defs = PAST_LIMIT["$defs"]
    past = {"type": "object", "properties": {"c": TOTAL}, "$ref": "#/$defs/D13", "$defs": defs}
    assert branch_slots(_returning(past).result()) == ()


def test_a_result_is_empty_where_valgebra_proves_no_value_returned(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """valgebra answers once a contract, no value of it drawn; a tool with no output schema
    returns any value."""
    monkeypatch.setattr(contracts_module.Contract, "shown", None)
    shut: dict[str, Any] = {"required": ["a"], "additionalProperties": False}
    empty = _returning(_record_schema(a=TOTAL) | shut | {"not": {}})
    assert empty.empty()
    assert empty._empty == (True,)
    held = _returning(_record_schema(a=TOTAL) | shut)
    assert not held.empty()
    monkeypatch.setattr(contracts_module, "emptiness", None)
    assert empty.empty()
    assert not held.empty()
    assert not read_contract({"name": "f", "inputSchema": {"type": "object"}}).empty()


@pytest.mark.left_open
def test_a_result_valgebra_leaves_open_is_not_called_empty() -> None:
    """No value lies in `UNMET`, and a call of a tool returning it is written: the run says."""
    assert not _returning(_record_schema(a=UNMET) | {"required": ["a"]}).empty()


def test_a_key_s_absence_shows_each_field_valgebra_proves_a_value_lacking_it_carries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A value requiring one key of two lacks one only where it carries the other, one of three may
    carry neither of the others and lacking two carries the third, and a plain record is asked
    nothing."""
    shut: dict[str, Any] = {"required": [], "additionalProperties": False}
    either = {"anyOf": [{"required": ["a"]}, {"required": ["b"]}]}
    two = _returning(_record_schema(a=TOTAL, b=TOTAL) | shut | either)
    record = two.result()
    heads = [one.opened[0] for one in two.optional()]
    assert [slot.path for slot in two.absence(record, ["a"], heads)] == [("b",)]
    assert two._absence == {((), ("a",), ("a",)): False, ((), ("a",), ("b",)): True}
    monkeypatch.setattr(contracts_module, "inside", None)
    assert [slot.path for slot in two.absence(record, ["a"], heads)] == [("b",)]
    monkeypatch.undo()
    keys = {"a": TOTAL, "b": TOTAL, "c": TOTAL}
    one = {"oneOf": [{"required": [key]} for key in keys]}
    three = _returning(_record_schema(**keys) | shut | one)
    heads = [one.opened[0] for one in three.optional()]
    assert three.absence(three.result(), ["a"], heads[1:]) == ()
    assert [slot.path for slot in three.absence(three.result(), ["a", "b"], heads[2:])] == [("c",)]
    plain = _returning(_record_schema(**keys) | shut)
    assert plain.absence(plain.result(), ["a"], heads[1:]) == ()
    assert plain._absence == {}


_UUID = {"type": "string", "format": "uuid"}


def _opened_paths(contract: Contract) -> list[list[tuple[str, ...]]]:
    return [[slot.path for slot in one.opened] for one in contract.optional()]


def test_a_key_test_opens_a_field_the_record_s_own_keywords_make_its_value_carry() -> None:
    """`a` alone leaves `x` optional; the record's `allOf` requires it of every `a` it holds."""
    bound = {"allOf": [{"properties": {"a": {"required": ["x"]}}}]}
    field = {"type": "object", "properties": {"x": TOTAL}}
    assert _opened_paths(_returning({"type": "object", "properties": {"a": field}} | bound)) == [
        [("a",), ("a", "x")]
    ]


def test_each_field_a_test_opens_reads_a_format_as_its_contract_does() -> None:
    """A key test, a test of a value's listed members and a key a branch alone names each read the
    field the contract does, a format asserted where the contract asserts it."""
    member = {"type": "object", "properties": {"e": _UUID}, "required": ["e"]}
    tagged = [
        {"properties": {"k": _UUID, "t": {"const": tag}}, "required": ["t"]} for tag in (1, 2)
    ]
    schemas = [
        {"type": "object", "properties": {"a": member}},
        {
            "type": "object",
            "properties": {"o": {"anyOf": [{"type": "null"}, member]}},
            "required": ["o"],
        },
        {"type": "object", "oneOf": tagged},
    ]
    for schema in schemas:
        for asserted in (False, True):
            spec = {"name": "f", "inputSchema": {"type": "object"}, "outputSchema": schema}
            contract = read_contract(spec, assert_format=asserted)
            last = [one.opened[-1] for one in contract.optional()]
            assert [slot.values.is_valid("x") for slot in last] == [not asserted]


def test_a_test_of_listed_members_opens_the_fields_of_each_keyword_leaving_one_object() -> None:
    """Past the null test each value meets the object branch of the `anyOf` and of the `oneOf`,
    one reached through a reference, and carries both fields."""
    either = [{"type": "null"}, {"type": "object", "properties": {"a": TOTAL}, "required": ["a"]}]
    other = [{"type": "null"}, {"type": "object", "properties": {"b": TOTAL}, "required": ["b"]}]
    field = {"$ref": "#/$defs/o"}
    schema = {"type": "object", "$defs": {"o": {"anyOf": either, "oneOf": other}}}
    contract = _returning(schema | {"properties": {"o": field}, "required": ["o"]})
    assert _opened_paths(contract) == [[("o", "a"), ("o", "b")]]


def test_a_value_carrying_a_field_past_a_null_test_holds_an_object_there() -> None:
    """No field is guaranteed past the test, so the value is built of the narrowed slot alone."""
    loose = {"anyOf": [{"type": "null"}, {"type": "object", "properties": {"a": TOTAL}}]}
    contract = _returning({"type": "object", "properties": {"o": loose}, "required": ["o"]})
    assert contract.carrying(("o",)) == {"o": {}}


def test_a_member_test_passes_on_a_value_outside_its_members_and_each_failure_is_its_own() -> None:
    """A test on members passes a value outside them, and one failed leaves a value inside them,
    so tests failed on other members are other questions, each answer kept apart."""
    result = _returning(
        {"type": "object", "properties": {"a": {"enum": [1, 2, 3]}}, "required": ["a"]}
    )
    assert not result.carries(((("a",), (1, 2, 3)),))
    assert result.carries(((("a",), (1,)),))
    assert result.carries((), ((("a",), (1, 2)),))
    assert not result.carries((), ((("a",), (4,)),))


_A, _B = {"const": "a"}, {"enum": ["b", 1]}


@pytest.mark.parametrize(
    ("schema", "path", "held", "outside"),
    [
        (
            {"anyOf": [{"properties": {"u": _A}, "required": ["u", "v"]}, {"required": ["u"]}]},
            ("u",),
            ["a", 7, None],
            [],
        ),
        (
            {"oneOf": [{"properties": {"u": _A}, "required": ["u"]}, {"properties": {"u": _B}}]},
            ("u",),
            None,
            [],
        ),
        (
            {
                "if": {"required": ["k"]},
                "then": {"properties": {"u": _A}, "required": ["u"]},
                "else": {"properties": {"u": _B}, "required": ["u", "z"]},
            },
            ("u",),
            ["a", "b", 1],
            ["c", 2],
        ),
        ({"if": {"required": ["k"]}, "then": {"required": ["u"]}}, ("u",), None, []),
        ({"anyOf": [{"required": ["u"]}, True]}, ("u",), None, []),
        ({"anyOf": [False, {"properties": {"u": _A}, "required": ["u"]}]}, ("u",), ["a"], ["b"]),
        (
            {
                "properties": {"u": {"type": "string"}},
                "oneOf": [{"properties": {"u": _A}, "required": ["u"]}, {"$ref": "#/$defs/B"}],
                "$defs": {"B": {"properties": {"u": _B}, "required": ["u"]}},
            },
            ("u",),
            ["a", "b"],
            [1, "c"],
        ),
        (
            {
                "properties": {
                    "w": {
                        "type": "object",
                        "anyOf": [
                            {"properties": {"u": _A}, "required": ["u"]},
                            {"required": ["u"]},
                        ],
                    }
                },
                "required": ["w"],
            },
            ("w", "u"),
            ["a", 3],
            [],
        ),
        (
            {
                "properties": {"w": {"anyOf": [{"required": ["u"]}, {"required": ["u", "x"]}]}},
                "required": ["w"],
            },
            ("w", "u"),
            None,
            [],
        ),
        (
            {
                "anyOf": [
                    {
                        "properties": {
                            "u": {"type": "object", "properties": {"x": _A}, "required": ["x"]}
                        },
                        "required": ["u"],
                    },
                    {
                        "properties": {
                            "u": {
                                "type": "object",
                                "anyOf": [{"required": ["x", "y"]}, {"required": ["x"]}],
                            }
                        },
                        "required": ["u"],
                    },
                ]
            },
            ("u", "x"),
            ["a", True],
            [],
        ),
        (
            {
                "required": ["u"],
                "anyOf": [
                    {"properties": {"u": _A}, "required": ["u"]},
                    {"properties": {"u": _B}, "required": ["u"]},
                ],
            },
            ("u",),
            ["a", "b", 1],
            ["c"],
        ),
        (
            {
                "anyOf": [{"required": ["v"]}, True],
                "oneOf": [
                    {"properties": {"u": _A}, "required": ["u"]},
                    {"properties": {"u": _B}, "required": ["u"]},
                ],
            },
            ("u",),
            ["a", "b"],
            ["c"],
        ),
        (
            {
                "anyOf": [
                    {"properties": {"u": _A}, "required": ["u"]},
                    {"properties": {"u": _B}, "required": ["u"]},
                ],
                "oneOf": [
                    {"properties": {"u": _B}, "required": ["u"]},
                    {"properties": {"u": {"const": 2}}, "required": ["u"]},
                ],
            },
            ("u",),
            ["b", 1],
            ["a", 2],
        ),
        (
            {
                "anyOf": [
                    {
                        "properties": {"u": {"type": ["string", "integer"]}},
                        "required": ["u"],
                        "anyOf": [
                            {"properties": {"u": _A}, "required": ["u"]},
                            {"properties": {"u": {"const": 2}}, "required": ["u"]},
                        ],
                    },
                    {"properties": {"u": _B}, "required": ["u"]},
                ]
            },
            ("u",),
            ["a", 2, "b", 1],
            ["c"],
        ),
    ],
    ids=[
        "any-of",
        "one-branch-lacking",
        "if-then-else",
        "if-then-alone",
        "a-true-branch",
        "a-false-branch",
        "declared-and-referenced",
        "below-the-root",
        "a-branch-holding-no-object-alone",
        "a-union-inside-a-branch",
        "a-key-the-root-requires-and-no-object-declares",
        "a-union-beside-one-sharing-none",
        "two-unions-sharing-a-key",
        "a-branch-narrowing-its-key-by-its-own-union",
    ],
)
def test_a_field_every_branch_of_a_union_requires_is_one_every_result_carries(
    schema: dict[str, Any], path: tuple[str, ...], held: list[Any] | None, outside: list[Any]
) -> None:
    """Each value meets a branch, so a key each requires is carried, in the union of its sets."""
    results = {slot.path: slot for slot in _returning({"type": "object", **schema}).results}
    if held is None:
        assert path not in results
        return
    slot = results[path]
    assert [slot.values.is_valid(one) for one in [*held, *outside]] == [True] * len(held) + [
        False
    ] * len(outside)


def test_a_meet_or_a_union_with_any_value_is_the_other_schema_itself() -> None:
    """`true` adds nothing to a meet and takes in a union, and one schema given twice is read
    once, so a slot holds the schema as written; a branch requiring a name it does not declare
    gives it `true`."""
    assert contracts_module._met(_A, True) is _A
    assert contracts_module._met(True, _A) is _A
    assert contracts_module._met(_A, _B) == {"allOf": [_A, _B]}
    assert contracts_module._united([_A, _A]) is _A
    assert contracts_module._united([_A, True]) is True
    assert contracts_module._united([_A, False]) == {"anyOf": [_A, False]}
    assert contracts_module._united([_A, _B]) == {"anyOf": [_A, _B]}
    branch = {"required": ["u"]}
    assert contracts_module._branch_fields(Compiler(branch), branch, frozenset()) == {"u": True}


def test_a_union_whose_branch_reaches_itself_in_place_shares_no_field() -> None:
    """A branch whose own objects hold it again is read once: the union it lies in shares none."""
    root = {
        "$defs": {"R": {"anyOf": [{"$ref": "#/$defs/R"}, {"required": ["u"]}]}},
        "$ref": "#/$defs/R",
    }
    compiler = Compiler(root)
    assert contracts_module._shared(compiler, contracts_module._objects(compiler, root)) == {}


def test_a_field_every_branch_requires_is_read_through_a_union_of_references_in_a_branch() -> None:
    """One branch is itself a union of two definitions, each requiring `k`, and the other a
    reference to the first: every branch requires `k`, each reference read under the root."""
    keyed = {"type": "object", "properties": {"k": TOTAL}, "required": ["k"]}
    union = {
        "$defs": {"K": keyed, "L": {**keyed, "required": ["k", "z"]}},
        "anyOf": [
            {"anyOf": [{"$ref": "#/$defs/K"}, {"$ref": "#/$defs/L"}]},
            {"$ref": "#/$defs/K"},
        ],
    }
    assert [slot.path for slot in _returning({"type": "object", **union}).results] == [(), ("k",)]


_UNION_FIELDS = [{"const": "a"}, {"enum": ["a", 1]}, {"type": "integer"}, True]


@st.composite
def _unions(draw: st.DrawFn) -> dict[str, Any]:
    """Draw an object schema holding one union of records over `a` and `b`, some closed."""
    branch = st.fixed_dictionaries(
        {
            "properties": st.dictionaries(st.sampled_from("ab"), st.sampled_from(_UNION_FIELDS)),
            "required": st.lists(st.sampled_from("ab"), unique=True),
        },
        optional={"additionalProperties": st.sampled_from([False, *_UNION_FIELDS])},
    )
    branches = draw(st.lists(branch | st.just(False), min_size=1, max_size=3))
    kind = draw(st.sampled_from(["anyOf", "oneOf", "if"]))
    if kind == "if":
        then, otherwise = (branches * 2)[:2]
        return {"type": "object", "if": {"required": ["a"]}, "then": then, "else": otherwise}
    return {"type": "object", kind: branches}


@settings(max_examples=200, deadline=None)
@given(
    schema=_unions(),
    values=st.lists(
        st.dictionaries(st.sampled_from("ab"), st.sampled_from(["a", "b", 1, 2.5, None])),
        min_size=1,
        max_size=12,
    ),
)
def test_a_result_s_field_is_carried_by_every_value_the_schema_accepts_in_its_set(
    *, schema: dict[str, Any], values: list[dict[str, Any]]
) -> None:
    """Each field the contract reads is held, in its slot's set, by every value jsonschema takes."""
    fields = [slot for slot in _returning(schema).results if slot.path]
    accepted = [one for one in values if Draft202012Validator(schema).is_valid(one)]
    for slot in fields:
        (key,) = slot.path
        for one in accepted:
            assert key in one, (schema, one)
            assert slot.values.is_valid(one[key]), (schema, one, key)


@settings(max_examples=200, deadline=None)
@given(
    schema=_unions(),
    values=st.lists(
        st.dictionaries(st.sampled_from("ab"), st.sampled_from(["a", "b", 1, 2.5, None])),
        min_size=1,
        max_size=12,
    ),
)
def test_a_key_a_branch_alone_names_holds_a_value_of_the_schema_its_slot_reads(
    *, schema: dict[str, Any], values: list[dict[str, Any]]
) -> None:
    """Past a test showing the key, every value jsonschema takes holds there one the schema the
    branches give it admits: the schema is an upper bound of the key's set, read for its fields
    and members."""
    compiler = Compiler(schema)
    accepted = [one for one in values if Draft202012Validator(schema).is_valid(one)]
    for slot in branch_slots(_returning(schema).result()):
        (key,) = slot.path
        held = contracts_module.compiled(compiler, slot.schema)
        for one in accepted:
            if key in one:
                assert held.is_valid(one[key]), (schema, one, key, slot.schema)


def _closed(properties: dict[str, Any], *required: str) -> dict[str, Any]:
    """Return a record declaring ``properties`` and no other key, requiring ``required``."""
    return {"properties": properties, "required": list(required), "additionalProperties": False}


_C = {"enum": ["a", 1]}


@pytest.mark.parametrize(
    ("union", "schema"),
    [
        (
            {
                "anyOf": [
                    _closed({"a": _A, "b": _B}, "a", "b"),
                    _closed({"a": _A}, "a"),
                    _closed({"c": TOTAL}, "c"),
                ]
            },
            _A,
        ),
        (
            {
                "anyOf": [
                    _closed({"a": _A}, "a"),
                    _closed({"a": _B}, "a"),
                    _closed({"c": TOTAL}, "c"),
                ]
            },
            {"anyOf": [_A, _B]},
        ),
        (
            {"anyOf": [_closed({"a": _A}, "a"), {"properties": {"c": TOTAL}, "required": ["c"]}]},
            True,
        ),
        (
            {
                "anyOf": [
                    _closed({"a": _A}, "a"),
                    {**_closed({"c": TOTAL}, "c"), "additionalProperties": _B},
                ]
            },
            {"anyOf": [_A, _B]},
        ),
        (
            {
                "anyOf": [
                    _closed({"a": _A}, "a"),
                    {**_closed({}, "c"), "patternProperties": {"^c": TOTAL}},
                ]
            },
            True,
        ),
        ({"anyOf": [_closed({"a": _A}, "a"), False, _closed({"c": TOTAL}, "c")]}, _A),
        (
            {
                "anyOf": [_closed({"a": _C}, "a"), _closed({"c": TOTAL}, "c")],
                "oneOf": [_closed({"a": _B}, "a"), _closed({"c": TOTAL}, "c")],
            },
            {"allOf": [_C, _B]},
        ),
        (
            {
                "anyOf": [_closed({"a": _A}, "a"), _closed({"c": TOTAL}, "c")],
                "oneOf": [_closed({"c": TOTAL}, "c"), _closed({"d": TOTAL}, "d")],
            },
            False,
        ),
        ({"anyOf": [_closed({"a": _A}, "a"), True]}, True),
        (
            {
                "anyOf": [
                    {"allOf": [_closed({"a": _A}, "a"), {"type": "object"}]},
                    _closed({"c": TOTAL}, "c"),
                ]
            },
            _A,
        ),
    ],
    ids=[
        "one-schema-twice",
        "two-schemas",
        "a-branch-open-to-it",
        "a-branch-s-additional-properties",
        "a-branch-a-pattern-may-name-it",
        "a-false-branch",
        "two-unions",
        "a-union-letting-no-value-carry-it",
        "a-true-branch",
        "a-branch-declaring-it-beside-a-record-open-to-it",
    ],
)
def test_a_key_a_branch_alone_names_takes_the_schema_the_branches_give_it(
    union: dict[str, Any], schema: object
) -> None:
    """Each branch a value carrying the key may meet gives it its declaration, or what the
    branch gives an undeclared key, and the key takes their union, met across the unions; a
    record open to the key beside one declaring it gives the declaration alone."""
    slots = {
        slot.path: slot for slot in branch_slots(_returning({"type": "object", **union}).result())
    }
    assert slots[("a",)].schema == schema


def test_a_key_a_branch_alone_names_the_companion_refuses_apart_opens_nothing_below() -> None:
    """The branches give `k` one object held under two resources' bases, which compiled apart the
    companion refuses: the key's test opens the key alone, read as any value."""
    output, shared = _held_twice("record", required=True)
    branches = [output["properties"][name] | {"additionalProperties": False} for name in "ab"]
    union = {
        "$id": output["$id"],
        "type": "object",
        "anyOf": [*branches, _closed({"c": TOTAL}, "c")],
    }
    get = _returning(union)
    assert {slot.path: slot.schema for slot in branch_slots(get.result())}[("k",)] is shared
    opened = [[(slot.path, slot.schema) for slot in one.opened] for one in get.optional()]
    assert opened == [[(("c",), TOTAL)], [(("k",), True)]]


def test_a_key_a_branch_alone_names_reads_its_fields_under_the_root_with_its_formats() -> None:
    """The branch names `u` through a definition whose `d` is a date: the key's test opens `u`
    and `u.d`, read under the root with `format` asserted, so `x` is no value of `u.d`."""
    dated = {
        "type": "object",
        "properties": {"d": {"type": "string", "format": "date"}},
        "required": ["d"],
    }
    union = {
        "type": "object",
        "$defs": {"U": dated},
        "anyOf": [_closed({"u": {"$ref": "#/$defs/U"}}, "u"), _closed({"c": TOTAL}, "c")],
    }
    get = read_contract(
        {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": union},
        assert_format=True,
    )
    opened = {slot.path: slot for one in get.optional() for slot in one.opened}
    assert set(opened) == {("c",), ("u",), ("u", "d")}
    assert opened[("u", "d")].values.is_valid("2026-12-18")
    assert not opened[("u", "d")].values.is_valid("x")


def test_a_branch_whose_reference_its_object_cannot_resolve_gives_a_key_any_value() -> None:
    """A branch held under two resources' bases resolves its `$ref` under the root's, which
    defines none, though the walk reads it under the one it entered: it gives each key any value,
    an upper bound of what it gives."""
    shared: dict[str, Any] = {"$ref": "#/$defs/R"}
    held = {"$defs": {"R": _closed({"u": TOTAL}, "u")}}
    output = {
        "$id": "https://example.com/root",
        "type": "object",
        "allOf": [
            {"$id": "https://example.com/one", **held, "anyOf": [shared, _closed({"c": _B}, "c")]}
        ],
        "properties": {"t": {"$id": "https://example.com/two", **held, "anyOf": [shared]}},
    }
    get = _returning(output)
    assert [(slot.path, slot.schema) for slot in branch_slots(get.result())] == [
        (("c",), True),
        (("u",), True),
    ]


def _held_twice(shape: str, *, required: bool) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return an output whose `a` and `b`, two resources, hold one object, and that object.

    The object is `{"$ref": "#/$defs/U"}`, each resource's `U` an integer and the root holding
    none: the whole schema reads it under each resource's base, and compiled apart it reads
    from the root's, since one object held under two bases has no one base of its own, and is
    refused. No JSON text holds one object twice; a caller building the listing in Python can.
    """
    shared: dict[str, Any] = {"$ref": "#/$defs/U"}
    resources = []
    for name in ("one", "two"):
        resource: dict[str, Any] = {
            "$id": f"https://example.com/{name}",
            "$defs": {"U": {"type": "integer"}},
        }
        if shape == "record":
            resource |= {"type": "object", "properties": {"k": shared}}
            resource |= {"required": ["k"]} if required else {}
        else:
            resource |= {"type": "array", "items": shared}
        resources.append(resource)
    output = {
        "$id": "https://example.com/root",
        "type": "object",
        "properties": {"a": resources[0], "b": resources[1]},
        "required": ["a"],
    }
    return output, shared


def test_a_result_field_the_companion_refuses_apart_is_no_slot() -> None:
    # The field `k` is one object held under two resources' bases: the whole schema reads it,
    # compiled apart it is refused, and the walk lists no slot for it.
    output, _ = _held_twice("record", required=True)
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output})
    assert [slot.path for slot in get.results] == [(), ("a",)]
    assert get.result().values.is_valid({"a": {"k": 1}})
    assert not get.result().values.is_valid({"a": {"k": "x"}})


def test_a_field_the_companion_refuses_apart_takes_any_value_read_under_a_key_test() -> None:
    output, _ = _held_twice("record", required=False)
    source = 'r = get()\nif "k" in r.a:\n    u = use(k=r.a.k)\n    return r\nreturn r'
    verdict, found = _bound(output, source)["r.a.k <= use.k"]
    assert verdict != "proven"
    assert all(isinstance(value, int) for value in found)


def test_items_the_companion_refuses_apart_are_asked_of_the_array() -> None:
    # The array's items are one object held under two bases, refused apart: the walk's reading
    # is dropped, and the array is asked, whose items are integers, none a string.
    output, _ = _held_twice("array", required=False)
    links = _bound(output, "r = get()\nfor k in r.a:\n    u = use(k=k)\nreturn r")
    verdict, found = links["k <= use.k"]
    assert verdict == "refuted"
    assert all(isinstance(value, int) for value in found)


def test_the_members_of_a_field_the_companion_refuses_apart_are_none() -> None:
    # No JSON listing holds one object twice, so the call names the guard directly.
    output, _ = _held_twice("record", required=False)
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output})
    assert contracts_module._members_of(get.result("a"), "k") == ()


def test_a_chain_of_references_meeting_one_twice_reads_each_once_and_names_no_field() -> None:
    # `read_contract` compiles first, and the companion refuses a reference that reaches itself at
    # one instance, so no listing reaches the walk with one: the call hands it one, and it ends.
    cycle = {"$defs": {"a": {"$ref": "#/$defs/b"}, "b": {"$ref": "#/$defs/a"}}, "$ref": "#/$defs/a"}
    nodes = contracts_module._objects(Compiler(cycle), cycle)
    assert nodes == [cycle, cycle["$defs"]["a"], cycle["$defs"]["b"]]
    assert contracts_module._fields(nodes) == ({}, frozenset())


def test_the_slot_below_one_the_companion_refuses_takes_any_value_and_is_present() -> None:
    # A field or an element the companion refuses compiled apart is read so: the step below its
    # holder, any value, present, under the holder's tool, root and format reading.
    root = {"type": "object", "properties": {"a": {"type": "object"}}}
    origin = Slot(
        "get", ("a",), {"type": "object"}, anything, required=False, root=root, asserted=True
    )
    below = contracts_module.unread_below(origin, "k")
    assert (below.tool, below.path, below.schema) == ("get", ("a", "k"), True)
    assert below.values is anything
    assert below.required is True
    assert below.root is root
    assert below.asserted is True


def test_an_element_items_alone_does_not_bound_takes_any_value_and_is_refuted() -> None:
    # `items` names strings and `prefixItems` an integer first: valgebra does not prove every
    # element a string, so the walk's reading of `items` is dropped and the element is asked
    # of the array, whose first element is an integer.
    output = {
        "type": "object",
        "properties": {
            "a": {
                "type": "array",
                "prefixItems": [{"type": "integer"}],
                "items": {"type": "string"},
            }
        },
        "required": ["a"],
    }
    links = _bound(output, "r = get()\nfor k in r.a:\n    u = use(k=k)\nreturn r")
    verdict, found = links["k <= use.k"]
    assert verdict == "refuted"
    assert found == (0,)


EMAIL = {"type": "string", "format": "email"}


@pytest.mark.parametrize("asserted", [False, True], ids=["annotated", "asserted"])
def test_a_task_reads_every_set_it_holds_with_formats_asserted_or_not(*, asserted: bool) -> None:
    # Each input, each goal and each stop is read alike: an address format asserted refuses
    # "nobody" everywhere, and read as an annotation admits it everywhere.
    task = read_task(
        "t",
        {"e": EMAIL},
        EMAIL,
        stops={"e": EMAIL},
        fallbacks=[{"type": "string", "format": "email", "minLength": 1}],
        assert_format=asserted,
    )
    keyed = read_task(
        "t",
        {"type": "object", "properties": {"e": EMAIL}, "required": ["e"]},
        EMAIL,
        assert_format=asserted,
    )
    sets = [
        task.held["e"][0].values,
        keyed.held["e"][0].values,
        task.goal,
        *(values for values, _ in task.preferred),
        *(values for _, values in task.stops),
    ]
    assert [values.is_valid("nobody") for values in sets] == [not asserted] * len(sets)
    assert task.asserted is asserted
    assert keyed.asserted is asserted
    assert read_task("t", {"e": EMAIL}, EMAIL).held["e"][0].values.is_valid("nobody")


def test_a_task_s_input_object_is_read_whole_with_its_formats_asserted() -> None:
    # A format valgebra-jsonschema does not assert, on a property no input requires, is
    # refused where formats are asserted: the object is compiled whole first.
    inputs = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": {"type": "string", "format": "made-up"}},
        "required": ["a"],
    }
    assert set(read_task("t", inputs, {}).held) == {"a"}
    with pytest.raises(Unsupported, match="'made-up'"):
        read_task("t", inputs, {}, assert_format=True)


def test_a_task_s_input_object_with_no_properties_holds_no_input() -> None:
    task = read_task("t", {"type": "object"}, {})
    assert task.held == {}
    assert task.optional == frozenset()


def test_a_task_s_inputs_are_slots_of_the_input_they_name() -> None:
    task = read_task("t", {"type": "object", "properties": {"e": EMAIL}, "required": ["e"]}, {})
    assert [(slot.tool, slot.path) for slot in task.held["e"]] == [("e", ())]


def test_a_task_with_one_goal_prefers_none() -> None:
    assert read_task("t", {}, EMAIL).preferred == ()
    assert len(read_task("t", {}, EMAIL, fallbacks=[{}]).preferred) == 2


@pytest.mark.parametrize(
    ("given", "refused", "said"),
    [
        (
            {"constants": [("notify", "email", 1)]},
            TypeError,
            "task 't': 'constants' maps each tool to its arguments, not list",
        ),
        (
            {"constants": {"notify.email": "a@b.c"}},
            TypeError,
            (
                "task 't': 'constants' maps the tool 'notify.email' to its arguments in an object "
                "of values"
            ),
        ),
        (
            {"constants": {"notify": {1: "a@b.c"}}},
            TypeError,
            "task 't': 'constants' maps the tool 'notify' to its arguments in an object of values",
        ),
        (
            {"fresh": ["notify.email"]},
            TypeError,
            "task 't': 'fresh' maps each tool to its arguments, not list",
        ),
        (
            {"fresh": {"notify": "email"}},
            TypeError,
            "task 't': 'fresh' maps the tool 'notify' to its arguments in a list",
        ),
        (
            {"constants": {"notify": {"email": "a@b.c"}}, "fresh": {"notify": ["email"]}},
            ValueError,
            (
                "task 't': notify.email is fixed to a constant and read fresh, and a constant is "
                "read at no time"
            ),
        ),
    ],
    ids=["constants-list", "constants-dotted", "constants-key", "fresh-list", "fresh-text", "both"],
)
def test_a_task_s_place_of_another_shape_or_read_two_ways_is_refused(
    given: dict[str, Any], refused: type[Exception], said: str
) -> None:
    with pytest.raises(refused, match=r"^task 't'") as raised:
        read_task("t", {}, {}, **given)
    assert str(raised.value) == said


#: A tool taking and answering an address, its title only in its annotations.
MAILER = {
    "name": "mail",
    "annotations": {"title": "Mail a note"},
    "inputSchema": {"type": "object", "properties": {"to": EMAIL}, "required": ["to"]},
    "outputSchema": {"type": "object", "properties": {"to": EMAIL}, "required": ["to"]},
}


@pytest.mark.parametrize("asserted", [False, True], ids=["annotated", "asserted"])
def test_a_contract_reads_its_arguments_and_its_closed_result_with_formats_asserted_or_not(
    *, asserted: bool
) -> None:
    contract = read_contract(MAILER, assert_format=asserted, closed_results=True)
    assert contract.asserted is asserted
    assert [slot.asserted for slot in contract.arguments] == [asserted]
    assert contract.returns is not None
    assert contract.returns.is_valid({"to": "nobody"}) is not asserted
    assert not contract.returns.is_valid({"to": "a@b.example", "note": "x"})
    shut = closed(MAILER["outputSchema"])
    assert (contract.results[0].schema, contract.results[0].root) == (shut, shut)


def test_a_contract_s_title_is_its_own_else_its_annotations() -> None:
    assert read_contract(MAILER).title == "Mail a note"
    assert read_contract(MAILER | {"title": "Send mail"}).title == "Send mail"


MAILERS = {
    contract.name: contract for contract in map(read_contract, [MAILER, MAILER | {"name": "check"}])
}
#: After a note is mailed, a check on its address shows the address it went to.
CHECKED = {
    "after": "mail",
    "read": "check",
    "with": {"to": "to"},
    "shows": {"properties": {"to": EMAIL}},
}


@pytest.mark.parametrize("asserted", [False, True], ids=["annotated", "asserted"])
def test_a_postcondition_reads_its_sets_with_formats_asserted_or_not(*, asserted: bool) -> None:
    spec = CHECKED | {"when": {"properties": {"to": EMAIL}}}
    post = read_postcondition(spec, MAILERS, assert_format=asserted)
    assert post.asserted is asserted
    assert post.shows.is_valid({"to": "nobody"}) is not asserted
    assert post.when.is_valid({"to": "nobody"}) is not asserted
    unasked = read_postcondition(spec, MAILERS)
    assert unasked.asserted is False
    assert unasked.shows.is_valid({"to": "nobody"})


def test_a_postcondition_on_every_call_that_acted_holds_whatever_it_returned() -> None:
    post = read_postcondition(CHECKED | {"when": "acted"}, MAILERS)
    assert post.acted
    assert post.when.is_valid({"anything": [1]})


@pytest.mark.parametrize(
    ("spec", "said"),
    [
        (CHECKED | {"also": 1}, "postcondition of 'mail' on 'check': 'also' is no key it reads"),
        (
            CHECKED | {"after": "send"},
            "postcondition of 'send' on 'check': 'send' is no tool listed",
        ),
        (CHECKED | {"read": "look"}, "postcondition of 'mail' on 'look': 'look' is no tool listed"),
        (
            CHECKED | {"with": {"cc": "to"}},
            "postcondition of 'mail' on 'check': 'cc' is no argument of check",
        ),
        (
            CHECKED | {"with": {"to": "cc"}},
            "postcondition of 'mail' on 'check': 'cc' is no argument of mail",
        ),
    ],
    ids=["a-key", "after", "read", "an-argument-read", "an-argument-made"],
)
def test_a_postcondition_naming_what_the_listing_lacks_is_refused_naming_itself(
    spec: dict[str, Any], said: str
) -> None:
    with pytest.raises(ValueError, match=r"^postcondition of ") as refused:
        read_postcondition(spec, MAILERS)
    assert str(refused.value).startswith(said)


def test_a_task_names_a_place_by_its_tool_and_its_argument_apart() -> None:
    # MCP allows a dot in a tool's name and in an argument's: the argument `c` of `a.b` and the
    # argument `b.c` of `a` are two places, and no text is split to read either.
    task = read_task(
        "t",
        {},
        {},
        constants={"a.b": {"c": 1}, "a": {"b.c": 2}},
        fresh={"a.b": ["d"], "a": ["b.d"]},
    )
    assert task.constants == (("a.b", "c", 1), ("a", "b.c", 2))
    assert task.fresh == (("a.b", "d"), ("a", "b.d"))
    with pytest.raises(ValueError, match="read fresh") as refused:
        read_task("t", {}, {}, constants={"a.b": {"c": 1}}, fresh={"a.b": ["c"]})
    assert str(refused.value).startswith("task 't': a_b.c is fixed to a constant")
    for fresh in ({"a": ["b.c"]}, {"a.b": ["d"]}):
        assert read_task("t", {}, {}, constants={"a.b": {"c": 1}}, fresh=fresh).constants


def test_a_key_no_reader_reads_is_refused_naming_each_and_every_key_read() -> None:
    with pytest.raises(ValueError, match="is no key it reads") as refused:
        keys_read({"a": 1, "b": 2, "k": 3}, frozenset({"k", "m"}), "rule r")
    assert str(refused.value) == "rule r: 'a', 'b' is no key it reads; it reads k, m"


def test_a_task_fixing_or_reading_fresh_what_the_tools_lack_is_refused_by_name() -> None:
    contracts = {"mail": read_contract(MAILER)}
    two = read_task("t", {}, {}, constants={"a": {"x": 1}, "b": {"y": 2}})
    with pytest.raises(ValueError, match="not listed") as refused:
        fixes(two, contracts)
    assert str(refused.value) == "task 't' fixes an argument of a tool not listed: a, b"
    fresh = read_task("t", {}, {}, fresh={"send": ["to"]})
    with pytest.raises(ValueError, match="fresh") as refused:
        fixes(fresh, contracts)
    assert str(refused.value) == "task 't' reads send.to fresh, which is no argument of a tool"


def test_a_task_s_constants_are_held_to_each_tool_given_past_one_left_out() -> None:
    contracts = {"mail": read_contract(MAILER)}
    task = read_task("t", {}, {}, constants={"send": {"to": 1}, "mail": {"to": 2}})
    with pytest.raises(ValueError, match="outside its set") as refused:
        unclashed(task, contracts)
    assert str(refused.value) == "task 't' fixes mail.to to a value outside its set"
    # A tool given as no contract holds no argument to fix.
    with pytest.raises(ValueError, match="no argument") as refused:
        unclashed(read_task("t", {}, {}, constants={"mail": {"to": 2}}), {"mail": object()})
    assert str(refused.value) == "task 't' fixes mail.to, which is no argument of a tool"
    clashing = read_task("t", {"mail": {}, "send": {}}, {})
    with pytest.raises(ValueError, match="as a tool") as refused:
        unclashed(clashing, {"mail": object(), "send": object()})
    assert str(refused.value) == "task 't' names an input as a tool: mail, send"


def test_a_contract_names_an_argument_or_a_result_it_lacks_as_its_key() -> None:
    contract = read_contract(MAILER)
    with pytest.raises(KeyError) as missing:
        contract.argument("cc")
    assert missing.value.args == ("cc",)
    with pytest.raises(KeyError) as missing:
        contract.result("to", "domain")
    assert missing.value.args == ("to.domain",)
    assert contract.description == ""


def test_a_schema_declares_the_names_its_properties_and_its_required_list_name() -> None:
    assert declared(
        {"properties": {"a": {}}, "required": ["b"], "dependentRequired": {"c": []}}
    ) == {
        "a",
        "b",
        "c",
    }
    assert declared({"items": {"type": "string"}, "enum": ["x"], "properties": ["y"]}) == set()
    assert declared({"allOf": [True, {"anyOf": [{"properties": {"z": {}}}]}]}) == {"z"}


#: Every keyword a plain input schema may hold, its annotations among them.
EVERY_PLAIN = {
    "type": "object",
    "properties": {"a": {"type": "string"}},
    "required": ["a"],
    "additionalProperties": False,
    "$comment": "c",
    "$defs": {},
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$vocabulary": {},
    "contentEncoding": "base64",
    "contentMediaType": "text/plain",
    "contentSchema": {},
    "default": {},
    "definitions": {},
    "deprecated": False,
    "description": "d",
    "examples": [],
    "format": "email",
    "readOnly": False,
    "title": "t",
    "writeOnly": False,
}


def test_an_input_schema_holding_every_plain_keyword_is_plain() -> None:
    assert read_contract({"name": "t", "inputSchema": EVERY_PLAIN}).plain
    assert not read_contract({"name": "t", "inputSchema": EVERY_PLAIN | {"minProperties": 1}}).plain


def test_a_schema_inside_a_tool_s_is_read_in_the_draft_it_declares() -> None:
    """Each embedded resource may declare its dialect (JSON Schema 2020-12 Core, §9.3.2): a pose
    of draft 7 lists its items under `items`, in a tool's schemas, a task's and a named set."""
    pair = {"type": "array", "items": [{"type": "number"}] * 2, "additionalItems": False}
    pose = {"$id": "https://example.com/pose", "minItems": 2} | pair
    pose["$schema"] = "http://json-schema.org/draft-07/schema#"
    held = {"$ref": "https://example.com/pose", "$defs": {"pose": pose}}
    record = {"type": "object", "properties": {"at": {"$ref": pose["$id"]}}, "required": ["at"]}
    record["$defs"] = held["$defs"]
    look: dict[str, Any] = {"name": "look", "inputSchema": {"type": "object"}}
    look["outputSchema"] = record
    done = {"type": "object", "properties": {"ok": {"const": True}}, "required": ["ok"]}
    walk = {"name": "walk", "inputSchema": record, "outputSchema": done}
    tools = {"look": read_contract(look), "walk": read_contract(walk)}
    [at] = tools["walk"].arguments
    task = read_task("t", {"from_": held}, held)
    sets = [at.values, tools["look"].result("at").values, task.goal, task.held["from_"][0].values]
    sets.append(read_sets({"pose": held})["pose"].values)
    for values in sets:
        assert [values.is_valid(one) for one in ([1, 2], [1], [1, 2, 3])] == [True, False, False]
    program = plan(tools, read_task("t", {}, {"const": True})).program
    assert program is not None
    assert render(program) == "c1 = look()\nc2 = walk(at=c1.at)\nreturn c2.ok"


def test_a_schema_naming_no_older_draft_is_kept_as_it_is_given() -> None:
    """The parts of a document are known by their objects, so one read as it stands is no copy."""
    schema = {"type": "object", "properties": {"at": {"type": "string"}}}
    contract = read_contract({"name": "t", "inputSchema": schema})
    assert contract.arguments[0].root is schema
    assert contract.arguments[0].schema is schema["properties"]["at"]


def test_a_document_is_walked_once_for_a_draft_named_inside_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`upgrade` walks a document for each schema inside it that names an older draft, so what
    compiles the document it returns is told the walk is made, a goal's and a named set's too."""
    told: list[object] = []
    real = contracts_module.compile_with_fallbacks

    def heard(*documents: object, **asked: Any) -> Any:
        told.append(asked.get("nesting_read"))
        return real(*documents, **asked)

    monkeypatch.setattr(contracts_module, "compile_with_fallbacks", heard)
    text = {"type": "string"}
    assert contracts_module._reader(text, asserted=False).nesting_read is True
    read_task("t", {}, text)
    read_sets({"text": text})
    assert told == [True, True]


@pytest.mark.parametrize(
    "read",
    [
        lambda schema: read_task("t", {"a": schema}, True),
        lambda schema: read_task("t", {}, schema),
        lambda schema: read_sets({"a": schema}),
        lambda schema: read_contract(
            {"name": "t", "inputSchema": {"type": "object", "properties": {"a": schema}}}
        ),
    ],
    ids=["input", "goal", "set", "argument"],
)
def test_a_document_nested_past_the_companion_s_limit_is_refused_wherever_it_stands(
    read: Callable[[object], object],
) -> None:
    deep: object = "x"
    for _ in range(2000):
        deep = [deep]
    with pytest.raises(Unsupported, match="nests past"):
        read({"const": deep})


def test_an_input_schema_of_an_older_draft_is_read_as_that_draft() -> None:
    older = {
        "$schema": "http://json-schema.org/draft-04/schema#",
        "type": "object",
        "properties": {"n": {"type": "number", "maximum": 5, "exclusiveMaximum": True}},
        "required": ["n"],
    }
    [n] = read_contract({"name": "t", "inputSchema": older}).arguments
    assert (n.values.is_valid(5), n.values.is_valid(4.5)) == (False, True)


def test_a_failure_below_an_item_is_written_from_the_item_s_index() -> None:
    schema = {"type": "array", "items": {"type": "object", "properties": {"a": {"type": "string"}}}}
    values = compile_schema(schema)
    assert failures(values, [{"a": 1}], frozenset({"a"}), schema) == "[0].a: type string"


#: An address record whose field is defined once and referred to.
REFERRED = {
    "type": "object",
    "properties": {"to": {"$ref": "#/$defs/address"}},
    "$defs": {"address": EMAIL},
}


def _slot(*, asserted: bool) -> Slot:
    """Return an optional slot holding an address record, read with ``asserted``."""
    return Slot(
        "mail",
        ("note",),
        REFERRED,
        compile_schema(REFERRED, assert_format=asserted),
        required=False,
        root=REFERRED,
        asserted=asserted,
    )


def test_a_slot_left_unread_takes_any_value_where_it_stood() -> None:
    slot = _slot(asserted=True)
    left = unread(slot)
    assert (left.tool, left.path, left.schema, left.root) == ("mail", ("note",), True, REFERRED)
    assert (left.required, left.asserted) == (False, True)
    assert left.required is False
    assert left.asserted is True
    assert left.values.is_valid([1, {"any": None}])


@pytest.mark.parametrize("asserted", [False, True], ids=["annotated", "asserted"])
def test_a_field_below_a_slot_is_read_against_its_root_as_the_slot_reads(*, asserted: bool) -> None:
    slot = _slot(asserted=asserted)
    to = slot.below("to")
    assert (to.tool, to.path, to.root) == ("mail", ("note", "to"), REFERRED)
    assert to.required is True
    assert to.asserted is asserted
    assert to.values.is_valid("nobody") is not asserted
    undeclared = slot.below("cc")
    assert undeclared.schema is True
    assert undeclared.values.is_valid({"any": 1})


@pytest.mark.parametrize("asserted", [False, True], ids=["annotated", "asserted"])
def test_a_postcondition_s_field_is_read_against_what_it_shows(*, asserted: bool) -> None:
    spec = CHECKED | {"shows": REFERRED}
    post = read_postcondition(spec, MAILERS, assert_format=asserted)
    assert post.field(()) is post.shows
    assert post.field(("to",)).is_valid("nobody") is not asserted
    assert post.field(("to", "[]", "x")).is_valid([1])


def _argument(schema: dict[str, Any]) -> Slot:
    """Return the slot of a tool's one required argument ``v``, of ``schema``."""
    spec = {"type": "object", "properties": {"v": schema}, "required": ["v"]}
    return read_contract({"name": "t", "inputSchema": spec}).arguments[0]


@pytest.mark.parametrize(
    ("schema", "members"),
    [
        ({"type": "integer", "minimum": 2, "maximum": 8}, [(2, int), (8, int), (5, int), (2, int)]),
        (
            {"type": "number", "minimum": 0.5, "maximum": 2.5},
            [(0.5, float), (2.5, float), (1, int), (1, int), (2, int), (0.5, float), (1.5, float)],
        ),
    ],
    ids=["integer-ends", "fractional-ends"],
)
def test_a_range_s_members_are_its_ends_as_written_and_its_middle(
    schema: dict[str, Any], members: list[tuple[Any, type]]
) -> None:
    """A bound written whole is an integer and one with a fraction a float, before the middle
    and the edges the range holds."""
    found = _argument(schema).members()
    assert [(value, type(value)) for value in found] == members


def test_a_slot_holding_no_record_declares_no_key() -> None:
    assert _argument({"type": "string"}).declared() == ()


def test_a_slot_whose_schema_names_no_member_holds_the_first_value_seed_zero_draws() -> None:
    """A pattern names no value of its own: the slot's one member is the first draw of the
    stream seed zero starts, the same on every run."""
    assert _argument({"type": "string", "pattern": "^q[a-z]{5}$"}).members() == ("qsgqej",)


def test_a_slot_whose_schema_is_a_reference_draws_its_member_from_the_document() -> None:
    """A `$ref` names a definition of the slot's root, so its member is the one the definition
    draws, and the reference read with no document names nothing."""
    pattern = {"type": "string", "pattern": "^q[a-z]{5}$"}
    named, root = {"$ref": "#/$defs/id"}, {"$defs": {"id": pattern}}
    slot = Slot("look", ("id",), named, compile_schema(pattern), required=True, root=root)
    assert slot.members() == _argument(pattern).members() == ("qsgqej",)


def test_a_slot_read_with_formats_asserted_holds_them_in_its_members_and_items() -> None:
    """No value the slot's schema names is an email, and the one drawn from it, read with
    formats as annotations, is none either: the slot shows no member. An item of an array of
    emails is held to the format as the array is."""
    email = {"type": "string", "format": "email", "minLength": 5}
    output = {
        "type": "object",
        "properties": {"to": email, "xs": {"type": "array", "items": email}},
        "required": ["to", "xs"],
    }
    spec = {"name": "t", "inputSchema": {"type": "object"}, "outputSchema": output}
    contract = read_contract(spec, assert_format=True)
    assert contract.result("to").members() == ()
    (item,) = item_slots(contract.result("xs"))
    assert (item.values.is_valid("plain"), item.values.is_valid("a@b.it")) == (False, True)


def test_a_slot_lists_what_its_root_s_definitions_leave_and_a_true_one_declares_none() -> None:
    """`k` lists `a` and `b`, and a definition its root holds takes `b` out; `x` is the schema
    `true`, which declares no key."""
    output = {
        "type": "object",
        "$defs": {"notb": {"not": {"const": "b"}}},
        "properties": {"k": {"enum": ["a", "b"], "$ref": "#/$defs/notb"}, "x": True},
        "required": ["k", "x"],
    }
    contract = read_contract(
        {"name": "t", "inputSchema": {"type": "object"}, "outputSchema": output}
    )
    assert (contract.result("k").listed(), contract.result("x").declared()) == (("a",), ())


def test_a_failure_is_named_by_the_keyword_as_its_set_reads_formats_and_by_code_alone() -> None:
    """A set reading formats as annotations is refused by the `not` alone, and its failure is
    named so where no format flag is given; with no schema, only valgebra's code names it. That
    code alone names a value a `format` refuses, unless the flag says the set asserts formats."""
    schema = {
        "type": "object",
        "properties": {"to": {"type": "string", "format": "email", "not": {"const": "plain"}}},
        "required": ["to"],
    }
    values, plain, names = compile_schema(schema), {"to": "plain"}, frozenset({"to"})
    assert list(failed(values, plain, names, schema)) == [
        Failure(("to",), "not", "/properties/to/not", "unexpected_match")
    ]
    assert failures(values, plain, names, schema) == "to: not"
    assert list(failed(values, plain, names)) == [Failure(("to",), None, None, "unexpected_match")]
    keyed = {"type": "object", "properties": {"to": _UUID}}
    addressed = compile_schema(keyed, assert_format=True)
    code = "string_pattern_mismatch"
    assert list(failed(addressed, plain, names, keyed)) == [Failure(("to",), None, None, code)]
    assert list(failed(addressed, plain, names, keyed, asserted=True)) == [
        Failure(("to",), "format", "/properties/to/format", code, "uuid")
    ]
    assert failures(addressed, plain, names, keyed) == f"to: {code}"
    assert failures(addressed, plain, names, keyed, asserted=True) == "to: format uuid"


def test_a_tool_listing_no_output_schema_shows_no_value_it_may_return() -> None:
    """No result is read where no output schema is listed, so no value is shown for one."""
    contract = read_contract({"name": "n", "inputSchema": {"type": "object"}})
    assert (contract.results, list(contract.shown())) == ((), [])


def test_a_guaranteed_field_after_one_refused_apart_is_still_a_slot() -> None:
    # `a` guarantees `k`, one object held under two resources' bases, which compiled apart is
    # refused, and `m` after it, which is read all the same.
    output, _ = _held_twice("record", required=True)
    resource = output["properties"]["a"]
    output["properties"]["a"] = {
        **resource,
        "properties": {**resource["properties"], "m": {"type": "string"}},
        "required": ["k", "m"],
    }
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output})
    assert [slot.path for slot in get.results] == [(), ("a",), ("a", "m")]


def test_a_refusal_writes_each_path_apart_and_a_withheld_key_apart_from_all() -> None:
    # Each step is written as a program reads it, quoted where it is no identifier, so a dotted
    # name, two names, the empty name, a name spelled as a subscript and a name `*` are five
    # places; a key the contract withholds is a bare `*`, which no declared key is written as.
    schema = {
        "type": "object",
        "properties": {
            "": {"type": "integer"},
            '[""]': {"type": "integer"},
            "a.b": {"type": "integer"},
            "a": {"type": "object", "properties": {"b": {"type": "integer"}}},
            "*": {"type": "integer"},
        },
        "additionalProperties": False,
    }
    values = compile_schema(schema)
    names = frozenset({"", '[""]', "a.b", "a", "b", "*"})
    given = [{"": "x"}, {'[""]': "x"}, {"a.b": "x"}, {"a": {"b": "x"}}, {"*": "x"}, {"k": 1}]
    written = [failures(values, value, names, schema) for value in given]
    assert written == [
        '[""]: type integer',
        '["[\\"\\"]"]: type integer',
        '["a.b"]: type integer',
        "a.b: type integer",
        '["*"]: type integer',
        "*: additionalProperties",
    ]


#: JSON values built of the scalars Python's equality and JSON's part on, and of others.
_EQUALITIES = st.recursive(
    st.sampled_from([True, False, 0, 1, 2, 0.0, 1.0, 0.5, "a", None]),
    lambda inner: (
        st.lists(inner, max_size=3)
        | st.dictionaries(st.sampled_from(["a", "b"]), inner, max_size=2)
    ),
    max_leaves=6,
)


@settings(max_examples=600, deadline=None)
@given(st.lists(_EQUALITIES, min_size=1, max_size=3), _EQUALITIES)
def test_the_parting_set_holds_every_value_python_s_in_and_json_s_answer_apart(
    values: list[Any], value: Any
) -> None:
    """Every value on which Python's ``in`` and JSON's equality answer apart lies in the set.

    JSON's equality is the `enum` of the listed values (JSON Schema 2020-12 Core, §4.2.2);
    Python's is ``in`` a tuple of them (The Python Language Reference, 3.15, §6.10.2). The set
    is None only where the two agree on every value.
    """
    python = value in tuple(values)
    json_ = compile_schema({"enum": values}).is_valid(value)
    parted = parting(values)
    if python != json_:
        assert parted is not None
        assert parted.is_valid(value)
    if parted is not None and parted.is_valid(value):
        # The set holds no value JSON's equality holds equal to a listed one.
        assert not json_


@pytest.mark.parametrize(
    ("values", "held", "apart"),
    [
        ((True,), [1, 1.0], [True, 0, 2, "a"]),
        ((0,), [False], [0, 0.0, True, None]),
        # A place is read alone, so the set holds `[False, "b"]` too, which no listed value
        # equals: it may hold more than the values the two part on.
        (([0, "a"],), [[False, "a"], [False, "b"]], [[0, "a"], [True, "a"], [0], []]),
        # A place past the first holds what lies before it at any value, and no shorter array.
        ((["a", 1],), [["a", True], ["b", True, None]], [["a", 1], ["a"], [True, "a"], "a"]),
        (({"a": 1.0},), [{"a": True}, {"a": True, "b": 2}], [{"a": 1}, {"a": False}, {}, "a"]),
        ((True, 1), [], [True, 1, 0, False]),
    ],
)
def test_the_parting_set_holds_the_other_kind_at_each_place(
    values: tuple[Any, ...], held: list[Any], apart: list[Any]
) -> None:
    parted = parting(values)
    assert parted is not None
    assert [value for value in held if not parted.is_valid(value)] == []
    assert [value for value in apart if parted.is_valid(value)] == []


@pytest.mark.parametrize("values", [("a", 2, None), ([2, "b"],), ({"a": 0.5},), ()])
def test_no_parting_set_is_built_where_no_listed_value_holds_a_boolean_0_or_1(
    values: tuple[Any, ...],
) -> None:
    assert parting(values) is None


def test_a_listing_of_texts_and_nulls_is_answered_before_the_kept_sets_are_read() -> None:
    # A text or null holds no boolean and no number, so no set is built: the listing takes
    # none of the places the sets of the listings holding one are kept in.
    contracts_module._parted.cache_clear()
    assert parting(("a", None)) is None
    assert contracts_module._parted.cache_info().currsize == 0
    assert parting((True,)) is not None
    assert contracts_module._parted.cache_info().currsize == 1


def test_a_value_no_json_holds_is_refused_by_parting() -> None:
    with pytest.raises(TypeError):
        parting((Decimal(1),))


PACED = {
    "properties": {"mode": {"enum": ["fast", "slow"]}, "speed": {"type": "number"}},
    "if": {"properties": {"mode": {"const": "fast"}}},
    "then": {"properties": {"speed": {"minimum": 5}}},
    "else": {"properties": {"speed": {"maximum": 0.5}}},
}


@pytest.mark.parametrize(
    ("given", "said"),
    [
        ({"mode": "slow", "speed": 0.8}, "speed: maximum 0.5"),
        ({"mode": "fast", "speed": 0.8}, "speed: minimum 5"),
        ({"mode": "slow", "speed": "x"}, "speed: type number"),
    ],
)
def test_a_refusal_under_a_condition_names_the_side_the_value_picks(
    given: dict[str, Any], said: str
) -> None:
    """valgebra reads the sides as a union and may report the nearer one's failure, that the mode is
    not the other: the value picks a side, and breaks the bound there."""
    contract = read_contract({"name": "move", "inputSchema": {"type": "object", **PACED}})
    assert contract.refused(given) == said


A_PARCEL = {"properties": {"kg": {"minimum": 3}, "id": {"const": 1}}, "required": ["id"]}
A_WEIGHT = {"properties": {"kg": {"minimum": 3}}}
#: Two records a value holding `d` alone fails, one by three failures and one by four.
SHORT_FORM = {
    "type": "object",
    "properties": {"a": {"type": "string"}, "d": {"maximum": 1}, "b": {"maximum": 1}},
    "required": ["a", "d", "b"],
}
LONG_FORM = {
    "type": "object",
    "properties": {
        "e": {"minimum": 3},
        "a": {"type": "integer"},
        "b": {"maximum": 1},
        "d": {"maximum": 1},
        "c": {"type": "string"},
    },
    "required": ["e", "a", "b", "d"],
}


@pytest.mark.parametrize(
    ("schema", "given", "at"),
    [
        ({"anyOf": [A_PARCEL, A_WEIGHT]}, {"kg": 1}, "/anyOf/1/properties/kg/minimum"),
        ({"oneOf": [A_WEIGHT, A_PARCEL]}, {"kg": 1, "id": 2}, "/oneOf/1/properties/kg/minimum"),
        # valgebra reports the four failures of the second, which three of them do not tell.
        ({"anyOf": [SHORT_FORM, LONG_FORM]}, {"d": 2}, "/anyOf/1/properties/d/maximum"),
    ],
    ids=["anyOf", "oneOf", "four failures"],
)
def test_a_refusal_under_a_union_names_the_branch_that_makes_each_failure(
    schema: dict[str, Any], given: dict[str, Any], at: str
) -> None:
    """Both branches bound the field, and the failures beside it are the one branch's alone."""
    whole = {"type": "object", **schema}
    told = [*failed(compile_schema(whole), given, frozenset("abcde") | {"kg", "id"}, whole)]
    assert at in [failure.location for failure in told]
    assert len(told) <= 3


def test_a_contract_s_refusals_keep_the_compiler_that_names_their_keywords(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One is made for the arguments and one for the results, and one more for a refusal beside
    one under way, which holds the kept one: a compiler answers one thread at a time."""
    made: list[object] = []

    class Counted(contracts_module.Compiler):
        def __init__(self, root: object, **options: Any) -> None:
            made.append((root, options))
            super().__init__(root, **options)

    contract = read_contract(
        {
            "name": "move",
            "inputSchema": {"type": "object", "properties": {"speed": {"maximum": 1}}},
            "outputSchema": {"type": "object", "properties": {"at": {"format": "date"}}},
        },
        assert_format=True,
    )
    monkeypatch.setattr(contracts_module, "Compiler", Counted)
    for speed in range(2, 9):
        assert contract.refused({"speed": speed}) == "speed: maximum 1"
        assert contract.refused({"at": f"{speed}"}, result=True) == "at: format date"
    given, returned = ((schema, {"assert_format": True}) for schema in contract.schemas)
    assert made == [given, returned]
    (kept,) = contract._locators[0]
    beside: list[str] = []

    located = Counted.located

    def asked(self: Any, failure: Any, value: Any) -> Any:
        if not beside:
            beside.append("")
            beside[0] = contract.refused({"speed": 9})
        return located(self, failure, value)

    monkeypatch.setattr(contracts_module.Compiler, "located", asked)
    assert contract.refused({"speed": 2}) == "speed: maximum 1"
    assert beside == ["speed: maximum 1"]
    assert made == [given, returned, given]
    assert kept in contract._locators[0]
    assert len(contract._locators[0]) == 2
    assert contract.names() is contract.names()


def test_a_contract_keeps_what_its_keywords_ask_for_and_so_many_of_a_recursive_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A location is as deep as the value refused, where a schema names itself."""
    looked: list[str] = []
    at = contracts_module.Compiler.at

    def counted(self: Any, location: str) -> object:
        looked.append(location)
        return at(self, location)

    monkeypatch.setattr(contracts_module.Compiler, "at", counted)
    below = {"$ref": "#/$defs/node"}
    node = {"type": "object", "properties": {"n": {"maximum": 1}, "at": below}}
    tree = {"type": "object", "properties": {"at": below}, "$defs": {"node": node}}
    contract = read_contract({"name": "put", "inputSchema": tree})

    def deep(steps: int) -> dict[str, Any]:
        value: dict[str, Any] = {"n": 2}
        for _ in range(steps):
            value = {"at": value}
        return value

    for steps in [*range(1, 65), *range(1, 65)]:
        assert contract.refused(deep(steps)) == f"{'.'.join(['at'] * steps)}.n: maximum 1"
    assert len(looked) == len(set(looked)) == 64
    ((_, kept, _),) = contract._locators[0]
    assert len(kept) == 64
    assert contract.refused(deep(65)).endswith(".n: maximum 1")
    assert len(kept) == 1
    assert contract.refused({"at": 1}) == "at: type object"
    assert contract.refused({"at": {"n": 2}, "x": 1}) == "at.n: maximum 1"


def test_a_refusal_of_a_tool_with_no_output_schema_names_what_is_no_json_value() -> None:
    contract = read_contract({"name": "say", "inputSchema": {"type": "object"}})
    for _ in range(2):
        assert contract.refused({1, 2}, result=True) == failures(ANY_JSON, {1, 2}, frozenset())
    assert [len(kept) for kept in contract._locators] == [0, 1]
