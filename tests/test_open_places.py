"""What `check` says of a tool's schemas place by place: the numbers no bound closes, the names a
record requires and none describes, and the text under a key no schema names."""

from __future__ import annotations

import itertools
import json
import random
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from valgebra_jsonschema import ignored_keywords

from valgebra_planning import meaning
from valgebra_planning._valgebra import Sampler, Unsupported, compile_schema
from valgebra_planning.cli import main
from valgebra_planning.contracts import Contract, read_contract
from valgebra_planning.library import Library, Written
from valgebra_planning.meaning import findings

NUMBER: dict[str, Any] = {"type": "number"}
UNIT: dict[str, Any] = {"type": "number", "minimum": 0, "maximum": 1}
TEXT: dict[str, Any] = {"type": "string"}
EMAIL: dict[str, Any] = {"type": "string", "format": "email"}


def _record(**properties: Any) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": sorted(properties)}


def _shut(**properties: Any) -> dict[str, Any]:
    return _record(**properties) | {"additionalProperties": False}


def _noted(*tools: Contract) -> list[str]:
    found = findings(Library({tool.name: tool for tool in tools}, ()))
    assert {one.certainty for one in found} <= {"proven"}
    return [f"{one.where}: {one.finding}" for one in found]


def _move(argument: object, **root: Any) -> Contract:
    listed = _record(x=argument) | root
    returned = _shut(ok={"type": "boolean"})
    return read_contract({"name": "move", "inputSchema": listed, "outputSchema": returned})


def _open(argument: object, **root: Any) -> list[str]:
    """Return each side `check` notes open of a tool's one argument, by its place."""
    noted = [one.removeprefix("tool move: move.x") for one in _noted(_move(argument, **root))]
    return [one.replace(" has no ", " ").removesuffix(" bound") for one in noted if " bound" in one]


POSE = {"$ref": "#/$defs/pose"}
POSES = {"$defs": {"pose": {"type": "object", "properties": {"z": NUMBER, "next": POSE}}}}
POSED = {"type": "object", "properties": {"z": NUMBER, "next": POSE}}
FAR: dict[str, Any] = {"$ref": "#/$defs/far"}
FAR_OWN = {"$id": "https://a.example/own", "$defs": {"far": {"not": {"required": ["far"]}}}}
ON_KIND = {"oneOf": [_record(kind={"const": "at"}, z=NUMBER), _record(kind={"const": "by"})]}


@pytest.mark.parametrize(
    ("argument", "root", "holding", "sides"),
    [
        ({"type": "array", "items": NUMBER}, {}, "[N]", ["[] lower", "[] upper"]),
        ({"type": "array", "prefixItems": [UNIT, NUMBER]}, {}, "[1, N]", ["[] lower", "[] upper"]),
        (_record(speed={**NUMBER, "minimum": 0}), {}, '{"speed": N}', [".speed upper"]),
        (_record(v={"type": "array", "items": _record(z=UNIT)}), {}, "", []),
        (
            {"type": "object", "additionalProperties": {**NUMBER, "maximum": 1}},
            {},
            '{"a": N}',
            [".* lower"],
        ),
        (
            {"type": "object", "patternProperties": {"^a": NUMBER}},
            {},
            '{"a": N}',
            [".* lower", ".* upper"],
        ),
        (POSE, POSES, '{"z": N}', [".z lower", ".z upper"]),
        (
            {"allOf": [_record(z=NUMBER), {"properties": {"z": {"maximum": 5}}}]},
            {},
            '{"z": N}',
            [".z lower"],
        ),
        (
            {"anyOf": [_record(z=UNIT), _record(z=NUMBER), {"type": "null"}]},
            {},
            '{"z": N}',
            [".z lower", ".z upper"],
        ),
        (ON_KIND, {}, '{"kind": "at", "z": N}', [".z lower", ".z upper"]),
        # A value past every bound may lie in two branches, which a `oneOf` refuses.
        ({"oneOf": [_record(z=NUMBER), _record(z={"minimum": 5})]}, {}, "", []),
        # So may what one schema says of every key it does not name, or of each a pattern matches.
        (
            {"allOf": [{"properties": {"z": NUMBER}}, {"additionalProperties": {"maximum": 5}}]},
            {},
            "",
            [],
        ),
        (
            {"allOf": [{"properties": {"z": NUMBER}}, {"unevaluatedProperties": {"maximum": 5}}]},
            {},
            "",
            [],
        ),
        (
            {
                "allOf": [
                    {"properties": {"z": NUMBER}},
                    {"patternProperties": {"^z": {"maximum": 5}}},
                ]
            },
            {},
            "",
            [],
        ),
        ({"properties": {"z": NUMBER}, "patternProperties": {"^z": {"maximum": 5}}}, {}, "", []),
        ({"allOf": [{"prefixItems": [NUMBER]}, {"unevaluatedItems": {"maximum": 5}}]}, {}, "", []),
        # What a record is also held to may close the numbers inside it.
        (_record(z=NUMBER) | {"not": {"properties": {"z": {"minimum": 9}}}}, {}, "", []),
        (_record(z=NUMBER) | {"enum": [{"z": 1}]}, {}, "", []),
        ({"type": "array", "items": NUMBER, "contains": {"maximum": 5}}, {}, "", []),
        # A keyword that bounds no number, a step or another kind's, closes neither side.
        ({**NUMBER, "multipleOf": 0.5}, {}, "N", [" lower", " upper"]),
        ({**NUMBER, "minLength": 1, "minimum": 0}, {}, "N", [" upper"]),
        ({"oneOf": [NUMBER, {"type": "null"}]}, {}, "N", [" lower", " upper"]),
        ({"oneOf": [NUMBER, {"type": "integer"}]}, {}, "", []),
        # Two schemas say of one number, and what one leaves open the other may close.
        (
            {"$ref": "#/$defs/v", "properties": {"z": {"maximum": 5}}},
            {"$defs": {"v": _record(z=NUMBER)}},
            '{"z": N}',
            [".z lower"],
        ),
        (
            _record(z=NUMBER) | {"anyOf": [{"properties": {"z": {"maximum": 5}}}]},
            {},
            '{"z": N}',
            [".z lower"],
        ),
        (POSE, {"$defs": {"pose": {"allOf": [POSED]}}}, '{"z": N}', [".z lower", ".z upper"]),
        (POSE, {"$defs": {"pose": {"anyOf": [POSED]}}}, '{"z": N}', [".z lower", ".z upper"]),
        (_shut(a={"type": ["string", "null"]}, z=UNIT), {}, "", []),
        # A target the record is held to in place refuses some numbers of its own.
        (_record(z=NUMBER) | FAR, {"$defs": {"far": {"not": {"required": ["far"]}}}}, "", []),
        (_record(z=NUMBER) | FAR | FAR_OWN, {}, "", []),
        (_record(z=NUMBER) | {"allOf": [{"not": {"required": ["far"]}}, True]}, {}, "", []),
    ],
    ids=[
        *("items", "a-prefix", "a-field", "a-bounded-field", "any-other-key", "a-pattern"),
        *("a-reference-to-itself", "all-of", "any-of", "branches-apart", "branches-sharing"),
        *("any-other-key-beside", "a-key-not-evaluated", "a-pattern-beside", "a-pattern-too"),
        "an-item-not-evaluated",
        *("a-not", "a-list", "an-item-asked-for", "a-step", "a-string-s-keyword"),
        *("a-number-or-null", "numbers-sharing"),
        *("a-target-and-a-bound", "a-branch-and-a-bound", "all-of-itself", "any-of-itself"),
        *("a-text-or-null", "a-target-s-not", "a-target-s-not-in-its-own-document"),
        "a-not-beside-any-value",
    ],
)
def test_a_number_an_argument_holds_is_noted_on_each_side_no_bound_closes(
    argument: dict[str, Any], root: dict[str, Any], holding: str, sides: list[str]
) -> None:
    """Each side noted takes a number past any the author meant, written at its place."""
    assert _open(argument, **root) == sides
    accepts = _move(argument, **root).accepts
    for side in sides:
        far = "1e300" if side.endswith("upper") else "-1e300"
        assert accepts.is_valid({"x": json.loads(holding.replace("N", far))})


def test_branches_the_companion_compiles_only_in_their_document_are_not_told_apart() -> None:
    """A branch naming an anchor two resources write is refused where it is asked alone."""
    read = meaning._Read({})
    apart = [{"type": "integer"}, {"type": "string"}]
    assert meaning._exclusive(read, apart)
    assert not meaning._exclusive(read, [*apart, {"$ref": "#/nowhere"}])
    assert not meaning._exclusive(read, [*apart, {"type": "number"}])


def _wants(which: str, schema: dict[str, Any]) -> list[str]:
    """Return the names `check` notes required and undescribed, and where."""
    held: dict[str, Any] = {"inputSchema": _shut(), "outputSchema": _shut()}
    noted = _noted(read_contract({"name": "go", **held, which: schema}))
    return [
        one.removeprefix("tool go: its ").split(", which no `properties` beside it describes")[0]
        for one in noted
        if " requires " in one
    ]


SPEED = {"type": "object", "properties": {"speed": UNIT}}
_LINKED = {"type": "object", "properties": {"speed": UNIT, "next": {"$ref": "#/$defs/s"}}}


@pytest.mark.parametrize(
    ("schema", "said"),
    [
        (SPEED | {"required": ["sped"]}, ["sped (speed?) of go"]),
        (SPEED | {"required": ["zz", "speed", "aa"]}, ["aa, zz of go"]),
        (SPEED | {"allOf": [{"required": ["speed"]}]}, []),
        ({"type": "object", "allOf": [SPEED, {"required": ["sped"]}]}, ["sped (speed?) of go"]),
        (
            SPEED | {"anyOf": [{"required": ["sped"]}, {"required": ["speed"]}]},
            ["sped (speed?) of go"],
        ),
        (_record(to=SPEED | {"required": ["sped"]}), ["sped (speed?) of go.to"]),
        (
            _record(to={"type": "array", "items": {"$ref": "#/$defs/s"}})
            | {"$defs": {"s": SPEED | {"required": ["sped"]}}},
            ["sped (speed?) of go.to[]"],
        ),
        (
            _record(
                to={"$id": "https://a.example/own", "$ref": "#/$defs/s"}
                | {"$defs": {"s": SPEED | {"required": ["sped"]}}}
            ),
            ["sped (speed?) of go.to"],
        ),
        # A reference may name a schema under a keyword no draft reads.
        (
            _record(to={"$ref": "#/x-kinds/s"})
            | {"x-kinds": {"s": SPEED | {"required": ["sped"]}}},
            ["sped (speed?) of go.to"],
        ),
        # A record holding one of its own kind is read at the first of them.
        (
            _record(to={"$ref": "#/$defs/s"}) | {"$defs": {"s": _LINKED | {"required": ["sped"]}}},
            ["sped (speed?) of go.to"],
        ),
        # Each is described where a value meets it, by a schema applied beside the one requiring it.
        (
            {"type": "object", "required": ["b"], "if": SPEED, "then": {"properties": {"b": UNIT}}},
            [],
        ),
        (
            SPEED | {"required": ["b"], "dependentSchemas": {"speed": {"properties": {"b": UNIT}}}},
            [],
        ),
        # A pattern describes the key, and so does what every other key is held to.
        (SPEED | {"required": ["a_1"], "patternProperties": {"^a_": UNIT}}, []),
        (SPEED | {"required": ["a_1"], "additionalProperties": UNIT}, []),
        (SPEED | {"required": ["a_1"], "additionalProperties": True}, ["a_1 of go"]),
        (SPEED | {"allOf": [{"required": ["sped"]}, True]}, ["sped (speed?) of go"]),
        # A name asked about is not required: neither is held to the walk.
        (SPEED | {"not": {"required": ["sped"]}}, []),
        (SPEED | {"if": {"required": ["sped"]}, "then": {"maxProperties": 2}}, []),
    ],
    ids=[
        *("misspelled", "two-in-order", "described-beside", "all-of", "any-of", "a-field"),
        *(
            "an-item-by-reference",
            "a-reference-in-its-own-document",
            "a-reference-to-no-keyword-s-schema",
            "a-record-of-its-kind",
            "a-then",
            "a-dependent",
            "a-pattern",
            "every-other-key",
        ),
        *("any-other-key", "beside-true", "a-not", "an-if"),
    ],
)
def test_a_name_required_that_nothing_beside_it_describes_is_noted(
    schema: dict[str, Any], said: list[str]
) -> None:
    for which in ("input", "output"):
        noted = [f"{which} schema requires {one}" for one in said]
        assert _wants(f"{which}Schema", schema) == noted


def test_a_schema_two_references_name_at_one_place_is_read_there_once() -> None:
    """Forty definitions, each naming the next twice, lead to the last by 2**40 ways."""
    last = 40
    twice = {
        f"d{at}": {"allOf": [{"$ref": f"#/$defs/d{at + 1}"} for _ in range(2)]}
        for at in range(last)
    }
    held = twice | {f"d{last}": {"required": ["sped"]}}
    read = meaning._Read(SPEED | {"allOf": [{"$ref": "#/$defs/d0"}], "$defs": held})
    nodes = list(itertools.islice(meaning._nodes(read, read.root), 1000))
    # The root, its `speed`, the reference to the first, and each other beside the two naming it.
    assert len(nodes) == 4 + 3 * last
    assert [path for path, node, _ in nodes if "required" in node] == [()]


def test_the_note_on_a_name_required_says_whether_a_record_may_hold_it() -> None:
    """A schema closing its record to the name it requires admits none, so no call meets it."""
    said = "tool go: its input schema requires sped (speed?) of go, which no `properties` beside it"
    for closing, how in (
        ({}, ": any value there meets it"),
        ({"additionalProperties": False}, ", and is closed to other keys"),
        ({"unevaluatedProperties": False}, ", and is closed to other keys"),
    ):
        schema = SPEED | {"required": ["sped"]} | closing
        contract = read_contract({"name": "go", "inputSchema": schema, "outputSchema": _shut()})
        assert _noted(contract) == [f"{said} describes{how}"]
        assert contract.accepts.is_valid({"sped": "any"}) is (not closing)


def _texts(output: object, **listed: Any) -> list[str]:
    tool = {"name": "scan", "inputSchema": _shut(), "outputSchema": output}
    contract = read_contract(tool, **listed)
    return [one.split(", and an agent")[0] for one in _noted(contract) if "tools.json" in one]


CLEAR = _record(clear={"type": "boolean"})
ROOT = "tools.json: a result of scan may hold any text under a key its output schema does not name"


def _inside(place: str) -> str:
    return f"tools.json: a record at {place} may hold any text under a key its schema does not name"


@pytest.mark.parametrize(
    ("output", "said"),
    [
        (CLEAR, [ROOT]),
        (_shut(clear={"type": "boolean"}), []),
        (CLEAR | {"unevaluatedProperties": False}, []),
        (CLEAR | {"allOf": [{"properties": {"b": UNIT}}], "unevaluatedProperties": False}, []),
        (CLEAR | {"maxProperties": 1}, []),
        (CLEAR | {"maxProperties": 2}, [ROOT]),
        (CLEAR | {"propertyNames": {"maxLength": 9}}, [ROOT]),
        (CLEAR | {"additionalProperties": {"type": "boolean"}}, []),
        (_shut(door=CLEAR), [_inside("scan.door")]),
        (_shut(doors={"type": "array", "items": CLEAR}), [_inside("scan.doors[]")]),
        (_shut(b=CLEAR, a=CLEAR), [_inside("scan.a and scan.b")]),
        (_record(note=UNIT, note_=UNIT) | {"maxProperties": 9}, [ROOT]),
        (
            _shut(
                a={"allOf": [CLEAR, {"additionalProperties": False, "properties": {"clear": {}}}]}
            ),
            [],
        ),
        (_shut(a={"anyOf": [_shut(), CLEAR]}), [_inside("scan.a")]),
        (_shut(a={"type": ["object", "null"], "properties": {}}), [_inside("scan.a")]),
        (_shut(a={"enum": [{"clear": True}]}), []),
    ],
    ids=[
        *("open", "closed", "unevaluated", "closed-past-all-of", "full", "room-for-one"),
        *("short-names", "other-keys-flags", "a-record-inside", "an-item", "two-inside"),
        *("the-key-asked-is-named", "closed-beside", "a-branch", "or-null", "a-list"),
    ],
)
def test_a_record_holding_a_text_under_a_key_no_schema_names_is_noted(
    output: dict[str, Any], said: list[str]
) -> None:
    """Each record noted takes an instruction beside its own keys, and none other does."""
    assert _texts(output) == said


def test_a_record_every_other_key_of_which_holds_a_text_is_noted_as_that_place_alone() -> None:
    noted = _noted(
        read_contract(
            {
                "name": "scan",
                "inputSchema": _shut(),
                "outputSchema": CLEAR | {"additionalProperties": TEXT},
            }
        )
    )
    assert noted == ["tool scan: scan.* may return any string: an agent reads it unbounded"]


def test_a_place_that_takes_any_value_is_noted_for_its_strings_alone() -> None:
    noted = _noted(
        read_contract({"name": "scan", "inputSchema": _shut(), "outputSchema": _shut(a=True)})
    )
    assert noted == ["tool scan: scan.a may return any string: an agent reads it unbounded"]


def test_a_library_closing_its_results_leaves_the_records_inside_them() -> None:
    nested = _record(door=CLEAR)
    assert _texts(nested) == [ROOT, _inside("scan.door")]
    assert _texts(nested, closed_results=True) == [_inside("scan.door")]


def test_the_tools_whose_results_no_schema_bounds_are_named_on_one_line_of_each_kind() -> None:
    tools = [
        read_contract(
            {"name": name, "inputSchema": _shut(), **({"outputSchema": out} if out else {})}
        )
        for name, out in (
            ("d", None),
            ("c", CLEAR),
            ("b", None),
            ("a", CLEAR),
            ("e", None),
            ("f", _shut()),
        )
    ]
    named = [one.split(" ", 1)[1] for one in _noted(*tools)]
    assert named == [meaning._WHOLE.format("a and c"), meaning._BARE.format("b, d and e", "")]
    assert _noted(tools[0]) == [
        "tools.json: d declares no output schema, and an agent reads whatever a call answers"
    ]


def test_check_prints_the_notes_and_its_exit_status_reads_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    joints = {"type": "array", "items": NUMBER}
    move = {"name": "move", "inputSchema": _record(joints=joints), "outputSchema": CLEAR}
    move["inputSchema"]["required"] = ["joint"]
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [move]}), encoding="utf-8")
    assert main(["check", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    for said in (
        "note: tool move: move.joints[] has no upper bound",
        "note: tool move: its input schema requires joint (joints?) of move, which no",
        "note: tools.json: a result of move may hold any text under a key",
    ):
        assert said in out


@pytest.mark.parametrize("which", ["input", "output"])
def test_a_document_requiring_a_name_past_the_places_read_is_named_as_too_wide(which: str) -> None:
    """It holds no number, so only the walk for the names it requires counts its places."""
    defs: dict[str, Any] = {"d20": {"type": "object", "required": ["k"]}}
    for at in range(20):
        defs[f"d{at}"] = _shut(a={"$ref": f"#/$defs/d{at + 1}"}, b={"$ref": f"#/$defs/d{at + 1}"})
    held: dict[str, Any] = {"inputSchema": _shut(), "outputSchema": _shut()}
    schema = _shut(x={"$ref": "#/$defs/d0"}) | {"$defs": defs}
    [noted] = _noted(read_contract({"name": "go", **held, f"{which}Schema": schema}))
    assert noted.startswith(f"tool go: its {which} schema holds values at more than 8,192 places")


@pytest.mark.parametrize("which", ["input", "output"])
@pytest.mark.parametrize("in_place", [True, False], ids=["one-value", "two-properties"])
def test_a_document_whose_places_double_at_each_level_is_read_or_named_as_too_wide(
    which: str, *, in_place: bool
) -> None:
    """Thirty levels naming the next one twice: the places are one where both hold one value, and
    past any count where each is a property's."""
    defs: dict[str, Any] = {"d30": {"type": "object", "properties": {"k": NUMBER}}}
    for at in range(30):
        two = {"$ref": f"#/$defs/d{at + 1}"}, {"$ref": f"#/$defs/d{at + 1}"}
        both = {"allOf": [*two]}
        defs[f"d{at}"] = both if in_place else _shut(a=two[0], b=two[1])
    schema = _shut(x={"$ref": "#/$defs/d0"}) | {"$defs": defs}
    held: dict[str, Any] = {"inputSchema": _shut(), "outputSchema": _shut()}
    noted = _noted(read_contract({"name": "go", **held, f"{which}Schema": schema}))
    wide = f"tool go: its {which} schema holds values at more than 8,192 places: no bound, name or"
    if not in_place:
        assert [one[: len(wide)] for one in noted] == [wide]
    else:
        ends = [f"tool go: go.x.k has no {side} bound" for side in ("lower", "upper")]
        assert noted == (ends if which == "input" else [])


#: A value of each keyword a schema of `_ALWAYS_READ` may write.
_WRITING: dict[str, Any] = {
    **{key: [{}] for key in ("allOf", "anyOf", "oneOf", "prefixItems")},
    **{key: {"a": {}} for key in ("properties", "patternProperties", "$defs", "dependentSchemas")},
    **dict.fromkeys(("title", "description", "$comment", "format", "pattern"), "a"),
    **dict.fromkeys(("$ref", "$dynamicRef"), "#"),
    **dict.fromkeys(("$anchor", "$dynamicAnchor"), "a"),
    **{key: [1] for key in ("enum", "examples")},
    "$id": "https://a.example/b",
    "type": "object",
    "required": ["a"],
    "dependentRequired": {"a": ["b"]},
    "uniqueItems": True,
    "$vocabulary": {},
}


def test_the_keywords_read_whatever_stands_beside_them_are_those_no_draft_ignores() -> None:
    """Each is known to draft 2020-12 written alone, which is how one resting on another is
    ignored, and each the draft may ignore is left to the companion."""
    for keyword in meaning._ALWAYS_READ:
        assert ignored_keywords({keyword: _WRITING.get(keyword, {})}, ("format",)) == [], keyword
    for keyword in ("then", "else", "minContains", "maxContains", "additionalItems", "maximun"):
        assert ignored_keywords({keyword: {}}, ("format",)) == [(keyword, f"/{keyword}")]
        assert keyword not in meaning._ALWAYS_READ
    assert "$schema" not in meaning._ALWAYS_READ


@pytest.mark.parametrize(
    ("schema", "scanned"),
    [
        (_record(a=TEXT), ({"a"}, False, False)),
        (_record(a=NUMBER), ({"a"}, False, True)),
        (_record(a={"type": ["integer", "null"]}), ({"a"}, False, True)),
        ({"type": "object", "required": ["a"]}, ({"a"}, True, False)),
        ({"required": ["b"], "items": _record(a=TEXT)}, ({"a", "b"}, True, False)),
        ({"allOf": [{"anyOf": [_record(a=TEXT)]}], "$defs": {"d": _record(b=TEXT)}}, None),
        ({"items": {"required": ["a"], "properties": {"b": {}}}}, ({"a", "b"}, True, False)),
        # A name or a value is no schema: a property is called `type`, and a constant is a record.
        (_record(type={"const": {"type": "number", "required": ["b"]}}), ({"type"}, False, False)),
        ({"dependentRequired": {"a": ["b"]}}, ({"a"}, False, False)),
        # A keyword the draft does not define may hold a schema a reference names.
        ({"components": {"c": _record(b=TEXT)}, "$ref": "#/components/c"}, ({"b"}, True, True)),
        (True, (set(), False, False)),
    ],
    ids=[
        *(
            "a-text",
            "a-number",
            "a-list-of-types",
            "undescribed",
            "one-undescribed",
            "nested",
            "an-item",
        ),
        *("a-property-named-type", "dependent", "under-another-keyword", "true"),
    ],
)
def test_what_the_schemas_of_a_document_write_is_read_in_one_scan(
    schema: object, scanned: tuple[set[str], bool, bool] | None
) -> None:
    held = meaning._scan(schema)
    assert (held.names, held.loose, held.numbers) == (scanned or ({"a", "b"}, False, False))


def test_a_schema_the_library_writes_is_read_once_and_the_kept_are_bounded(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(meaning, "_WRITTEN", {})
    monkeypatch.setattr(meaning, "_KEPT_WRITTEN", 2)
    goal, guard = _record(a=TEXT) | {"maximun": 1}, _record(b=TEXT)
    held = Written("task t", ("goal",), goal)
    words, names = meaning._wrote(held)
    assert (words, names) == ([("its", "maximun", "/maximun")], {"a"})
    assert meaning._wrote(held)[0] is words
    # A guard's names are read against its own tool.
    assert meaning._wrote(Written("policy p", ("transitions", 0, "result"), guard)) == ([], set())
    assert list(meaning._WRITTEN) == [id(goal), id(guard)]
    # An identity taken again is of another schema, and past the most kept each is dropped.
    meaning._WRITTEN[id(goal)] = guard, [], frozenset()
    assert meaning._wrote(held) == (words, {"a"})
    assert list(meaning._WRITTEN) == [id(goal)]


def test_a_place_below_one_the_companion_refuses_apart_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The record is refused where it is compiled apart from its document, and its text is not."""
    door = _shut(note=TEXT)
    compiled = meaning._Read.set_of

    def refusing(self: meaning._Read, schema: object) -> object:
        if schema is door:
            raise Unsupported
        return compiled(self, schema)

    monkeypatch.setattr(meaning._Read, "set_of", refusing)
    shut = _shut(door=door)
    contract = read_contract({"name": "scan", "inputSchema": _shut(), "outputSchema": shut})
    assert _noted(contract) == [
        "tool scan: scan.door.note may return any string: an agent reads it unbounded"
    ]


def test_a_target_that_holds_no_record_is_asked_of_no_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A key a schema does not declare is a record's, so a result meets no other target so."""
    asked: list[object] = []
    under = meaning._undeclared_only
    monkeypatch.setattr(
        meaning, "_undeclared_only", lambda one, targets: asked.extend(targets) or under(one, [])
    )
    given = _shut(a=UNIT, b=TEXT, c=CLEAR, d={"type": ["object", "null"]})
    _noted(read_contract({"name": "go", "inputSchema": given, "outputSchema": CLEAR}))
    assert [name for name, _ in cast("Any", asked)] == ["go.c", "go.d"]


_LEAVES = st.fixed_dictionaries(
    {"type": st.sampled_from(["number", "integer", ["number", "null"]])},
    optional={
        "minimum": st.just(0),
        "maximum": st.just(9),
        "exclusiveMaximum": st.just(8),
        "multipleOf": st.just(0.5),
        "minLength": st.just(2),
        "enum": st.just([1, 2]),
    },
)
_NAMES = st.sampled_from(["a", "b", "c"])
_NESTED = st.recursive(
    _LEAVES,
    lambda inner: st.one_of(
        st.builds(
            lambda sub, asked: {"type": "array", "items": sub, "maxItems": 2} | asked,
            inner,
            st.sampled_from([{}, {}, {"contains": {"maximum": 3}}]),
        ),
        st.builds(
            lambda named, held: _record(**named) | held,
            st.dictionaries(_NAMES, inner, min_size=1, max_size=2),
            st.one_of(
                st.just({}),
                st.just({"not": {"properties": {"a": {"minimum": 5}}, "required": ["a"]}}),
                inner.map(lambda sub: {"additionalProperties": sub}),
            ),
        ),
        st.builds(
            lambda key, branches: {key: branches},
            st.sampled_from(["allOf", "anyOf", "oneOf"]),
            st.lists(inner, min_size=2, max_size=2),
        ),
    ),
    max_leaves=6,
)


def _placed(value: Any, steps: list[str], put: object) -> Iterator[Any]:
    """Yield ``value`` with ``put`` at each place ``steps`` lead to, a key a record lacks added.

    A key no property names is one outside `_NAMES`.
    """
    if not steps:
        yield put
        return
    step, *rest = steps
    if step == "[]" and isinstance(value, list):
        for at, item in enumerate(value):
            yield from ([*value[:at], one, *value[at + 1 :]] for one in _placed(item, rest, put))
    elif step != "[]" and isinstance(value, dict):
        others = [*(value.keys() - {"a", "b", "c"}), "zz"]
        for key in others if step == ".*" else [step[1:]]:
            yield from (value | {key: one} for one in _placed(value.get(key), rest, put))


@settings(deadline=None)
@given(_NESTED)
def test_each_side_noted_open_takes_a_number_past_every_bound_at_its_place(
    argument: dict[str, Any],
) -> None:
    """A value drawn of the argument takes a number of any size at the place, on that side. One no
    draw reaches takes none of a small one there either, and shows nothing."""
    try:
        move = _move(argument)
    except Unsupported:
        return
    root = {"type": "object", "properties": {"x": argument}, "required": ["x"]}
    drawn = [one["x"] for one in Sampler(root, random.Random(1)).draw(root, 40)]
    for side in _open(argument):
        path, end = side.rsplit(" ", 1)
        steps = re.findall(r"\[\]|\.\*|\.\w+", path)
        taken = {
            put
            for put in (0, 1, 2, 4, 5, 6, 7, 10, -1, 1e300, -1e300)
            for one in drawn
            for held in _placed(one, steps, put)
            if move.accepts.is_valid({"x": held})
        }
        assert not taken or (1e300 if end == "upper" else -1e300) in taken


def test_a_schema_read_from_its_keywords_is_neither_walked_nor_drawn_from(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A record of plain keywords is open or closed as written, and holds what it requires, and a
    list of strings holds no other text, so none is drawn from and no name is looked for."""

    def refused(*_: object) -> None:
        raise AssertionError

    for name in ("Sampler", "_nodes"):
        monkeypatch.setattr(meaning, name, refused)
    monkeypatch.setattr(meaning, "ignored_keywords", refused)
    listed = _record(said={"enum": ["spoken", "queued"]}, a=_shut(b=UNIT))
    contract = read_contract({"name": "say", "inputSchema": _shut(a=UNIT), "outputSchema": listed})
    assert _noted(contract) == [f"tools.json: {meaning._WHOLE.format('say')}"]


def test_a_set_refusing_a_plain_text_is_not_asked_whether_it_holds_every_string(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """valgebra may leave the question open, and a text outside the set answers it."""

    def refused(_: object) -> None:
        raise AssertionError

    asked = compile_schema({"type": "object"})
    assert meaning._any_string(compile_schema(TEXT)) == "proven"
    monkeypatch.setattr(meaning, "_certainty", refused)
    assert meaning._any_string(asked) is None


@pytest.mark.parametrize(
    ("beside", "noted"),
    [({}, True), ({"properties": {"at": {"maxLength": 9}}}, False)],
    ids=["one-schema", "two-schemas"],
)
def test_a_format_at_a_place_two_schemas_give_is_read_with_neither_alone(
    beside: dict[str, Any], *, noted: bool
) -> None:
    to = {"allOf": [_record(at={"type": "string", "format": "email"}), beside]}
    said = "tool move: move.x.at takes every string: its `format` is read as an annotation"
    assert _noted(_move(to)) == [said] * noted


@pytest.mark.parametrize(
    ("argument", "places"),
    [
        ({"type": "array", "items": _record(at=EMAIL)}, ["[].at"]),
        (_record(a=True, at=EMAIL), [".at"]),
        (_record(a=TEXT, at={"anyOf": [EMAIL, {"type": "null"}]}), [".at"]),
        # Two branches give the place, and a value there may meet either.
        ({"anyOf": [_record(at=EMAIL), _record(at={"format": "date"})]}, []),
    ],
    ids=["an-item-s-field", "beside-any-value", "an-optional-one", "two-branches"],
)
def test_a_format_is_noted_at_each_place_one_schema_gives(
    argument: dict[str, Any], places: list[str]
) -> None:
    said = "takes every string: its `format` is read as an annotation"
    noted = [one for one in _noted(_move(argument)) if "`format`" in one]
    assert noted == [f"tool move: move.x{place} {said}" for place in places]
    (slot,) = _move(argument).arguments
    read = meaning._Read(_record(x=argument))
    held = [path for path, _ in meaning._formatted(read, meaning._of_schemas(), slot)]
    assert held == ["", *places]


def test_a_format_is_noted_beside_an_argument_that_takes_any_value() -> None:
    listed = {"name": "go", "inputSchema": _record(a=True, at=EMAIL), "outputSchema": _shut()}
    said = "takes every string: its `format` is read as an annotation"
    assert _noted(read_contract(listed)) == [f"tool go: go.at {said}"]


def test_a_format_at_a_place_the_companion_refuses_apart_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refusing(*_: object) -> None:
        raise Unsupported

    monkeypatch.setattr(meaning._Read, "set_of", refusing)
    (slot,) = _move(_record(at=EMAIL)).arguments
    read = meaning._Read(_record(x=slot.schema))
    assert [*meaning._formatted(read, meaning._of_schemas(), slot)] == [("", slot)]


def test_a_document_that_writes_none_of_a_keyword_is_not_walked_for_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refused(*_: object) -> None:
        raise AssertionError

    for name in ("_formatted", "_untyped_consts", "_of_sides"):
        monkeypatch.setattr(meaning, name, refused)
    says = "say declares no output schema, and an agent reads whatever a call answers"
    say = read_contract({"name": "say", "inputSchema": _shut(a=TEXT)})
    assert _noted(say) == [f"tools.json: {says}"]


@pytest.mark.parametrize(
    ("argument", "noted"),
    [
        (_record(a=NUMBER), ["move.x.a has no lower bound", "move.x.a has no upper bound"]),
        (
            {"type": "object", "required": ["a"]},
            [
                (
                    "its input schema requires a of move.x, which no `properties` beside it "
                    "describes: any value there meets it"
                )
            ],
        ),
        (
            _record(a=_record(b=NUMBER)),
            [
                (
                    "its input schema holds values at more than 2 places: no bound, name or text "
                    "of one is read"
                )
            ],
        ),
    ],
    ids=["two-places", "two-records", "three-places"],
)
def test_a_document_is_read_up_to_the_most_places(
    monkeypatch: pytest.MonkeyPatch, argument: dict[str, Any], noted: list[str]
) -> None:
    monkeypatch.setattr(meaning, "_MOST_PLACES", 2)
    assert _noted(_move(argument)) == [f"tool move: {one}" for one in noted]


def test_what_one_schema_alone_says_of_a_place_is_met_with_nothing() -> None:
    """A set met with itself, or the one of a single branch, is that set and no other built."""

    def refused(*_: object) -> Any:
        raise AssertionError

    how = meaning._How(refused, refused, refused)
    here, found = object(), cast("Any", {})
    meaning._meet(how, found, {(".a",): here})
    meaning._meet(how, found, {(".a",): here})
    assert found == {(".a",): here}
    assert meaning._settled(how, {(".a",): [here]}) == {(".a",): here}


def test_the_key_a_record_is_asked_a_text_under_is_one_no_schema_names() -> None:
    for names, key in (
        (set[str](), "note"),
        ({"note"}, "note_"),
        ({"note", "_", "note_"}, "note__"),
    ):
        assert meaning._unlisted_key(frozenset(names)) == key


def test_a_record_a_reference_gives_is_drawn_in_its_document() -> None:
    door = {"$ref": "#/$defs/door"}
    given = _shut(door=door) | {"$defs": {"door": _record(b=UNIT)}}
    contract = read_contract({"name": "scan", "inputSchema": _shut(), "outputSchema": given})
    (noted,) = _noted(contract)
    assert "scan.door" in noted
