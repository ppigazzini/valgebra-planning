"""What `check` says of a set a program tests a value against by name."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from open_sets import UNMET

from valgebra_planning import vacuity
from valgebra_planning.cli import main
from valgebra_planning.library import Library, read_library
from valgebra_planning.meaning import findings
from valgebra_planning.vacuity import Certainty, vacuities

NUMBER = {"type": "number", "minimum": 0, "maximum": 9}
UNPARTED = "a test of it parts no value a tool's output schema or a task's input declares"


def _record(**properties: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": sorted(properties),
        "additionalProperties": False,
    }


def _held(directory: Path, near: object, *results: Any, **inputs: Any) -> Library:
    """Return a library naming the set ``near``, a tool returning each of ``results``, None for a
    tool that declares none, and a task holding ``inputs``."""
    tools = [
        {"name": f"t{at}", "inputSchema": {"type": "object"}}
        | ({} if result is None else {"outputSchema": result})
        for at, result in enumerate(results)
    ]
    task = {"name": "t", "inputs": inputs, "goal": {"type": "string"}}
    for name, document in (
        ("tools", {"tools": tools}),
        ("tasks", {"tasks": [task]}),
        ("sets", {"sets": {"near": near}}),
    ):
        (directory / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    return read_library(directory)


def _said(library: Library) -> tuple[list[tuple[str, Certainty]], list[str]]:
    """Return what holds vacuously of the set, and what `check` notes of it."""
    dead = [(f.finding, f.certainty) for f in vacuities(library) if f.where == "set near"]
    return dead, [f.finding for f in findings(library) if f.where == "set near"]


def _capped(key: str, *, required: bool = True) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {key: {"maximum": 1}},
        **({"required": [key]} if required else {}),
    }


@pytest.mark.parametrize("required", [False, True], ids=["met-by-every", "met-by-none"])
def test_check_names_a_set_whose_misspelled_property_parts_no_result(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *, required: bool
) -> None:
    """Capped at `distnce_m`, each measurement is near, however far, or none is."""
    measured = _record(distance_m=NUMBER)
    assert _said(_held(tmp_path, _capped("distance_m", required=required), measured)) == ([], [])
    assert main(["check", str(tmp_path)]) == 0
    capsys.readouterr()
    slipped = _said(_held(tmp_path, _capped("distnce_m", required=required), measured))
    reads = (
        "reads distnce_m (distance_m?), in no `properties` of a tool's schemas or a task's inputs"
    )
    assert slipped == ([(UNPARTED, "proven")], [reads])
    assert main(["check", str(tmp_path)]) == 1
    assert f"set near: {UNPARTED}" in capsys.readouterr().out


NESTED = {"type": "array", "items": _record(pose=_record(z=NUMBER))}


@pytest.mark.parametrize(
    ("near", "results", "inputs"),
    [
        ({"type": "number", "maximum": 1}, [_record(a={"type": "string"}), NESTED], {}),
        (
            {"type": "number", "maximum": 1},
            [{"type": "object", "properties": {"z": NUMBER}, "additionalProperties": False}],
            {},
        ),
        ({"const": "a"}, [_record(z=NUMBER)], {"at": {"enum": ["a", "b"]}}),
        ({"const": "a"}, [_record(z=NUMBER)], {"at": _record(near={"enum": ["a", "b"]})}),
        ({"const": "a"}, [_record(z=NUMBER), None], {}),
    ],
    ids=[
        "in-a-field-of-an-item",
        "in-an-optional-field",
        "an-input",
        "a-field-of-an-input",
        "a-result-no-schema-declares",
    ],
)
def test_a_set_that_parts_a_value_at_some_place_is_not_named(
    tmp_path: Path, near: dict[str, Any], results: list[Any], inputs: dict[str, Any]
) -> None:
    assert _said(_held(tmp_path, near, *results, **inputs)) == ([], [])


def test_a_set_apart_from_each_place_or_around_it_is_named(tmp_path: Path) -> None:
    """Every number declared lies in it and no text does, so no test of it parts either."""
    results = [_record(a={"type": "string"}), NESTED]
    found = _held(tmp_path, {"type": "number", "maximum": 20}, *results, at={"type": "string"})
    assert _said(found) == ([(UNPARTED, "proven")], [])


@pytest.mark.parametrize(
    ("near", "said"),
    [({}, "every JSON value meets it"), ({"not": {}}, "no value meets it")],
    ids=["every", "none"],
)
def test_a_set_of_every_value_or_none_is_named_as_that_alone(
    tmp_path: Path, near: dict[str, Any], said: str
) -> None:
    assert _said(_held(tmp_path, near, _record(z=NUMBER))) == ([(said, "proven")], [])


def test_a_set_valgebra_cannot_part_a_place_from_is_undecided(tmp_path: Path) -> None:
    """Every multiple of 0.9 is one of 0.3, which valgebra leaves open."""
    ninths = {"type": "number", "multipleOf": UNMET["multipleOf"]}
    found = _held(tmp_path, {"type": "number", **UNMET["not"]}, _record(z=ninths), at={"const": 1})
    assert _said(found) == ([(UNPARTED, "undecided")], [])


@pytest.mark.parametrize(
    "near", [{"multipleOf": 0.6}, {"not": {"multipleOf": 0.6}}], ids=["outside", "inside"]
)
def test_a_value_drawn_at_a_place_shows_a_set_parts_it(tmp_path: Path, near: Any) -> None:
    """valgebra leaves open whether a multiple of 0.3 is none of 0.6; 0.3, drawn, is one."""
    thirds = {"$ref": "#/$defs/n", "$defs": {"n": {"type": "number", "multipleOf": 0.3}}}
    assert _said(_held(tmp_path, near, thirds)) == ([], [])


def test_each_place_a_library_declares_is_read_once_up_to_the_most(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    library = _held(tmp_path, {"const": 1}, NESTED)
    paths = [(), ("[]",), ("[]", "pose"), ("[]", "pose", "z")]
    assert [slot.path for slot in vacuity._declared(library)] == paths
    for most, held in ((len(paths), paths), (len(paths) - 1, [])):
        monkeypatch.setattr(vacuity, "_PLACES", most)
        assert [slot.path for slot in vacuity._declared(library)] == held


def test_a_set_is_asked_of_no_place_where_they_are_not_all_known(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A chain holds itself at every depth, and a field the companion refuses apart has no set."""
    link = {"type": "object", "properties": {"next": {"$ref": "#/$defs/link"}}}
    chain = {"$ref": "#/$defs/link", "type": "object", "$defs": {"link": link}}
    assert vacuity._declared(_held(tmp_path, {"const": 1}, chain)) == []
    whole = _held(tmp_path, {"const": 1}, _record(z={"const": 2}))
    assert [slot.path for slot in vacuity._declared(whole)] == [(), ("z",)]
    monkeypatch.setattr(vacuity, "declared_slot", lambda *_: None)
    assert vacuity._declared(whole) == []


def test_a_property_no_schema_lists_is_noted_wherever_a_library_writes_a_set(
    tmp_path: Path,
) -> None:
    """Beside a tool that declares no result, which may return the key, only one resembling a
    listed one is; a policy's guards are read against their own tools, and inputs name their own."""
    slip = _capped("distnce_m")
    tools = [
        {
            "name": "look",
            "inputSchema": _record(at=NUMBER),
            "outputSchema": _record(distance_m=NUMBER),
        },
        {"name": "say", "inputSchema": _record(text={"type": "string"})},
    ]
    steps = [{"from": "s", "tool": "look", "result": slip, "to": "bad"}]
    flow = {"name": "f", "sources": ["look"], "sink": {"tool": "say", "argument": "text"}}
    inputs = {"here": _record(where=NUMBER)}
    task = {"name": "t", "inputs": inputs, "goals": [slip, _capped("where")]}
    post = {"after": "say", "read": "look", "with": {"at": "text"}}
    documents = {
        "tools": {
            "tools": tools,
            "postconditions": [post | {"when": _capped("zzz"), "shows": slip}],
        },
        "policies": {
            "policies": [{"name": "p", "initial": "s", "bad": ["bad"], "transitions": steps}]
        },
        "flows": {"flows": [flow | {"endorsed": slip}]},
        "tasks": {"tasks": [task | {"stops": {"look": slip}}]},
        "sets": {"sets": {"near": {"allOf": [slip, {"not": _capped("texts")}]}}},
    }

    def noted() -> list[tuple[str, str]]:
        for name, document in documents.items():
            (tmp_path / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
        found = findings(read_library(tmp_path))
        assert {f.certainty for f in found if f.finding.startswith("reads ")} == {"proven"}
        return [
            (f.where, f.finding.removeprefix("reads ").split(", in no")[0])
            for f in found
            if f.finding.startswith("reads ")
        ]

    near = "distnce_m (distance_m?)"
    slipped = [
        ("set near", f"{near}, texts (text?)"),
        ("postcondition of say on look", near),
        ("flow f", near),
        ("task t", near),
        ("task t", near),
    ]
    assert noted() == slipped
    tools[1]["outputSchema"] = _record(said={"type": "boolean"})
    assert noted() == [*slipped[:1], ("postcondition of say on look", "zzz"), *slipped[1:]]
