"""A library on disk read: its files' keys, the flags its listing sets and the rules it holds."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from valgebra_planning.contracts import read_contract
from valgebra_planning.library import (
    asserts_format,
    non_text_blocks,
    read_library,
    reads_closed,
)

PARCELS = Path(__file__).parent.parent / "examples" / "parcels"
TRACKING = {"tracking": {"type": "string", "pattern": "^[A-Z]{2}[0-9]{9}[A-Z]{2}$"}}
LABEL = {"type": "string", "pattern": "^lbl_[0-9]+$"}


def _library(tmp_path: Path, **files: Any) -> Path:
    """Return a copy of the parcels, each file ``files`` names changed by the function given."""
    library = tmp_path / "library"
    shutil.copytree(PARCELS, library)
    for name, change in files.items():
        path = library / f"{name}.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        path.write_text(json.dumps(change(document)), encoding="utf-8")
    return library


def _tasks(*tasks: dict[str, Any]) -> Any:
    """Return a change of ``tasks.json`` adding ``tasks`` to the parcels' own."""
    return lambda document: {"tasks": [*document["tasks"], *tasks]}


def _listing(**keys: Any) -> Any:
    """Return a change of ``tools.json`` setting ``keys`` beside the parcels' listing."""
    return lambda document: document | keys


def test_a_library_listing_two_tools_of_one_name_is_refused_naming_it(tmp_path: Path) -> None:
    # A call names a tool by its name alone, so one of the two contracts would hold the other's
    # calls: the library is refused, as two names one alias spells are.
    def twice(document: dict[str, Any]) -> dict[str, Any]:
        first = document["tools"][0]
        return document | {"tools": [*document["tools"], first | {"description": "again"}]}

    name = json.loads((PARCELS / "tools.json").read_text(encoding="utf-8"))["tools"][0]["name"]
    with pytest.raises(ValueError, match=f"^tools.json lists two tools named '{name}'$"):
        read_library(_library(tmp_path, tools=twice))


@pytest.mark.parametrize(
    ("source", "read"),
    [("order", True), ("note", False)],
    ids=["an-input-it-requires", "an-input-it-does-not-require"],
)
def test_a_flow_s_source_is_an_input_a_task_written_as_one_object_holds(
    tmp_path: Path, source: str, *, read: bool
) -> None:
    # The inputs as one object schema are read as `read_task` reads them: an input it requires
    # is held, and one it declares and does not require is no value a program reads.
    task = {
        "name": "notify an order",
        "inputs": {
            "type": "object",
            "properties": {"order": {"type": "string"}, "note": {"type": "string"}},
            "required": ["order"],
        },
        "goal": True,
    }
    library = _library(
        tmp_path,
        tasks=_tasks(task),
        flows=lambda document: {"flows": [document["flows"][0] | {"sources": [source]}]},
    )
    if read:
        assert read_library(library).flows["notices go to verified addresses"].sources == {source}
        return
    with pytest.raises(ValueError, match=f"the source '{source}' names no tool listed and no task"):
        read_library(library)


def test_a_library_with_no_files_holds_no_tool_and_no_task(tmp_path: Path) -> None:
    library = read_library(tmp_path)
    assert library.tools == {}
    assert library.problems == ()


@pytest.mark.parametrize(
    ("task", "refused", "said"),
    [
        (
            {"name": "t", "inputs": TRACKING, "goal": LABEL, "goals": [LABEL]},
            ValueError,
            "task 't' names a `goal` or its `goals` in order, one of the two",
        ),
        (
            {"name": "t", "inputs": TRACKING, "goals": []},
            TypeError,
            "task 't': `goals` is a list of JSON Schemas, the first preferred",
        ),
        (
            {"name": "t", "inputs": TRACKING, "goal": LABEL, "depth": 0},
            ValueError,
            "task 't': 'depth' is a positive integer, not 0",
        ),
        (
            {"name": "t", "inputs": TRACKING, "goal": LABEL, "errors": "yes"},
            TypeError,
            "task 't': 'errors' is true or false, not str",
        ),
    ],
    ids=["goal-and-goals", "no-goals", "depth-0", "errors-a-text"],
)
def test_a_task_the_library_cannot_read_is_refused_by_name(
    tmp_path: Path, task: dict[str, Any], refused: type[Exception], said: str
) -> None:
    with pytest.raises(refused) as raised:
        read_library(_library(tmp_path, tasks=_tasks(task)))
    assert str(raised.value) == said


def test_a_task_bounds_its_own_depth_from_one(tmp_path: Path) -> None:
    task = {"name": "t", "inputs": TRACKING, "goal": LABEL, "depth": 1}
    assert read_library(_library(tmp_path, tasks=_tasks(task))).problem("t").depth == 1


@pytest.mark.parametrize("key", ["trusted", "assertFormat", "closedResults"])
def test_a_listing_s_flag_that_is_no_boolean_is_refused_naming_its_file(
    tmp_path: Path, key: str
) -> None:
    library = _library(tmp_path, tools=_listing(**{key: "yes"}))
    said = f"tools.json: {key!r} is true or false, not str"
    with pytest.raises(TypeError) as raised:
        read_library(library)
    assert str(raised.value) == said
    if key != "trusted":
        reader = asserts_format if key == "assertFormat" else reads_closed
        with pytest.raises(TypeError) as raised:
            reader(library)
        assert str(raised.value) == said


def test_a_listing_naming_two_unknown_refusing_tools_names_both(tmp_path: Path) -> None:
    library = _library(tmp_path, tools=_listing(refuses=["get_parms", "get_runs"]))
    with pytest.raises(
        ValueError, match=r"^tools\.json: 'refuses' names no tool: 'get_parms', 'get_runs'$"
    ):
        read_library(library)


def test_tools_read_open_for_a_library_reading_results_closed_are_each_named(
    tmp_path: Path,
) -> None:
    library = _library(tmp_path, tools=_listing(closedResults=True))
    listing = json.loads((PARCELS / "tools.json").read_text(encoding="utf-8"))["tools"]
    opened = {spec["name"]: read_contract(spec) for spec in listing}
    with pytest.raises(ValueError, match="read open") as raised:
        read_library(library, opened)
    named = ", ".join(sorted(name for name, c in opened.items() if c.returns is not None))
    assert str(raised.value) == (
        f"tools.json reads results closed, and these tools were read open: {named}"
    )


def test_two_flows_of_one_name_are_refused_naming_it(tmp_path: Path) -> None:
    def twice(document: Any) -> Any:
        return {"flows": [*document["flows"], *document["flows"]]}

    with pytest.raises(ValueError, match="two flows") as raised:
        read_library(_library(tmp_path, flows=twice))
    assert str(raised.value) == (
        "two flows are named 'notices go to verified addresses': a name is one rule's"
    )


def test_a_list_of_block_types_that_is_neither_is_refused_whole(tmp_path: Path) -> None:
    library = _library(tmp_path, tools=_listing(nonTextBlocks="camera"))
    with pytest.raises(TypeError) as raised:
        non_text_blocks(library)
    assert str(raised.value) == (
        "tools.json: 'nonTextBlocks' is a list of tool names or maps a tool's name to block "
        "types, not 'camera'"
    )


EMAIL = {"type": "string", "format": "email"}


def test_a_library_asserting_formats_reads_each_task_policy_flow_and_postcondition_so(
    tmp_path: Path,
) -> None:
    def policy(document: Any) -> Any:
        guard = {"properties": {"email": EMAIL}, "required": ["email"]}
        noticed = {"from": "start", "tool": "notify", "arguments": guard, "to": "noticed"}
        rule = {"name": "notices", "initial": "start", "bad": [], "transitions": [noticed]}
        return {"policies": [*document["policies"], rule]}

    def flow(document: Any) -> Any:
        return {"flows": [document["flows"][0] | {"endorsed": EMAIL}]}

    shown = {
        "after": "notify",
        "read": "verify_contact",
        "with": {"email": "email"},
        "shows": {"properties": {"email": EMAIL}},
    }
    task = {"name": "an address", "inputs": {"email": {"type": "string"}}, "goal": EMAIL}
    library = read_library(
        _library(
            tmp_path,
            tools=_listing(assertFormat=True, postconditions=[shown]),
            tasks=_tasks(task),
            policies=policy,
            flows=flow,
        )
    )
    assert not library.problem("an address").task.goal.is_valid("nobody")
    [noticed] = library.policies["notices"].transitions
    assert not noticed.guard.is_valid({"email": "nobody"})
    endorsed = library.flows["notices go to verified addresses"].endorsed
    assert endorsed is not None
    assert not endorsed.is_valid("nobody")
    assert library.postconditions[0].asserted


def test_a_task_reads_its_stops_its_fresh_arguments_and_its_mined_types(
    tmp_path: Path,
) -> None:
    task = {
        "name": "a label, stopping on a lost parcel",
        "inputs": TRACKING,
        "goal": LABEL,
        "stops": {"find_parcel": {"type": "object"}},
        "fresh": ["book_return.state"],
    }
    library = read_library(_library(tmp_path, tasks=_tasks(task)))
    read = library.problem("a label, stopping on a lost parcel").task
    assert [tool for tool, _ in read.stops] == ["find_parcel"]
    assert read.fresh == (("book_return", "state"),)
    assert library.problem("a label, stopping on a lost parcel").types is None
    mined = library.problem("notify a parcel's contact, types mined from observed calls")
    assert mined.types is not None


def test_a_task_names_the_inputs_its_answer_is_read_from(tmp_path: Path) -> None:
    task = {"name": "t", "inputs": TRACKING, "goal": LABEL, "reads": ["tracking"]}
    library = read_library(_library(tmp_path, tasks=_tasks(task)))
    assert library.problem("t").task.reads == frozenset({"tracking"})


@pytest.mark.parametrize(
    ("task", "said"),
    [
        ({"name": "t", "goal": LABEL}, "task 't' names no 'inputs'"),
        ({"inputs": TRACKING, "goal": LABEL}, "task None names no 'name'"),
        ({"goal": LABEL}, "task None names no 'name'"),
    ],
    ids=["no-inputs", "no-name", "neither"],
)
def test_a_task_lacking_its_name_or_its_inputs_is_refused_naming_the_key(
    tmp_path: Path, task: dict[str, Any], said: str
) -> None:
    with pytest.raises(ValueError, match="names no") as raised:
        read_library(_library(tmp_path, tasks=_tasks(task)))
    assert str(raised.value) == said
