"""A library on disk read: its files' keys, the flags its listing sets and the rules it holds."""

from __future__ import annotations

import contextlib
import json
import re
import shutil
import sys
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from valgebra import ValidationError
from valgebra_jsonschema import UnsupportedDialect

from valgebra_planning import library
from valgebra_planning._valgebra import Unsupported, compile_schema
from valgebra_planning.contracts import read_contract
from valgebra_planning.critic import critique
from valgebra_planning.library import (
    Library,
    asserts_format,
    instructions,
    non_text_blocks,
    read_library,
    reads_closed,
)
from valgebra_planning.meaning import findings
from valgebra_planning.planner import plan
from valgebra_planning.program import render

PARCELS = Path(__file__).parent.parent / "examples" / "parcels"
TRACKING = {"tracking": {"type": "string", "pattern": "^[A-Z]{2}[0-9]{9}[A-Z]{2}$"}}
LABEL = {"type": "string", "pattern": "^lbl_[0-9]+$"}
#: The stack a library is read on where how deep a text Python reads is asked: from 3.14 the
#: JSON scanner's recursion is bounded by the reading thread's stack, so a runner whose main
#: thread has more reads deeper. 8 MiB, Linux's default, stops it between 50,000 and 100,000.
_STACK = 8 * 1024 * 1024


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


@pytest.mark.parametrize("repeated", [1, 2], ids=["one-name", "two-names"])
def test_a_library_listing_two_tools_of_one_name_is_refused_naming_it(
    tmp_path: Path, repeated: int
) -> None:
    # A call names a tool by its name alone, so one of the two contracts would hold the other's
    # calls: the library is refused, as two names one alias spells are, naming each in order.
    def twice(document: dict[str, Any]) -> dict[str, Any]:
        again = [tool | {"description": "again"} for tool in document["tools"][:repeated]]
        return document | {"tools": [*document["tools"], *again]}

    listed = json.loads((PARCELS / "tools.json").read_text(encoding="utf-8"))["tools"]
    names = ", ".join(sorted(repr(tool["name"]) for tool in listed[:repeated]))
    with pytest.raises(ValueError, match=f"^tools.json lists two tools named {names}$"):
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


@pytest.mark.parametrize(
    ("name", "document", "said"),
    [
        ("tools", [], "tools.json: expected dict, got [] [dict_type]"),
        ("tools", {"tools": {}}, "tools.json: at tools: expected list, got {} [list_type]"),
        ("flows", {"flows": ["x"]}, "flows.json: at flows[0]: expected dict, got 'x' [dict_type]"),
    ],
    ids=["a-list", "tools-an-object", "a-flow-a-text"],
)
def test_a_library_file_of_another_shape_is_refused_naming_where_it_first_fails(
    tmp_path: Path, name: str, document: Any, said: str
) -> None:
    with pytest.raises(TypeError) as raised:
        read_library(_library(tmp_path, **{name: lambda _: document}))
    assert str(raised.value) == said


def test_a_library_file_failing_at_many_places_is_walked_to_the_first(tmp_path: Path) -> None:
    # The refusal names one place, so the error behind it holds that failure and no other.
    flows = _library(tmp_path, flows=lambda _: {"flows": ["x", "y", "z"]})
    with pytest.raises(TypeError, match=r"at flows\[0\]") as raised:
        read_library(flows)
    behind = raised.value.__context__
    assert isinstance(behind, ValidationError)
    assert [error["path"] for error in behind.errors] == [("flows", 0)]


def test_a_file_s_shape_is_an_object_whose_list_at_its_key_holds_its_items() -> None:
    # Each file's shape is built of this one, at import: a document of another type, no list at
    # the key or an item of another shape is refused, and a key beside is held to its own shape.
    shape = compile_schema(library._file("rows", {"type": "string"}, note={"type": "integer"}))
    refused = [[], "x", {"rows": "a"}, {"rows": {}}, {"rows": [1]}, {"note": "x"}]
    assert [document for document in refused if shape.is_valid(document)] == []
    held = [{}, {"rows": []}, {"rows": ["a"], "note": 1, "other": None}]
    assert [document for document in held if not shape.is_valid(document)] == []


#: A key a case drops rather than sets.
DROP = object()
#: The code valgebra names a value of another type by, for each type it expects.
CODES = {"str": "string_type", "dict": "dict_type", "list": "list_type"}

#: Each place a library file's shape holds: the file, the path set or dropped, the value set
#: there, and the place valgebra names, what it expects and what it got.
SHAPED = [
    ("tools", ("tools", 0, "name"), 1, "tools[0].name", "str", "1"),
    ("tools", ("tools", 0, "name"), DROP, "tools[0].name", "required key 'name'", "missing"),
    ("tools", ("tools", 0, "inputSchema"), [], "tools[0].inputSchema", "dict", "[]"),
    (
        "tools",
        ("tools", 0, "inputSchema"),
        DROP,
        "tools[0].inputSchema",
        "required key 'inputSchema'",
        "missing",
    ),
    ("tools", ("tools", 0, "outputSchema"), True, "tools[0].outputSchema", "dict", "True"),
    ("tools", ("tools", 0, "annotations"), [], "tools[0].annotations", "dict", "[]"),
    ("tools", ("postconditions",), ["x"], "postconditions[0]", "dict", "'x'"),
    ("tasks", ("tasks", 0, "name"), 1, "tasks[0].name", "str", "1"),
    ("tasks", ("tasks", 0, "inputs"), "x", "tasks[0].inputs", "dict", "'x'"),
    ("tasks", ("tasks", 0, "stops"), "x", "tasks[0].stops", "dict", "'x'"),
    ("tasks", ("tasks", 0, "constants"), "x", "tasks[0].constants", "dict", "'x'"),
    ("tasks", ("tasks", 0, "constants"), {"t": 1}, "tasks[0].constants.t", "dict", "1"),
    ("tasks", ("tasks", 0, "fresh"), "x", "tasks[0].fresh", "dict", "'x'"),
    ("tasks", ("tasks", 0, "fresh"), {"t": "x"}, "tasks[0].fresh.t", "list", "'x'"),
    ("tasks", ("tasks", 0, "fresh"), {"t": [1]}, "tasks[0].fresh.t[0]", "str", "1"),
    ("tasks", ("tasks", 0, "reads"), "x", "tasks[0].reads", "list", "'x'"),
    ("tasks", ("tasks", 0, "policies"), "p", "tasks[0].policies", "list", "'p'"),
    ("tasks", ("tasks", 0, "flows"), "f", "tasks[0].flows", "list", "'f'"),
    ("tasks", ("tasks", 0, "types"), 1, "tasks[0].types", "str", "1"),
    ("policies", ("policies", 0, "name"), 1, "policies[0].name", "str", "1"),
    ("policies", ("policies", 0, "initial"), 1, "policies[0].initial", "str", "1"),
    ("policies", ("policies", 0, "bad"), "x", "policies[0].bad", "list", "'x'"),
    ("policies", ("policies", 0, "bad"), [1], "policies[0].bad[0]", "str", "1"),
    ("policies", ("policies", 0, "pending"), "x", "policies[0].pending", "list", "'x'"),
    ("policies", ("policies", 0, "transitions"), {}, "policies[0].transitions", "list", "{}"),
    (
        "policies",
        ("policies", 0, "transitions", 0),
        "x",
        "policies[0].transitions[0]",
        "dict",
        "'x'",
    ),
    *(
        (
            "policies",
            ("policies", 0, key),
            DROP,
            f"policies[0].{key}",
            f"required key '{key}'",
            "missing",
        )
        for key in ("name", "initial", "bad", "transitions")
    ),
    *(
        (
            "policies",
            ("policies", 0, "transitions", 0, key),
            1,
            f"policies[0].transitions[0].{key}",
            "str",
            "1",
        )
        for key in ("from", "to", "tool", "hint")
    ),
    *(
        (
            "policies",
            ("policies", 0, "transitions", 0, key),
            DROP,
            f"policies[0].transitions[0].{key}",
            f"required key '{key}'",
            "missing",
        )
        for key in ("from", "to")
    ),
    ("flows", ("flows", 0, "name"), 1, "flows[0].name", "str", "1"),
    ("flows", ("flows", 0, "sources"), "x", "flows[0].sources", "list", "'x'"),
    ("flows", ("flows", 0, "sources"), [1], "flows[0].sources[0]", "str", "1"),
    ("flows", ("flows", 0, "sink"), 1, "flows[0].sink", "dict", "1"),
    ("flows", ("flows", 0, "sink"), "t.a", "flows[0].sink", "dict", "'t.a'"),
    ("flows", ("flows", 0, "sink", "tool"), 1, "flows[0].sink.tool", "str", "1"),
    ("flows", ("flows", 0, "sink", "argument"), 1, "flows[0].sink.argument", "str", "1"),
    *(
        (
            "flows",
            ("flows", 0, "sink", key),
            DROP,
            f"flows[0].sink.{key}",
            f"required key '{key}'",
            "missing",
        )
        for key in ("tool", "argument")
    ),
    *(
        ("flows", ("flows", 0, key), DROP, f"flows[0].{key}", f"required key '{key}'", "missing")
        for key in ("name", "sources", "sink")
    ),
    ("observed", ("calls", 0, "tool"), 1, "calls[0].tool", "str", "1"),
    ("observed", ("calls", 0, "inputs"), "x", "calls[0].inputs", "dict", "'x'"),
    ("observed", ("calls", 0, "tool"), DROP, "calls[0].inputs", "required key 'inputs'", "missing"),
]


@pytest.mark.parametrize(
    ("name", "path", "value", "where", "expected", "got"),
    SHAPED,
    ids=[f"{row[3]}-{'dropped' if row[2] is DROP else 'set'}" for row in SHAPED],
)
def test_each_place_a_library_file_s_shape_holds_is_refused_naming_it(
    tmp_path: Path,
    name: str,
    path: tuple[Any, ...],
    value: Any,
    where: str,
    expected: str,
    got: str,
) -> None:
    # Each is a place a reader reads into or a key it takes without checking: unchecked, a text
    # where a list is read as its letters, or a reader fails on what it reads into.
    def edited(document: Any) -> Any:
        holder = document
        for step in path[:-1]:
            holder = holder[step]
        if value is DROP:
            del holder[path[-1]]
        else:
            holder[path[-1]] = value
        return document

    refused = ValueError if value is DROP else TypeError
    code = "missing_key" if value is DROP else CODES[expected]
    with pytest.raises(refused) as raised:
        read_library(_library(tmp_path, **{name: edited}))
    assert str(raised.value) == f"{name}.json: at {where}: expected {expected}, got {got} [{code}]"


@pytest.mark.parametrize("text", ["{", "[" * 1_000_000 + "]" * 1_000_000], ids=["cut", "too-deep"])
def test_a_library_file_python_reads_no_json_from_is_refused_naming_it(
    tmp_path: Path, text: str
) -> None:
    library = _library(tmp_path)
    (library / "flows.json").write_text(text, encoding="utf-8")
    previous = threading.stack_size(_STACK)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            read = pool.submit(read_library, library)
    finally:
        threading.stack_size(previous)
    with pytest.raises(ValueError, match=r"^flows\.json: "):
        read.result()


def test_a_task_naming_a_rule_the_library_lacks_is_refused_naming_the_rule(
    tmp_path: Path,
) -> None:
    task = {"name": "t", "inputs": TRACKING, "goal": LABEL, "policies": ["nowhere", "elsewhere"]}
    with pytest.raises(ValueError, match=r"^task 't' names ") as raised:
        read_library(_library(tmp_path, tasks=_tasks(task)))
    assert str(raised.value) == "task 't' names 'nowhere', 'elsewhere', which policies.json lacks"


#: The parcels' files, each read once, which a drawn edit changes one place of.
_FILES = {
    path.stem: json.loads(path.read_text(encoding="utf-8")) for path in PARCELS.glob("*.json")
}
_JSON = st.recursive(
    st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(max_size=4),
    lambda inner: (
        st.lists(inner, max_size=3) | st.dictionaries(st.text(max_size=4), inner, max_size=3)
    ),
    max_leaves=6,
)


def _places(value: Any, here: tuple[Any, ...] = ()) -> list[tuple[Any, ...]]:
    """Return the path of ``value`` and of each value inside it, five steps deep at most."""
    found = [here]
    if len(here) < 5 and isinstance(value, dict):
        found += [p for key, inner in value.items() for p in _places(inner, (*here, key))]
    elif len(here) < 5 and isinstance(value, list):
        found += [p for i, inner in enumerate(value) for p in _places(inner, (*here, i))]
    return found


@settings(max_examples=300, deadline=None)
@given(
    name=st.sampled_from(sorted(_FILES)),
    place=st.integers(min_value=0),
    put=_JSON,
    edit=st.sampled_from(["put", "drop"]),
)
def test_a_library_file_edited_anywhere_is_read_or_refused_as_a_reader_refuses(
    name: str, place: int, put: Any, edit: str
) -> None:
    # Whatever one edit leaves, a list where an object was or a key gone, the library reads or
    # refuses it with the `TypeError` or `ValueError` the command line names, and nothing else.
    document = json.loads(json.dumps(_FILES[name]))
    paths = _places(document)
    path = paths[place % len(paths)]
    if not path:
        document = put
    else:
        holder = document
        for step in path[:-1]:
            holder = holder[step]
        if edit == "drop" and isinstance(holder, dict):
            del holder[path[-1]]
        else:
            holder[path[-1]] = put
    with tempfile.TemporaryDirectory() as directory:
        library = Path(directory) / "library"
        shutil.copytree(PARCELS, library)
        (library / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
        with contextlib.suppress(TypeError, ValueError):
            read_library(library)


@pytest.mark.parametrize("read", [read_library, asserts_format, non_text_blocks])
@pytest.mark.parametrize("kind", ["absent", "empty", "misnamed", "a-file"])
def test_a_path_holding_no_tools_is_refused_naming_the_file(
    tmp_path: Path, kind: str, read: Callable[[Path], object]
) -> None:
    path = tmp_path / "library"
    if kind == "a-file":
        path.write_text('{"tools": []}', encoding="utf-8")
    elif kind != "absent":
        path.mkdir()
    if kind == "misnamed":
        (path / "tool.json").write_text('{"tools": []}', encoding="utf-8")
    with pytest.raises(ValueError, match=r"^tools\.json: ") as refused:
        read(path)
    assert str(path / "tools.json") in str(refused.value).replace("\\\\", "\\")


@pytest.mark.parametrize("lacking", ["policies", "flows"])
def test_a_library_lacking_a_file_of_rules_is_refused_where_every_rule_is_held(
    tmp_path: Path, lacking: str
) -> None:
    (tmp_path / "tools.json").write_text('{"tools": []}', encoding="utf-8")
    rules = {"policies", "flows"}
    for kind in rules - {lacking}:
        (tmp_path / f"{kind}.json").write_text(json.dumps({kind: []}), encoding="utf-8")
    empty = library.Library({}, ())
    assert read_library(tmp_path) == empty
    with pytest.raises(ValueError, match=rf"^{lacking}\.json: "):
        read_library(tmp_path, every_rule=True)
    (tmp_path / f"{lacking}.json").write_text(json.dumps({lacking: []}), encoding="utf-8")
    assert read_library(tmp_path, every_rule=True) == empty


@pytest.mark.parametrize(
    "kind",
    [
        "a-directory",
        pytest.param(
            "a-link-to-no-file",
            marks=pytest.mark.skipif(sys.platform == "win32", reason="a link takes a privilege"),
        ),
    ],
)
def test_a_file_that_is_there_and_unread_is_refused_naming_it(tmp_path: Path, kind: str) -> None:
    held = _library(tmp_path)
    policies = held / "policies.json"
    policies.unlink()
    if kind == "a-directory":
        policies.mkdir()
    else:
        policies.symlink_to(tmp_path / "moved.json")
    with pytest.raises(ValueError, match=r"^policies\.json: "):
        read_library(held)


@pytest.mark.parametrize(
    ("name", "text", "twice"),
    [
        ("policies", '{"policies": [{"name": "p"}], "policies": []}', "'policies'"),
        ("flows", '{"flows": [{"sink": 1, "name": "a", "sink": 2}]}', "'sink'"),
        ("tools", '{"tools": [], "assertFormat": true, "assertFormat": false}', "'assertFormat'"),
        ("tools", '{"trusted": true, "tools": [], "trusted": true, "tools": []}', None),
    ],
    ids=["a-list-of-rules", "a-rule-s-own", "a-flag", "two-keys"],
)
def test_a_file_holding_a_key_twice_in_one_object_is_refused_naming_both(
    tmp_path: Path, name: str, text: str, twice: str | None
) -> None:
    held = _library(tmp_path)
    (held / f"{name}.json").write_text(text, encoding="utf-8")
    with pytest.raises(
        ValueError, match=rf"^{name}\.json: an object holds more than one "
    ) as refused:
        read_library(held)
    assert str(refused.value).endswith(twice or "'trusted', 'tools'")


@pytest.mark.parametrize(
    ("name", "token"),
    [("tasks", "Infinity"), ("tools", "-Infinity"), ("policies", "NaN")],
)
def test_a_file_holding_infinity_or_nan_is_refused_naming_it(
    tmp_path: Path, name: str, token: str
) -> None:
    # Python's json reads each, and JSON has none (RFC 8259, §6).
    held = _library(tmp_path)
    (held / f"{name}.json").write_text(f'{{"{name}": [], "x": [{token}]}}', encoding="utf-8")
    with pytest.raises(ValueError, match=rf"^{name}\.json: {re.escape(token)} is no JSON value$"):
        read_library(held)


def test_a_number_past_the_float_range_is_read_as_a_bound(tmp_path: Path) -> None:
    # 1e999 is a JSON number, which Python reads as inf: as a bound it admits every finite one.
    held = _library(tmp_path)
    tools = json.loads((held / "tools.json").read_text(encoding="utf-8"))
    bounded = {"type": "object", "properties": {"x": {"type": "number", "maximum": 0.5}}}
    tools["tools"].append({"name": "walk", "inputSchema": bounded})
    text = json.dumps(tools).replace('"maximum": 0.5', '"maximum": 1e999')
    (held / "tools.json").write_text(text, encoding="utf-8")
    assert read_library(held).tools["walk"].argument("x").values.is_valid(1e308)


@pytest.mark.parametrize("name", ["tasks", "policies", "flows"])
def test_a_file_without_its_list_is_refused_naming_the_key(tmp_path: Path, name: str) -> None:
    held = _library(tmp_path)
    (held / f"{name}.json").write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match=rf"^{name}\.json holds no '{name}', "):
        read_library(held)


def test_a_tools_file_holding_its_flags_alone_lists_no_tool(tmp_path: Path) -> None:
    # A library read over a live server's tools lists none of its own.
    (tmp_path / "tools.json").write_text('{"trusted": true}', encoding="utf-8")
    assert read_library(tmp_path) == library.Library({}, ())


def test_a_task_naming_a_file_of_observed_calls_the_library_lacks_is_refused_naming_it(
    tmp_path: Path,
) -> None:
    task = {"name": "t", "inputs": TRACKING, "goal": LABEL, "types": "seen.json"}
    held = _library(tmp_path, tasks=_tasks(task))
    with pytest.raises(ValueError, match=r"^seen\.json: "):
        read_library(held)
    (held / "seen.json").write_text('{"calls": []}', encoding="utf-8")
    assert read_library(held).problem("t").types is not None


def test_the_tools_a_library_lists_itself_are_read_as_the_library_reads_them(
    tmp_path: Path,
) -> None:
    """A tool with no output schema returns what a task's log saw it return."""
    task = {"name": "t", "inputs": TRACKING, "goal": LABEL, "types": "seen.json"}
    find = {"name": "find", "inputSchema": {"type": "object"}}
    for name, listed in (("tools", [find]), ("tasks", [task])):
        (tmp_path / f"{name}.json").write_text(json.dumps({name: listed}), encoding="utf-8")
    call = {"tool": "find", "arguments": {}, "result": {"at": "dock"}}
    (tmp_path / "seen.json").write_text(json.dumps({"calls": [call]}), encoding="utf-8")
    [tool] = library.own_tools(tmp_path).values()
    assert tool.inferred
    assert tool.schemas == read_library(tmp_path).tools["find"].schemas
    (tmp_path / "tasks.json").unlink()
    [tool] = library.own_tools(tmp_path).values()
    assert not tool.inferred


@pytest.mark.parametrize("key", ["assertFormat", "closedResults"])
def test_a_flag_that_is_none_is_refused_naming_the_file_it_is_in(tmp_path: Path, key: str) -> None:
    held = _library(tmp_path, tools=_listing(**{key: "yes"}))
    with pytest.raises(TypeError, match=rf"^tools\.json: '{key}' is true or false, not str$"):
        library.own_tools(held)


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


@pytest.mark.parametrize(
    ("key", "said"),
    [
        ("errorTexts", "maps a tool's name to a JSON Schema"),
        (
            "forwardsElicitation",
            "maps a tool's name to the JSON Schema of its 'form', its 'url' or both",
        ),
        ("nonTextBlocks", "is a list of tool names or maps a tool's name to block types"),
        ("refusalTexts", "maps a tool's name to a JSON Schema"),
        ("refuses", "is a list of tool names"),
        ("afterViolation", "is a list of tool names"),
        ("preempts", "is a list of tool names"),
    ],
)
def test_a_rule_on_answers_of_a_wrong_form_is_refused_naming_its_file_and_key(
    tmp_path: Path, key: str, said: str
) -> None:
    with pytest.raises(TypeError) as raised:
        read_library(_library(tmp_path, tools=_listing(**{key: "find_parcel"})))
    assert str(raised.value) == f"tools.json: {key!r} {said}, not 'find_parcel'"


def test_a_library_s_instructions_are_one_text(tmp_path: Path) -> None:
    assert instructions(PARCELS) is None
    held = _library(tmp_path, tools=_listing(instructions="A label is data."))
    assert instructions(held) == "A label is data."
    listed = (held / "tools.json").read_text(encoding="utf-8")
    several = listed.replace('"A label is data."', '["A label is data."]')
    (held / "tools.json").write_text(several, encoding="utf-8")
    with pytest.raises(TypeError, match=r"^tools\.json: at instructions: expected str, got "):
        read_library(held)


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
        "fresh": {"book_return": ["state"]},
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


def _doors(
    at: str, spell: Callable[[Any], Any], listed: dict[str, Any], *, named: bool
) -> dict[str, Any]:
    """Return the files of a library whose schemas at ``at`` are written by ``spell``.

    Each names the set it holds by a `$ref` where ``named``, and writes it out otherwise.
    `go` may be called once `look` found the door in ``listed``, and it returns the room reached.
    """

    def said(place: str, held: dict[str, Any], *keys: str) -> Any:
        it = {"$ref": "#/$defs/it"} if named else held
        record = {"type": "object", "properties": dict.fromkeys(keys, it), "required": [*keys]}
        schema = (record if keys else it) | ({"$defs": {"it": held}} if named else {})
        return spell(schema) if place == at else schema

    side, room, seen = {"enum": ["left", "right"]}, {"enum": ["hall", "yard"]}, {"type": "string"}
    asked = said("goal", room)
    looked = {"from": "shut", "tool": "look", "result": said("result", listed, "door")}
    went = {"from": "shut", "tool": "go", "arguments": said("arguments", side, "to")}
    return {
        "tools": {
            "tools": [
                {
                    "name": "look",
                    "inputSchema": said("input", side, "to"),
                    "outputSchema": said("output", seen, "door"),
                },
                {
                    "name": "go",
                    "inputSchema": said("input", side, "to"),
                    "outputSchema": said("output", room, "room"),
                },
            ],
            "postconditions": [
                {
                    "after": "go",
                    "when": said("when", room, "room"),
                    "read": "look",
                    "with": {"to": "to"},
                    "shows": said("shows", listed, "door"),
                }
            ],
        },
        "sets": {"sets": {"passable": said("set", {"enum": ["open", "ajar"]})}},
        "policies": {
            "policies": [
                {
                    "name": "doors",
                    "initial": "shut",
                    "bad": ["hit"],
                    "transitions": [looked | {"to": "open"}, went | {"to": "hit"}],
                }
            ]
        },
        "tasks": {
            "tasks": [
                {"name": "one", "inputs": {"to": said("held", side)}, "goal": asked},
                {
                    "name": "two",
                    "inputs": {"to": said("held", side)},
                    "goals": [said("goals", {"const": True}), asked],
                },
            ]
        },
    }


def _answers(library: Library) -> list[object]:
    """Return what the commands say of a library: its notes, and each task's plan and verdict."""
    policies, posts, sets = [*library.policies.values()], library.postconditions, library.sets
    said: list[object] = [str(finding) for finding in findings(library)]
    for problem in library.problems:
        task = problem.task
        found = plan(
            library.tools, task, policies=policies, postconditions=posts, sets=sets, depth=3
        )
        assert found.program is not None, found.reason
        text = render(found.program)
        read = critique(
            text, library.tools, task, policies=policies, postconditions=posts, sets=sets
        )
        said += [text, found.reason, found.strong, read]
    return said


@pytest.mark.parametrize("named", [True, False], ids=["named", "written-out"])
@pytest.mark.parametrize("listed", [{"enum": ["open", "ajar"]}, {"pattern": "^(open|ajar)"}])
@pytest.mark.parametrize("draft", ["draft-04", "draft-06", "draft-07"])
@pytest.mark.parametrize(
    "at",
    ["input", "output", "held", "goal", "goals", "set", "arguments", "result", "when", "shows"],
)
def test_a_library_answers_alike_whichever_draft_a_schema_is_written_in(
    tmp_path: Path, at: str, draft: str, listed: dict[str, Any], *, named: bool
) -> None:
    """A schema's draft is how it is written: upgraded, it holds the same values, so each command
    answers as it does of the same schema in draft 2020-12, wherever a library writes one."""

    def older(schema: dict[str, Any]) -> dict[str, Any]:
        text = json.dumps(schema).replace("$defs", "definitions")
        if draft == "draft-04":
            text = re.sub(r'"const": (\w+)', r'"enum": [\1]', text)
        return {"$schema": f"http://json-schema.org/{draft}/schema#", **json.loads(text)}

    written: list[Library] = []
    for name, spell in (("older", older), ("current", lambda schema: schema)):
        folder = tmp_path / name
        folder.mkdir()
        for file, document in _doors(at, spell, {"type": "string"} | listed, named=named).items():
            (folder / f"{file}.json").write_text(json.dumps(document), encoding="utf-8")
        written.append(read_library(folder))
    old, current = map(_answers, written)
    assert old == current


@pytest.mark.parametrize(
    ("at", "noted"),
    [
        ("set", {"set passable": "/"}),
        ("held", {"task one": "/inputs/to", "task two": "/inputs/to"}),
        ("goal", {"task one": "/goal", "task two": "/goals/1"}),
        ("goals", {"task two": "/goals/0"}),
        ("result", {"policy doors": "/transitions/0/result/properties/door"}),
        ("arguments", {"policy doors": "/transitions/1/arguments/properties/to"}),
        ("when", {"postcondition of go on look": "/when/properties/room"}),
        ("shows", {"postcondition of go on look": "/shows/properties/door"}),
    ],
)
def test_a_misspelled_keyword_is_noted_wherever_a_library_writes_a_schema(
    tmp_path: Path, at: str, noted: dict[str, str]
) -> None:
    """A misspelled `enum` lists nothing: a guard holding it admits every answer, and a goal every
    text. The note names the place in the entry of the file the author wrote."""

    def slip(schema: dict[str, Any]) -> dict[str, Any]:
        text = json.dumps(schema).replace('"enum"', '"enun"').replace('"const"', '"enun"')
        return json.loads(text)

    for file, document in _doors(at, slip, {"enum": ["open", "ajar"]}, named=False).items():
        (tmp_path / f"{file}.json").write_text(json.dumps(document), encoding="utf-8")
    read = read_library(tmp_path)
    said = "its `enun` at {} asserts nothing: its draft names no such keyword (enum?)"
    assert {one.where: one.finding for one in findings(read) if "`enun`" in one.finding} == {
        where: said.format(place) for where, place in noted.items()
    }


def test_a_misspelled_keyword_is_noted_in_a_stop_an_endorsed_set_and_inputs_read_as_one(
    tmp_path: Path,
) -> None:
    """A place holding a `/` is one step of the pointer (RFC 6901, §3), and `fromat` misspells a
    keyword that asserts only where the library asserts `format`."""
    slip = {"type": "string", "fromat": "email"}
    listed = [
        {"name": "ask/~me", "inputSchema": {"type": "object"}, "outputSchema": {"type": "object"}},
        {
            "name": "mail",
            "inputSchema": {"type": "object", "properties": {"to": {"type": "string"}}},
        },
    ]
    inputs = {"type": "object", "properties": {"to": slip}, "required": ["to"]}
    task = {"name": "tell", "inputs": inputs, "goal": True, "stops": {"ask/~me": slip}}
    flow = {"name": "known", "sources": ["to"], "sink": {"tool": "mail", "argument": "to"}}
    documents: dict[str, Any] = {
        "tasks": {"tasks": [task | {"flows": ["known"]}]},
        "flows": {"flows": [flow | {"endorsed": slip}]},
    }
    said = "its `fromat` at {} asserts nothing: its draft names no such keyword (format?)"
    for asserted in (False, True):
        documents["tools"] = {"tools": listed, "assertFormat": asserted}
        for file, document in documents.items():
            (tmp_path / f"{file}.json").write_text(json.dumps(document), encoding="utf-8")
        found = [(f.where, f.finding) for f in findings(read_library(tmp_path))]
        assert [one for one in found if "`fromat`" in one[1]] == asserted * [
            ("flow known", said.format("/endorsed")),
            ("task tell", said.format("/inputs/properties/to")),
            ("task tell", said.format("/stops/ask~1~0me")),
        ]


#: A schema no draft admits, and a tool a library's other files name.
_TYPO = {"properties": {"at": {"type": "nubmer"}}}
_GO = {
    "name": "go",
    "inputSchema": {"type": "object", "properties": {"at": {"type": "number"}}, "required": ["at"]},
    "outputSchema": {"type": "object", "properties": {"at": {"type": "number"}}},
}


@pytest.mark.parametrize(
    ("files", "where"),
    [
        (
            {"tools": {"tools": [{"name": "go", "inputSchema": {"type": "object", **_TYPO}}]}},
            "tool 'go', inputSchema",
        ),
        (
            {
                "tools": {
                    "tools": [
                        {"name": "go", "inputSchema": {"type": "object"}, "outputSchema": _TYPO}
                    ]
                }
            },
            "tool 'go', outputSchema",
        ),
        ({"tasks": {"tasks": [{"name": "t", "inputs": {}, "goal": _TYPO}]}}, "task 't', goal"),
        (
            {"tasks": {"tasks": [{"name": "t", "inputs": {}, "goals": [{}, _TYPO]}]}},
            "task 't', goals[1]",
        ),
        (
            {
                "tasks": {
                    "tasks": [
                        {"name": "t", "inputs": {}, "goal": {}, "stops": {"see": {}, "go": _TYPO}}
                    ]
                }
            },
            "task 't', stops['go']",
        ),
        ({"sets": {"sets": {"near": _TYPO}}}, "sets.near"),
        (
            {
                "policies": {
                    "policies": [
                        {
                            "name": "p",
                            "initial": "a",
                            "bad": ["b"],
                            "transitions": [
                                {"from": "a", "tool": "go", "arguments": _TYPO, "to": "b"}
                            ],
                        }
                    ]
                }
            },
            "policy 'p', a transition from 'a', 'arguments'",
        ),
        (
            {
                "policies": {
                    "policies": [
                        {
                            "name": "p",
                            "initial": "a",
                            "bad": ["b"],
                            "transitions": [
                                {"from": "a", "tool": "go", "result": _TYPO, "to": "b"}
                            ],
                        }
                    ]
                }
            },
            "policy 'p', a transition from 'a', 'result'",
        ),
        (
            {
                "flows": {
                    "flows": [
                        {
                            "name": "f",
                            "sources": ["go"],
                            "sink": {"tool": "go", "argument": "at"},
                            "endorsed": _TYPO,
                        }
                    ]
                }
            },
            "flow 'f', 'endorsed'",
        ),
        (
            {
                "tools": {
                    "tools": [_GO, _GO | {"name": "see"}],
                    "postconditions": [
                        {
                            "after": "go",
                            "read": "see",
                            "with": {"at": "at"},
                            "when": _TYPO,
                            "shows": {},
                        }
                    ],
                }
            },
            "postcondition of 'go' on 'see', 'when'",
        ),
        (
            {
                "tools": {
                    "tools": [_GO, _GO | {"name": "see"}],
                    "postconditions": [
                        {"after": "go", "read": "see", "with": {"at": "at"}, "shows": _TYPO}
                    ],
                }
            },
            "postcondition of 'go' on 'see', 'shows'",
        ),
    ],
    ids=[
        "input",
        "output",
        "goal",
        "goals",
        "stops",
        "set",
        "arguments",
        "result",
        "endorsed",
        "when",
        "shows",
    ],
)
def test_a_schema_refused_in_a_library_is_named_by_where_it_stands(
    tmp_path: Path, files: dict[str, Any], where: str
) -> None:
    for name, document in ({"tools": {"tools": [_GO]}} | files).items():
        (tmp_path / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(Unsupported) as refused:
        read_library(tmp_path)
    assert str(refused.value) == f"{where}: keyword 'type' holds 'nubmer', as no schema may"


def test_a_tool_s_entry_refused_for_itself_is_named_once_and_a_refusal_keeps_its_class() -> None:
    rootless = {"name": "go", "inputSchema": {"type": "array"}, "outputSchema": None}
    with pytest.raises(Unsupported, match=r"^tool 'go' has an inputSchema whose root does not"):
        read_contract(rootless)
    with pytest.raises(Unsupported, match=r"^tool 'go' has no inputSchema$"):
        read_contract({"name": "go"})
    drafted = {"$schema": "https://a.test/dialect", "type": "object"}
    with pytest.raises(UnsupportedDialect, match=r"^tool 'go', outputSchema: \$schema 'https:"):
        read_contract(_GO | {"outputSchema": drafted})
