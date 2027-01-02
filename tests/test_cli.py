from __future__ import annotations

import asyncio
import json
import math
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import asking_server
import pytest
from mcp import Client, MCPError, StdioServerParameters, types
from mcp.server.lowlevel import Server

from valgebra_planning import _sessions, cli, meaning, proxy, servers, vacuity
from valgebra_planning import run as run_module
from valgebra_planning.cli import _text, main
from valgebra_planning.library import (
    after_violation,
    digest,
    error_texts,
    forwards_elicitation,
    non_text_blocks,
    preempts,
    read_library,
    refusal_texts,
    settles,
)
from valgebra_planning.servers import connect
from valgebra_planning.vacuity import Finding

BOOKINGS = str(Path(__file__).parent.parent / "examples" / "bookings")
PARCELS = str(Path(__file__).parent.parent / "examples" / "parcels")
NAIVE = """\
c1 = find_parcel(tracking=tracking)
c2 = book_return(parcel_id=c1.parcel.parcel_id, state=c1.parcel.state, weight_g=c1.parcel.weight_g)
return c2.label_id
"""


def test_plan_prints_every_task_and_its_links(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", PARCELS, "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 8
    assert all(row["program"] is not None for row in rows)
    assert all(link["verdict"] == "proven" for row in rows for link in row["links"])
    weak = next(row for row in rows if row["task"] == "return a parcel")
    assert weak["strong"] is False
    assert weak["uncovered"][0]["examples"] == ["in_transit", "lost", "returned"]


def test_plan_reads_one_task_by_name_as_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", PARCELS, "--task", "customs for a parcel"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("## customs for a parcel\n")
    assert "weak; 3 of 3 links proven" in out


def test_an_unknown_task_exits_2(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["plan", PARCELS, "--task", "no such task"]) == 2
    assert "no task named 'no such task'" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("name", "document", "said"),
    [
        ("tools", {"tools": {}}, "tools.json: at tools: expected list, got {} [list_type]"),
        (
            "tasks",
            {"tasks": [{"name": "t", "inputs": {}}]},
            "task 't' names a `goal` or its `goals` in order, one of the two",
        ),
        (
            "tasks",
            {"tasks": [{"name": "t", "inputs": {}, "goal": {}, "flows": ["nowhere"]}]},
            "task 't' names 'nowhere', which flows.json lacks",
        ),
        ("flows", {"flows": ["x"]}, "flows.json: at flows[0]: expected dict, got 'x' [dict_type]"),
    ],
    ids=["tools-an-object", "a-task-with-no-goal", "a-flow-it-lacks", "a-flow-a-text"],
)
@pytest.mark.parametrize("command", ["plan", "check", "stubs"])
def test_a_library_of_another_shape_exits_2_naming_where_it_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    command: str,
    name: str,
    document: Any,
    said: str,
) -> None:
    library = Path(_library(tmp_path))
    (library / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    assert main([command, str(library)]) == 2
    assert capsys.readouterr().err == f"{library}: {said}\n"


@pytest.mark.parametrize(
    "argv",
    [
        ["plan"],
        ["plan", "--server", "unused"],
        ["critique", "--task", "t", "program.py"],
        ["check"],
        ["stubs"],
        ["run", "--task", "t", "--inputs", "{}", "--server", "unused"],
    ],
    ids=["plan", "plan-server", "critique", "check", "stubs", "run"],
)
def test_a_path_that_is_no_library_exits_2_naming_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    library = tmp_path / "parcel"
    command, *rest = argv
    assert main([command, str(library), *rest]) == 2
    said = capsys.readouterr()
    assert said.out == ""
    assert said.err.startswith(f"{library}: tools.json: ")


@pytest.mark.parametrize("lacking", ["policies.json", "flows.json", "tools.json"])
def test_the_proxy_serves_no_call_over_a_library_lacking_a_file_it_holds_calls_to(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    lacking: str,
) -> None:
    served: list[dict[str, Any]] = []

    async def serving(_: Client, **rules: Any) -> None:
        served.append(rules)

    monkeypatch.setattr(proxy, "serve", serving)
    library = Path(_library(tmp_path))
    held = library / lacking
    moved = held.rename(library / f"moved-{lacking}")
    assert main(["proxy", "--server", SERVER, "--library", str(library)]) == 2
    assert capsys.readouterr().err.startswith(f"{library}: {lacking}: ")
    assert served == []
    moved.rename(held)
    assert main(["proxy", "--server", SERVER, "--library", str(library)]) == 0
    [rules] = served
    assert rules["policies"]
    assert rules["flows"]


def test_a_library_holding_a_key_no_reader_reads_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for name in ("tools.json", "tasks.json"):
        (tmp_path / name).write_text(
            (Path(PARCELS) / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    task = {"name": "t", "inputs": {}, "goal": {}, "dept": 9}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    assert main(["plan", str(tmp_path)]) == 2
    assert "task 't': 'dept' is no key it reads" in capsys.readouterr().err


def test_a_planned_program_calls_a_tool_an_unread_input_s_name_spells_off_the_tools_module(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The input `a_b` is held by its name though the program reads `q` alone, so `a.b` is
    # called off the module, where its alias would call the input.
    tool = {
        "name": "a.b",
        "inputSchema": {
            "type": "object",
            "properties": {"c": {"type": "integer"}},
            "required": ["c"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"o": {"type": "string", "pattern": "^lbl_[0-9]+$"}},
            "required": ["o"],
        },
    }
    task = {
        "name": "label",
        "inputs": {"a_b": {"type": "string"}, "q": {"type": "integer"}},
        "goal": {"type": "string", "pattern": "^lbl_[0-9]+$"},
    }
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [tool]}), encoding="utf-8")
    assert main(["plan", str(tmp_path), "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["program"] == "c1 = tools.a_b(c=q)\nreturn c1.o"


def test_a_library_s_refusing_tools_are_planned_with_their_error_block(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tool = {
        "name": "get_params",
        "annotations": {"readOnlyHint": True},
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"params": {"type": "array", "items": {"type": "number"}}},
            "required": ["params"],
        },
    }
    task = {
        "name": "params",
        "inputs": {"run_id": {"type": "string"}},
        "goal": {"type": "array", "items": {"type": "number"}},
    }
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    listed = {"tools": [tool], "refuses": ["get_params"]}
    (tmp_path / "tools.json").write_text(json.dumps(listed), encoding="utf-8")
    assert main(["plan", str(tmp_path), "--json"]) in (0, 1)
    [row] = json.loads(capsys.readouterr().out)
    assert row["strong"] is False
    assert "except ToolError:" in row["program"]
    listed["refuses"] = ["get_parms"]
    (tmp_path / "tools.json").write_text(json.dumps(listed), encoding="utf-8")
    assert main(["plan", str(tmp_path)]) == 2
    assert "'refuses' names no tool: 'get_parms'" in capsys.readouterr().err


def test_plan_takes_a_depth_and_says_why_no_program_was_found(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["plan", PARCELS, "--task", "settle a parcel", "--depth", "1"]) == 1
    assert (
        "no program the search writes within the bound of 1 calls and tests, which cut"
        in capsys.readouterr().out
    )
    assert main(["plan", PARCELS, "--task", "settle a parcel"]) == 0


def test_plan_takes_the_states_a_search_expands_and_says_they_were_spent(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["plan", PARCELS, "--task", "settle a parcel", "--expand", "1"]) == 1
    assert "no program found in the 1 states the search may expand" in capsys.readouterr().out
    assert main(["plan", PARCELS, "--task", "settle a parcel", "--expand", "20000"]) == 0
    with pytest.raises(SystemExit) as stopped:
        main(["plan", PARCELS, "--expand", "0"])
    assert stopped.value.code == 2
    refused = "--expand is a positive integer, the states a search expands, not 0\n"
    assert f"valgebra-planning plan: error: {refused}" in capsys.readouterr().err


@pytest.mark.parametrize("depth", ["0", "-1"])
@pytest.mark.parametrize(
    "command",
    [
        ["plan", PARCELS],
        ["run", PARCELS, "--task", "settle a parcel", "--inputs", "{}", "--server", "unused"],
    ],
)
def test_a_depth_below_one_is_refused_as_a_task_s_is(
    command: list[str], depth: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main([*command, "--depth", depth])
    assert stopped.value.code == 2
    refused = f"valgebra-planning {command[0]}: error: --depth is a positive integer, as a task's"
    assert f"{refused} 'depth' is, not {depth}\n" in capsys.readouterr().err


def test_critique_refuses_the_naive_chain_and_accepts_the_planned_program(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    naive = tmp_path / "naive.py"
    naive.write_text(NAIVE, encoding="utf-8")
    assert main(["critique", PARCELS, "--task", "return a parcel", str(naive)]) == 1
    out = capsys.readouterr().out
    assert "refuted: c1.parcel.state <= book_return.state" in out
    assert main(["plan", PARCELS, "--task", "notify a parcel's contact", "--json"]) == 0
    planned = tmp_path / "planned.py"
    planned.write_text(json.loads(capsys.readouterr().out)[0]["program"], encoding="utf-8")
    assert main(["critique", PARCELS, "--task", "notify a parcel's contact", str(planned)]) == 0
    accepted = capsys.readouterr().out
    assert accepted.endswith("accepted\n")
    # An editor may save the same text behind a byte order mark, which Python skips.
    planned.write_text(planned.read_text(encoding="utf-8"), encoding="utf-8-sig")
    assert main(["critique", PARCELS, "--task", "notify a parcel's contact", str(planned)]) == 0
    assert capsys.readouterr().out == accepted


def test_a_program_the_reader_refuses_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("import os\n", encoding="utf-8")
    assert main(["critique", PARCELS, "--task", "return a parcel", str(bad)]) == 2
    assert str(bad) in capsys.readouterr().err


def test_a_program_python_cannot_parse_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    bad = tmp_path / "bad.py"
    bad.write_text("c1 = find_parcel(\nreturn c1\n", encoding="utf-8")
    assert main(["critique", PARCELS, "--task", "return a parcel", str(bad)]) == 2
    assert "line 1: '(' was never closed" in capsys.readouterr().err


def test_critique_says_a_file_of_no_statement_is_empty(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty.py"
    empty.touch()
    assert main(["critique", PARCELS, "--task", "return a parcel", str(empty)]) == 2
    told = f"{empty}: the program is empty: it ends in a `return` or a `stop`\n"
    assert capsys.readouterr().err == told


# `--server` is split as a POSIX shell splits it, so the interpreter's path is quoted.
SERVER = shlex.join([sys.executable, str(Path(__file__).parent / "parcel_server.py")])


def _command(*argv: str) -> subprocess.CompletedProcess[str]:
    """Run the command line in a process of its own, as a user does, its server a child of it."""
    entry = "from valgebra_planning.cli import main; raise SystemExit(main())"
    return subprocess.run(  # noqa: S603 - this interpreter, this package
        [sys.executable, "-c", entry, *argv],
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )


def test_a_command_asking_no_server_imports_nothing_a_session_needs() -> None:
    entry = """\
import sys
from valgebra_planning.cli import main
status = main(sys.argv[1:])
print(status, [name for name in ("asyncio", "mcp") if name in sys.modules], file=sys.stderr)"""
    ran = subprocess.run(  # noqa: S603 - this interpreter, this package
        [sys.executable, "-c", entry, "plan", PARCELS, "--task", "customs for a parcel"],
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    assert ran.stderr.splitlines()[-1:] == ["0 []"]


@pytest.mark.parametrize(
    ("argv", "unread"),
    [
        (["check", PARCELS], ["cells", "critic", "planner", "privilege", "run", "verify"]),
        (["plan", PARCELS], ["critic", "meaning", "privilege", "run", "vacuity"]),
        (["--help"], ["critic", "meaning", "planner", "privilege", "run", "vacuity", "verify"]),
        (["check", BOOKINGS], ["mining"]),
    ],
    ids=["check", "plan", "help", "check, no call observed"],
)
def test_a_command_imports_no_module_another_alone_reads(
    argv: list[str], unread: list[str]
) -> None:
    entry = """\
import sys
from valgebra_planning import cli
try:
    cli.main(sys.argv[2:])
except SystemExit:
    pass
print(*[n for n in sys.argv[1].split() if f"valgebra_planning.{n}" in sys.modules], "read",
      file=sys.stderr)"""
    ran = subprocess.run(  # noqa: S603 - this interpreter, this package
        [sys.executable, "-c", entry, " ".join(unread), *argv],
        capture_output=True,
        text=True,
        encoding="locale",
        check=False,
    )
    assert ran.stderr.splitlines()[-1:] == ["read"]


@pytest.mark.parametrize("module", ["run", "servers"])
def test_a_module_that_runs_a_program_imports_no_verifier(module: str) -> None:
    entry = (
        f"import sys, valgebra_planning.{module}; print('valgebra_planning.verify' in sys.modules)"
    )
    ran = subprocess.run(  # noqa: S603 - this interpreter, this package
        [sys.executable, "-c", entry], capture_output=True, text=True, encoding="locale", check=True
    )
    assert ran.stdout.split() == ["False"]


def test_run_plans_and_runs_a_task_against_a_live_server() -> None:
    inputs = '{"tracking": "AB123456789IT"}'
    argv = ["run", PARCELS, "--task", "settle a parcel", "--inputs", inputs, "--server", SERVER]
    ran = _command(*argv, "--json")
    assert ran.returncode == 0, ran.stderr
    row = json.loads(ran.stdout)
    assert row["strong"] is True
    assert row["refused"] is None
    assert row["broken"] == []
    assert row["value"].startswith("lbl_")


def test_run_prints_an_error_s_text_inside_its_set(tmp_path: Path) -> None:
    # The parcel lost, the lookup's error ends the run: its text is printed where the library
    # lists it for the tool, and a fixed account of the error otherwise.
    shutil.copytree(PARCELS, tmp_path, dirs_exist_ok=True)
    listing = json.loads((Path(PARCELS) / "tools.json").read_text(encoding="utf-8"))
    lost = shlex.join([sys.executable, str(Path(__file__).parent / "parcel_server.py"), "--lost"])
    inputs = '{"tracking": "AB123456789IT"}'
    for texts, printed in (({"find_parcel": {"pattern": "^no parcel "}}, True), ({}, False)):
        (tmp_path / "tools.json").write_text(
            json.dumps({**listing, "errorTexts": texts}), encoding="utf-8"
        )
        argv = ["run", str(tmp_path), "--task", "return a parcel", "--inputs", inputs]
        ran = _command(*argv, "--server", lost)
        assert ran.returncode == 1, ran.stderr
        assert ("its error: no parcel AB123456789IT" in ran.stdout) is printed
        assert ("no parcel" in ran.stdout) is printed


def test_plan_reads_the_tools_of_a_live_server(capsys: pytest.CaptureFixture[str]) -> None:
    live = _command("plan", PARCELS, "--task", "return a parcel", "--server", SERVER, "--json")
    assert live.returncode == 0, live.stderr
    assert main(["plan", PARCELS, "--task", "return a parcel", "--json"]) == 0
    assert json.loads(live.stdout) == json.loads(capsys.readouterr().out)


#: What `check` says of the parcels' results, each a record open to a key its schema does not name.
_PARCELS_OPEN = (
    meaning._WHOLE.format(
        "approve_freight, book_freight_return, book_return, close_case, customs_form, find_parcel, "
        "notify, open_claim, redirect and verify_contact"
    ),
    meaning._INSIDE.format("find_parcel.parcel"),
)


def test_check_finds_no_vacuous_specification_in_the_parcels(
    capsys: pytest.CaptureFixture[str],
) -> None:
    # The freight approval is read for every parcel at once: a note, which exits 0.
    assert main(["check", PARCELS]) == 0
    assert capsys.readouterr().out == (
        "no specification holds vacuously\n"
        f"note: tools.json: {_PARCELS_OPEN[0]}\n"
        f"note: tools.json: {_PARCELS_OPEN[1]}\n"
        "note: policy freight approved first: approve_freight and book_freight_return take "
        "parcel_id, and it names no `per`: a call on one parcel_id steps it for a call on any "
        "other\n"
    )


def test_check_notes_a_contract_wider_than_its_keywords_and_exits_on_vacuity_alone(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = tmp_path / "library"
    shutil.copytree(PARCELS, library)
    listing = json.loads((library / "tools.json").read_text(encoding="utf-8"))
    for tool in listing["tools"]:
        if tool["name"] == "book_return":
            tool["inputSchema"]["properties"]["weight_g"].pop("maximum")
    (library / "tools.json").write_text(json.dumps(listing), encoding="utf-8")
    unsliced = (
        "approve_freight and book_freight_return take parcel_id, and it names no `per`: a call "
        "on one parcel_id steps it for a call on any other"
    )
    assert main(["check", str(library)]) == 0
    assert capsys.readouterr().out == (
        "no specification holds vacuously\n"
        "note: tool book_return: book_return.weight_g has no upper bound\n"
        f"note: tools.json: {_PARCELS_OPEN[0]}\n"
        f"note: tools.json: {_PARCELS_OPEN[1]}\n"
        f"note: policy freight approved first: {unsliced}\n"
    )
    assert main(["check", str(library), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {
            "where": "tool book_return",
            "finding": "book_return.weight_g has no upper bound",
            "certainty": "proven",
            "kind": "wide",
        },
        *(
            {"where": "tools.json", "finding": said, "certainty": "proven", "kind": "wide"}
            for said in _PARCELS_OPEN
        ),
        {
            "where": "policy freight approved first",
            "finding": unsliced,
            "certainty": "proven",
            "kind": "wide",
        },
    ]


def test_privileges_exits_1_on_an_expansion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps({"send": [[1, 0, {"to": {"const": "ann"}}, 0]]}), encoding="utf-8")
    new.write_text(json.dumps({"send": [[1, 0, {}, 0]]}), encoding="utf-8")
    assert main(["privileges", str(new), str(old)]) == 0
    assert capsys.readouterr().out == "send: narrowing\n"
    assert main(["privileges", str(old), str(new)]) == 1
    assert capsys.readouterr().out.startswith("send: expansion, allowing ")


def test_stubs_prints_python_a_model_writes_against(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["stubs", PARCELS]) == 0
    out = capsys.readouterr().out
    assert "def find_parcel(*, tracking: str) -> dict[str, Any]:" in out
    # Each rule a program is held to is told before the tools.
    assert "freight approved first" in out
    assert "notices go to verified addresses" in out


def test_a_live_server_s_results_are_read_closed_where_the_library_says_so(tmp_path: Path) -> None:
    for name in ("tools.json", "tasks.json", "policies.json", "flows.json", "observed.json"):
        (tmp_path / name).write_text(
            (Path(PARCELS) / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    listing = json.loads((tmp_path / "tools.json").read_text(encoding="utf-8"))
    (tmp_path / "tools.json").write_text(
        json.dumps({**listing, "closedResults": True}), encoding="utf-8"
    )
    live = _command(
        "plan", str(tmp_path), "--task", "return a parcel", "--server", SERVER, "--json"
    )
    assert live.returncode == 0, live.stderr
    assert "from the output of find_parcel read closed" in live.stdout
    inputs = '{"tracking": "AB123456789IT"}'
    argv = ["run", str(tmp_path), "--task", "settle a parcel", "--inputs", inputs]
    ran = _command(*argv, "--server", SERVER, "--json")
    assert ran.returncode == 0, ran.stderr
    assert json.loads(ran.stdout)["refused"] is None


@pytest.mark.parametrize("closing", [False, True], ids=["as-declared", "read-closed"])
def test_the_proxy_reads_its_server_s_tools_as_its_library_does(
    tmp_path: Path, *, closing: bool
) -> None:
    listing = json.loads((Path(PARCELS) / "tools.json").read_text(encoding="utf-8"))
    (tmp_path / "tools.json").write_text(
        json.dumps({**listing, "closedResults": closing}), encoding="utf-8"
    )
    (tmp_path / "policies.json").write_text('{"policies": []}', encoding="utf-8")
    (tmp_path / "flows.json").write_text('{"flows": []}', encoding="utf-8")
    noting = shlex.join([sys.executable, str(Path(__file__).parent / "parcel_server.py"), "--note"])
    entry = "from valgebra_planning.cli import main; raise SystemExit(main())"
    command = [sys.executable, "-c", entry, "proxy", "--server", noting, "--library", str(tmp_path)]

    async def called() -> Any:
        async with connect(shlex.join(command)) as client:
            return await client.call_tool("find_parcel", {"tracking": "AB123456789IT"})

    result = asyncio.run(called())
    assert result.is_error is closing


@pytest.mark.parametrize(
    "named", ["stop", [1], {"stop": True}], ids=["a-name", "a-number", "a-map"]
)
def test_a_library_names_the_tools_called_after_a_violation_in_a_list(
    tmp_path: Path, named: object
) -> None:
    readers = (("afterViolation", after_violation), ("preempts", preempts))
    for key, reader in readers:
        (tmp_path / "tools.json").write_text(
            json.dumps({"tools": [], key: named}), encoding="utf-8"
        )
        with pytest.raises(TypeError, match=f"'{key}' is a list of tool names"):
            reader(tmp_path)
        (tmp_path / "tools.json").write_text(
            json.dumps({"tools": [], key: ["stop"]}), encoding="utf-8"
        )
        assert reader(tmp_path) == {"stop"}


@pytest.mark.parametrize(
    "named",
    ["stop", ["stop"], {"stop": "walk"}, {"stop": [1]}, {"stop": {"walk": "arm"}}],
    ids=repr,
)
def test_a_library_maps_each_tool_to_the_tools_whose_lost_calls_it_ends(
    tmp_path: Path, named: object
) -> None:
    def read(value: object) -> dict[str, dict[str, frozenset[str]]]:
        text = json.dumps({"tools": [], "settles": value})
        (tmp_path / "tools.json").write_text(text, encoding="utf-8")
        return settles(tmp_path)

    says = (
        "tools.json: 'settles' maps a tool's name to a list of tool names, or to an object of each"
        f" one's arguments the two agree on, not {named!r}"
    )
    with pytest.raises(TypeError, match=f"^{re.escape(says)}$"):
        read(named)
    assert read({"stop": ["walk"]}) == {"stop": {"walk": set()}}
    arms = {"stop": {"walk": [], "move": ["arm", "speed"]}}
    assert read(arms) == {"stop": {"walk": set(), "move": {"arm", "speed"}}}
    (tmp_path / "tools.json").write_text('{"tools": []}', encoding="utf-8")
    assert settles(tmp_path) == {}


def test_a_library_naming_a_read_as_what_ends_a_call_is_refused(tmp_path: Path) -> None:
    library = _library(tmp_path, settles={"close_case": ["open_claims"]})
    with pytest.raises(ValueError, match=r"^settles: 'open_claims' is no tool listed$"):
        read_library(Path(library))


def test_a_library_names_the_block_types_each_tool_passes(tmp_path: Path) -> None:
    # A tool listed by name passes media; one mapped passes the types named, a resource's only
    # where named.
    def read(named: object) -> Any:
        listing = json.dumps({"tools": [], "nonTextBlocks": named})
        (tmp_path / "tools.json").write_text(listing, encoding="utf-8")
        return non_text_blocks(tmp_path)

    assert read(["camera"]) == {"camera": {"image", "audio"}}
    assert read({"camera": ["image", "resource"]}) == {"camera": {"image", "resource"}}
    with pytest.raises(ValueError, match="names 'video' for camera, no block type"):
        read({"camera": ["video"]})
    for named in ("camera", [1], {"camera": True}):
        with pytest.raises(TypeError, match="'nonTextBlocks' is a list of tool names or maps"):
            read(named)


@pytest.mark.parametrize(
    "named", ["not approved", {"approve_freight": 1}], ids=["a-text", "a-number"]
)
def test_a_library_maps_a_tool_to_the_set_its_error_text_lies_in(
    tmp_path: Path, named: object
) -> None:
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": [], "errorTexts": named}), encoding="utf-8"
    )
    with pytest.raises(TypeError, match="'errorTexts' maps a tool's name to a JSON Schema"):
        error_texts(tmp_path)
    failures = {"approve_freight": {"enum": ["not approved"]}}
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": [], "errorTexts": failures}), encoding="utf-8"
    )
    assert error_texts(tmp_path) == failures


@pytest.mark.parametrize("named", [False, True], ids=["unnamed", "named"])
def test_the_proxy_calls_the_tools_its_library_names_after_a_violation(
    tmp_path: Path, *, named: bool
) -> None:
    for name in ("tasks.json", "flows.json", "observed.json"):
        (tmp_path / name).write_text(
            (Path(PARCELS) / name).read_text(encoding="utf-8"), encoding="utf-8"
        )
    listing = json.loads((Path(PARCELS) / "tools.json").read_text(encoding="utf-8"))
    after = {"afterViolation": ["find_parcel"]} if named else {}
    (tmp_path / "tools.json").write_text(json.dumps(listing | after), encoding="utf-8")
    policies = json.loads((Path(PARCELS) / "policies.json").read_text(encoding="utf-8"))
    granted = {
        "name": "no approval granted",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {"from": "start", "tool": "approve_freight", "result": True, "to": "violated"}
        ],
    }
    policies["policies"].append(granted)
    (tmp_path / "policies.json").write_text(json.dumps(policies), encoding="utf-8")
    entry = "from valgebra_planning.cli import main; raise SystemExit(main())"
    command = [sys.executable, "-c", entry, "proxy", "--server", SERVER, "--library", str(tmp_path)]

    async def called() -> Any:
        async with connect(shlex.join(command)) as client:
            approved = await client.call_tool("approve_freight", {"parcel_id": "pcl_1"})
            found = await client.call_tool("find_parcel", {"tracking": "AB123456789IT"})
            return approved, found

    approved, found = asyncio.run(called())
    assert approved.is_error
    assert found.is_error is not named


@pytest.mark.parametrize("forwards", [True, False], ids=["a-tool-named", "none"])
def test_the_proxy_s_client_declares_elicitation_only_for_a_library_forwarding_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, forwards: bool
) -> None:
    named = {"open_claim": {"form": asking_server.YES}} if forwards else {}
    library = _library(tmp_path, forwardsElicitation=named)
    made: list[Any] = []

    def connected(server: str, **rules: Any) -> Any:
        made.append((server, rules))
        raise ConnectionRefusedError

    monkeypatch.setattr(servers, "connect", connected)
    assert main(["proxy", "--server", "robot", "--library", library, "--timeout", "2"]) == 2
    ((server, rules),) = made
    assert callable(rules.pop("ended"))
    assert (server, rules) == (
        "robot",
        {"read_timeout_seconds": 2.0, "forwards_elicitation": forwards},
    )


@pytest.mark.parametrize(
    "command",
    [
        ["plan", PARCELS],
        ["check", PARCELS],
        ["stubs", PARCELS],
        ["critique", PARCELS, "--task", "x", "program.py"],
        ["run", PARCELS, "--task", "x", "--inputs", "{}"],
        ["proxy"],
    ],
    ids=lambda command: command[0],
)
def test_each_command_reaches_its_server_with_the_variables_and_the_token_named(
    command: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    made: list[Any] = []

    def connected(_: str, **reached: Any) -> Any:
        made.append({name: reached[name] for name in ("env", "auth") if name in reached})
        raise ConnectionRefusedError

    monkeypatch.setattr(servers, "connect", connected)
    monkeypatch.setenv("ROBOT_DOMAIN", "42")
    monkeypatch.setenv("ROBOT_TOKEN", "secret")
    monkeypatch.setattr("mcp.client.oauth.BearerAuth", lambda token: f"auth of {token}")
    command_of = ["--server-env", "ROBOT_DOMAIN", "--server-env", "MODE=a=b", "--server-env", "E="]
    for asked in (
        ["--server", "robot", *command_of],
        ["--server", "https://robot.example/mcp", "--server-token-env", "ROBOT_TOKEN"],
        ["--server", "robot"],
    ):
        assert main([*command, *asked]) == 2
    assert made == [
        {"env": {"ROBOT_DOMAIN": "42", "MODE": "a=b", "E": ""}},
        {"auth": "auth of secret"},
        {},
    ]


FOR_WHICH = "error: --server-env is for a --server command, and --server-token-env for its URL\n"


@pytest.mark.parametrize(
    ("argv", "said"),
    [
        (["--server", "robot", "--server-env", "UNSET"], "--server-env names a variable this "),
        (["--server", "robot", "--server-env", "=x"], "--server-env names a variable this "),
        (["--server", "http://r/", "--server-token-env", "UNSET"], "--server-token-env names a "),
        (["--server", "https://r/", "--server-token-env", "EMPTY"], "--server-token-env names a "),
        (["--server", "http://r/", "--server-token-env", "T=x"], "--server-token-env names a "),
        (["--server", "http://r/", "--server-env", "HELD"], FOR_WHICH),
        (["--server", "robot", "--server-token-env", "HELD"], FOR_WHICH),
        (["--server-env", "HELD"], FOR_WHICH),
    ],
)
def test_a_variable_not_held_or_not_read_is_refused_before_a_server_is_asked(
    argv: list[str],
    said: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A server left without its variable joins the robot its default names, and tells no one."""
    monkeypatch.setenv("HELD", "x")
    monkeypatch.setenv("EMPTY", "")
    monkeypatch.delenv("UNSET", raising=False)
    monkeypatch.setattr(servers, "connect", lambda *_, **__: pytest.fail("asked"))
    for command in (["check", PARCELS], ["proxy"])[: 1 + ("--server" in argv)]:
        with pytest.raises(SystemExit) as stopped:
            main([*command, *argv])
        assert stopped.value.code == 2
        assert said in capsys.readouterr().err


def test_a_command_waits_for_its_server_as_long_as_it_is_told(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waited: list[float | None] = []

    def served(server: str, seconds: float | None, *_: Any) -> Any:
        waited.append(seconds)
        raise ConnectionRefusedError(server)

    monkeypatch.setattr(cli, "_served", served)
    assert main(["check", PARCELS, "--server", "robot", "--timeout", "7"]) == 2
    assert waited == [7]


@pytest.mark.parametrize("option", ["--timeout", "--max-timeout"])
@pytest.mark.parametrize("seconds", ["0", "-1", "nan", "inf", "soon"])
def test_a_wait_of_no_length_is_refused(
    option: str, seconds: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["proxy", "--server", "robot", f"{option}={seconds}"])
    assert stopped.value.code == 2
    said = f"argument {option}: a positive number of seconds, not {seconds}"
    assert said in capsys.readouterr().err


@pytest.mark.parametrize("declares", [True, False], ids=["a-client-asking", "a-client-alone"])
def test_the_proxy_asks_a_person_through_the_agent_s_client_where_it_declares_it(
    tmp_path: Path, *, declares: bool
) -> None:
    """The robot asks only a client declaring it, and the proxy's call declares the agent's."""
    forwarded = {"confirm": {"form": asking_server.YES}}
    listing = {"tools": asking_server.LISTING, "forwardsElicitation": forwarded}
    (tmp_path / "tools.json").write_text(json.dumps(listing), encoding="utf-8")
    yes_first = {
        "name": "a walk follows a yes",
        "initial": "unasked",
        "bad": ["violated"],
        "transitions": [
            {
                "from": "unasked",
                "tool": "confirm",
                "result": {"properties": {"yes": {"const": True}}},
                "to": "granted",
            },
            {"from": "unasked", "tool": "walk", "to": "violated"},
        ],
    }
    (tmp_path / "policies.json").write_text(json.dumps({"policies": [yes_first]}), "utf-8")
    (tmp_path / "flows.json").write_text('{"flows": []}', encoding="utf-8")
    robot = shlex.join([sys.executable, asking_server.__file__])
    entry = "from valgebra_planning.cli import main; raise SystemExit(main())"
    command = ["-c", entry, "proxy", "--server", robot, "--library", str(tmp_path)]

    async def answering(context: Any, params: Any) -> types.ElicitResult:
        assert context is not None
        assert params.message.endswith("through confirm: May the robot walk?")
        return types.ElicitResult(action="accept", content={"yes": True})

    async def called() -> tuple[Any, Any]:
        front = StdioServerParameters(command=sys.executable, args=command)
        async with Client(front, elicitation_callback=answering if declares else None) as client:
            try:
                asked: Any = (await client.call_tool("confirm", {})).structured_content
            except MCPError as error:
                asked = error.error.data
            return asked, (await client.call_tool("walk", {})).is_error

    lacks = {"requiredCapabilities": {"elicitation": {"form": {}}}}
    assert asyncio.run(called()) == (({"yes": True}, False) if declares else (lacks, True))


@pytest.mark.parametrize("spelling", [False, True], ids=["as-published", "spelled-out"])
def test_the_proxy_lists_its_server_s_tools_spelled_out_on_request(*, spelling: bool) -> None:
    entry = "from valgebra_planning.cli import main; raise SystemExit(main())"
    argv = ["proxy", "--server", SERVER, *(["--spell-out"] if spelling else [])]

    async def listed() -> Any:
        async with connect(shlex.join([sys.executable, "-c", entry, *argv])) as client:
            return {tool.name: tool for tool in (await client.list_tools()).tools}

    state = asyncio.run(listed())["open_claim"].input_schema["properties"]["state"]
    assert ("enum" in state) is spelling


def test_a_library_names_a_refusal_text_only_for_a_tool_it_lists_refusing(tmp_path: Path) -> None:
    texts = {"get_params": {"const": "no refund"}}
    tools = tmp_path / "tools.json"
    tools.write_text(json.dumps({"tools": [], "refusalTexts": texts}), encoding="utf-8")
    with pytest.raises(ValueError, match="names a tool 'refuses' does not: \\['get_params'\\]"):
        refusal_texts(tmp_path)
    listed = {"tools": [], "refuses": ["get_params"], "refusalTexts": texts}
    tools.write_text(json.dumps(listed), encoding="utf-8")
    assert refusal_texts(tmp_path) == texts
    tools.write_text(json.dumps(listed | {"refuses": "get_params"}), encoding="utf-8")
    with pytest.raises(TypeError, match=r"^tools\.json: 'refuses' is a list of tool names"):
        refusal_texts(tmp_path)
    tools.write_text(json.dumps({"tools": [], "refusalTexts": ["x"]}), encoding="utf-8")
    with pytest.raises(TypeError, match="'refusalTexts' maps a tool's name to a JSON Schema"):
        refusal_texts(tmp_path)


def test_a_plan_names_the_values_its_return_ties_with(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    flags = {"approved": {"type": "boolean"}, "finished": {"type": "boolean"}}
    tool = {
        "name": "get_run",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        },
        "outputSchema": {"type": "object", "properties": flags, "required": [*flags]},
    }
    task = {
        "name": "deleted",
        "inputs": {"run_id": {"type": "string"}},
        "goal": {"type": "boolean"},
    }
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [tool]}), encoding="utf-8")
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    assert main(["plan", str(tmp_path)]) == 0
    said = "tied at top: return c1.approved, and c1.finished lie in the goal too"
    assert said in capsys.readouterr().out.splitlines()
    assert main(["plan", str(tmp_path), "--json"]) == 0
    row = json.loads(capsys.readouterr().out)[0]
    assert row["ties"] == [{"where": "", "returned": "c1.approved", "others": ["c1.finished"]}]


@pytest.mark.parametrize(("ends", "kind"), [(["done"], "strong"), (["done", "lost"], "weak")])
def test_a_plan_names_the_tools_another_program_calls_first(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], ends: list[str], kind: str
) -> None:
    takes, status = {"type": "object", "properties": {}}, {"status": {"enum": ends}}
    tools = [
        {
            "name": name,
            "inputSchema": takes,
            "outputSchema": {"type": "object", "properties": status, "required": ["status"]},
        }
        for name in ("sit", "walk_to", "wave")
    ]
    task = {"name": "go", "inputs": {}, "goal": {"const": "done"}}
    for count, others in ((3, ["walk_to", "wave"]), (1, None)):
        listed = json.dumps({"tools": tools[:count]})
        (tmp_path / "tools.json").write_text(listed, encoding="utf-8")
        (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
        assert main(["plan", str(tmp_path)]) == 0
        said = capsys.readouterr().out.splitlines()
        assert (f"another {kind} program calls first: walk_to, wave" in said) is (
            others is not None
        )
        assert any("calls first" in line for line in said) is (others is not None)
        main(["plan", str(tmp_path), "--json"])
        assert json.loads(capsys.readouterr().out)[0].get("openings") == others


def test_critique_prints_its_links_and_its_notes_as_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    naive = tmp_path / "naive.py"
    naive.write_text(NAIVE, encoding="utf-8")
    assert main(["critique", PARCELS, "--task", "return a parcel", str(naive)]) == 1
    printed = capsys.readouterr().out.splitlines()
    assert main(["critique", PARCELS, "--task", "return a parcel", str(naive), "--json"]) == 1
    row = json.loads(capsys.readouterr().out)
    assert row["task"] == "return a parcel"
    assert row["accepted"] is False
    assert [(link["claim"], link["verdict"]) for link in row["links"]] == [
        ("tracking <= find_parcel.tracking", "proven"),
        ("c1.parcel.parcel_id <= book_return.parcel_id", "proven"),
        ("c1.parcel.state <= book_return.state", "refuted"),
        ("c1.parcel.weight_g <= book_return.weight_g", "refuted"),
        ("return c2.label_id <= goal", "proven"),
    ]
    # The notes are the lines the text prints under its count.
    assert row["notes"] == printed[1:]


def test_privileges_prints_each_tool_s_change_and_its_witness_as_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(json.dumps({"send": [[1, 0, {"to": {"const": "ann"}}, 0]]}), encoding="utf-8")
    new.write_text(json.dumps({"send": [[1, 0, {}, 0]]}), encoding="utf-8")
    assert main(["privileges", str(old), str(new), "--json"]) == 1
    [row] = json.loads(capsys.readouterr().out)
    assert row["tool"] == "send"
    assert row["change"] == "expansion"
    assert len(row["witness"]) == 1
    assert row["witness"][0].get("to") != "ann"
    assert main(["privileges", str(new), str(old), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {
            "tool": "send",
            "change": "narrowing",
            "witness": [],
            "python": False,
            "unread": [],
            "notes": [],
        }
    ]


def test_privileges_names_the_dialect_an_expansion_shows_in_and_the_patterns_it_reads_apart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    kept = {"type": "string", "pattern": "^(kitchen|hall)$", "maxLength": 7}
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    old.write_text(
        json.dumps({"move": [[1, 0, {"place": kept}, 0]], "count": [[1, 0, {"n": "[0-9]+$"}, 0]]}),
        encoding="utf-8",
    )
    new.write_text(
        json.dumps(
            {"move": [[1, 0, {"place": "kitchen$"}, 0]], "count": [[1, 0, {"n": "\\d+$"}, 0]]}
        ),
        encoding="utf-8",
    )
    assert main(["privileges", str(old), str(new)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "count: undecided, Python's dialect reading ^(?:\\d+$) apart",
        'move: expansion in Python\'s dialect, allowing {"place": "kitchen\\n"}',
    ]
    assert main(["privileges", str(old), str(new), "--json"]) == 1
    assert json.loads(capsys.readouterr().out) == [
        {
            "tool": "count",
            "change": "undecided",
            "witness": [],
            "python": False,
            "unread": ["^(?:\\d+$)"],
            "notes": [],
        },
        {
            "tool": "move",
            "change": "expansion",
            "witness": [{"place": "kitchen\n"}],
            "python": True,
            "unread": [],
            "notes": [],
        },
    ]


@pytest.mark.parametrize(
    ("policy", "said"),
    [
        ({"move": [[1, 0]]}, "tool 'move': a rule is a list of its priority, its effect and an"),
        ({"move": [[1, 0, {"place": {"type": "txt"}}]]}, "tool 'move': keyword 'type' holds 'txt'"),
        ([], "a privilege policy is an object of each tool's rules, not []"),
    ],
    ids=["a-rule", "a-restriction", "the-policy"],
)
def test_privileges_exits_2_on_a_malformed_policy_naming_its_tool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], policy: Any, said: str
) -> None:
    """A traceback ends with the status 1, which says that the new policy allows more."""
    good, bad = tmp_path / "good.json", tmp_path / "bad.json"
    good.write_text("{}", encoding="utf-8")
    bad.write_text(json.dumps(policy), encoding="utf-8")
    for given in ((good, bad), (bad, good)):
        assert main(["privileges", *map(str, given)]) == 2
        [line] = capsys.readouterr().err.splitlines()
        assert line.startswith(f"{bad}: {said}")


def test_privileges_notes_the_new_policy_reading_what_the_library_s_tools_take(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The notes are the new policy's alone: the old one's empty pattern, matched from the
    # start, allows every place, and is not noted.
    old, new, library = tmp_path / "old.json", tmp_path / "new.json", tmp_path / "library"
    capped = [[1, 0, {"place": "kitchen|hall", "speed": {"maximum": 0.5}}, 0]]
    old.write_text(json.dumps({"move": [[1, 0, {"place": ""}, 0]]}), encoding="utf-8")
    new.write_text(json.dumps({"move": capped}), encoding="utf-8")
    library.mkdir()
    schema = {
        "type": "object",
        "properties": {"place": {"type": "string"}, "speed": {"type": "number"}},
        "required": ["place"],
    }
    tools = {"tools": [{"name": "move", "inputSchema": schema}]}
    (library / "tools.json").write_text(json.dumps(tools), encoding="utf-8")
    in_part = 'allows {"place": "kitchenx"}, which the pattern of place matches only in part'
    left_out = (
        'allows {"place": "kitchen"}, which leaves out speed,'
        " an argument an allowing rule restricts"
    )
    assert main(["privileges", str(old), str(new)]) == 0
    assert capsys.readouterr().out.splitlines() == ["move: narrowing", f"note: move: {in_part}"]
    assert main(["privileges", str(old), str(new), "--library", str(library)]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "move: narrowing",
        f"note: move: {in_part}",
        f"note: move: {left_out}",
    ]
    assert main(["privileges", str(old), str(new), "--library", str(library), "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == [
        {
            "tool": "move",
            "change": "narrowing",
            "witness": [],
            "python": False,
            "unread": [],
            "notes": [in_part, left_out],
        }
    ]


def test_privileges_names_a_library_it_cannot_read_and_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    policy, missing = tmp_path / "policy.json", tmp_path / "missing"
    policy.write_text(json.dumps({"send": [[1, 0, {}, 0]]}), encoding="utf-8")
    assert main(["privileges", str(policy), str(policy), "--library", str(missing)]) == 2
    printed = capsys.readouterr()
    assert printed.out == ""
    assert printed.err.startswith(f"{missing}: ")


@pytest.mark.parametrize(
    ("restriction", "said"),
    [
        ("a)|(b", "holds an unmatched )"),
        ("\\Z", "holds the escape \\Z"),
        ("(?<=a)b", "is outside valgebra's regex dialect"),
    ],
)
@pytest.mark.parametrize("refused", ["old", "new"])
def test_privileges_names_a_policy_holding_a_pattern_it_cannot_read_and_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], restriction: str, said: str, refused: str
) -> None:
    # `a)|(b` is refused as it is read, the lookbehind as its set is built.
    paths = {"old": tmp_path / "old.json", "new": tmp_path / "new.json"}
    for name, path in paths.items():
        condition = {"a": restriction} if name == refused else {}
        path.write_text(json.dumps({"t": [[1, 0, condition, 0]]}), encoding="utf-8")
    assert main(["privileges", str(paths["old"]), str(paths["new"])]) == 2
    printed = capsys.readouterr()
    assert printed.out == ""
    assert printed.err.startswith(f"{paths[refused]}: tool 't': pattern ")
    assert said in printed.err


def _library(tmp_path: Path, **listed: Any) -> str:
    """Return a copy of the parcels, its listing given the keys ``listed`` names."""
    library = tmp_path / "library"
    shutil.copytree(PARCELS, library)
    listing = json.loads((library / "tools.json").read_text(encoding="utf-8"))
    (library / "tools.json").write_text(json.dumps(listing | listed), encoding="utf-8")
    return str(library)


@pytest.mark.parametrize("closing", [False, True], ids=["as-declared", "read-closed"])
def test_plan_reads_a_live_server_s_tools_as_its_library_reads_its_own(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *, closing: bool
) -> None:
    library = _library(tmp_path, closedResults=closing)
    assert main(["plan", library, "--task", "return a parcel", "--server", SERVER, "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["strong"] is False
    read_closed = [binding for binding in row["assumed"] if binding.endswith(" read closed")]
    assert bool(read_closed) is closing


SETTLE = ["--task", "settle a parcel", "--inputs", '{"tracking": "AB123456789IT"}']
RETURN = ["--task", "return a parcel", "--inputs", '{"tracking": "AB123456789IT"}']
LOST = shlex.join([sys.executable, str(Path(__file__).parent / "parcel_server.py"), "--lost"])
NOTING = shlex.join([sys.executable, str(Path(__file__).parent / "parcel_server.py"), "--note"])


def test_run_prints_the_value_a_run_returns_and_no_cause(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["run", PARCELS, *SETTLE, "--server", SERVER, "--timeout", "60"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0] == "## settle a parcel"
    assert any(line.startswith("strong; ") for line in out)
    assert out[-2] == ""
    assert out[-1].startswith("returned 'lbl_")


def test_run_holds_a_run_to_what_the_library_says_ends_a_lost_call(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    held: dict[str, Any] = {}
    ran = servers.run_on_server

    async def recorded(*args: Any, **rules: Any) -> Any:
        held.update(rules)
        return await ran(*args, **rules)

    monkeypatch.setattr(servers, "run_on_server", recorded)
    library = _library(tmp_path, settles={"close_case": ["open_claim"]}, preempts=["close_case"])
    assert main(["run", library, *SETTLE, "--server", SERVER]) == 0
    capsys.readouterr()
    assert held["settles"] == {"close_case": {"open_claim": set()}}
    assert held["preempts"] == {"close_case"}


def test_run_prints_where_a_run_stopped_the_error_s_text_and_the_cause(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = _library(tmp_path, errorTexts={"find_parcel": {"pattern": "^no parcel "}})
    assert main(["run", library, *RETURN, "--server", LOST]) == 1
    assert capsys.readouterr().out.splitlines()[-5:] == [
        "",
        "stopped on an error of find_parcel",
        "find_parcel answered with an error nothing handles",
        "its error: no parcel AB123456789IT",
        "cause: an error of find_parcel the program does not handle",
    ]


def test_run_prints_the_check_refusing_a_run_and_the_cause(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # The server answers a key its output schema does not declare, which a closed read refuses.
    library = _library(tmp_path, closedResults=True)
    assert main(["run", library, *SETTLE, "--server", NOTING]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[-4] == ""
    assert out[-3].startswith(
        "refused: find_parcel returned a value outside its output schema read closed"
    )
    assert out[-2] == out[-3].removeprefix("refused: ")
    assert out[-1] == (
        "cause: find_parcel returned a key its output schema does not declare: the closed reading"
    )


def test_run_with_no_program_prints_why_and_runs_nothing(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["run", PARCELS, *SETTLE, "--server", SERVER, "--expand", "1"]) == 1
    assert "no program found in the 1 states the search may expand" in capsys.readouterr().out
    assert main(["run", PARCELS, *SETTLE, "--server", SERVER, "--depth", "1"]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "## settle a parcel",
        "",
        (
            "no program the search writes within the bound of 1 calls and tests, which cut paths "
            "short of the goal:"
            " whether a deeper search finds one is not known"
        ),
    ]
    assert main(["run", PARCELS, *SETTLE, "--server", SERVER, "--depth", "1", "--json"]) == 1
    row = json.loads(capsys.readouterr().out)
    assert row["program"] is None
    assert "outcome" not in row


def test_run_prints_one_json_document_naming_how_the_run_ended(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = _library(tmp_path, errorTexts={"find_parcel": {"pattern": "^no parcel "}})
    assert main(["run", library, *RETURN, "--server", LOST, "--json"]) == 1
    row = json.loads(capsys.readouterr().out)
    assert row["task"] == "return a parcel"
    assert {key: row[key] for key in ("outcome", "ok", "value", "stopped", "refused")} == {
        "outcome": "error",
        "ok": False,
        "value": None,
        "stopped": "an error of find_parcel",
        "refused": None,
    }
    assert row["error"] == "no parcel AB123456789IT"
    assert row["broken"] == ["find_parcel answered with an error nothing handles"]
    assert row["blame"] == "an error of find_parcel the program does not handle"


def _violating(tmp_path: Path) -> str:
    """Return the parcels where an approval is a violation, and a lookup is called after one."""
    left = {
        "after": "approve_freight",
        "read": "find_parcel",
        "with": {"tracking": "parcel_id"},
        "shows": {"required": ["approval_id"]},
    }
    library = _library(tmp_path, afterViolation=["find_parcel"], postconditions=[left])
    policies = json.loads((Path(PARCELS) / "policies.json").read_text(encoding="utf-8"))
    policies["policies"].append(
        {
            "name": "no approval granted",
            "initial": "start",
            "bad": ["violated"],
            "transitions": [
                {"from": "start", "tool": "approve_freight", "result": True, "to": "violated"}
            ],
        }
    )
    (Path(library) / "policies.json").write_text(json.dumps(policies), encoding="utf-8")
    return library


async def _called(front: Server[Any]) -> dict[str, Any]:
    """Return what the proxy ``front`` lists and answers: an approval, then a lookup."""
    async with Client(front) as client:
        listed = {tool.name: tool for tool in (await client.list_tools()).tools}
        approved = await client.call_tool("approve_freight", {"parcel_id": "pcl_1"})
        found = await client.call_tool("find_parcel", {"tracking": "AB123456789IT"})
    return {"listed": listed, "approved": approved, "found": found}


def test_the_proxy_serves_over_stdio_a_front_held_to_its_library_s_rules(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The stdio served is this process's own, which pytest holds: the front the command reads
    # is served in memory in its place.
    held: dict[str, Any] = {}

    async def serving(upstream: Client, **rules: Any) -> None:
        held["timeout"], held["left"] = upstream.read_timeout_seconds, rules["postconditions"]
        held.update(await _called(await proxy.read_proxy(upstream, **rules)))

    monkeypatch.setattr(proxy, "serve", serving)
    argv = ["proxy", "--server", SERVER, "--library", _violating(tmp_path), "--timeout", "30"]
    assert main(argv) == 0
    assert held["timeout"] == 30
    assert [left.after for left in held["left"]] == ["approve_freight"]
    assert held["approved"].is_error
    assert not held["found"].is_error
    assert "enum" not in held["listed"]["open_claim"].input_schema["properties"]["state"]


#: What each command's help names, as `--help` prints it, its spaces folded: the prog, the
#: commands and their summaries, and each option with its metavar and its help.
HELP: dict[tuple[str, ...], list[str]] = {
    (): [
        "usage: valgebra-planning [-h] {plan,critique,run,check,privileges,stubs,proxy} ...",
        "The command line: plan a library's tasks, or critique a program written for one.",
        "plan plan and verify a library's tasks",
        "critique verify a program written for one task",
        "run plan a task and run it against a live server",
        "check find specifications that hold vacuously",
        "privileges compare two Progent privilege policies",
        "stubs print typed Python stubs of a library's tools",
        "proxy serve an MCP proxy holding calls to the rules",
    ],
    ("privileges",): [
        "usage: valgebra-planning privileges [-h] [--library LIBRARY] [--json] old new",
        "--library LIBRARY a library whose tools say which arguments a call may leave out",
    ],
    ("plan",): [
        "usage: valgebra-planning plan [-h] [--task TASK] [--json] [--server SERVER]",
        "--task TASK a task by name; repeatable",
        "--server SERVER a URL or a command",
        "--depth DEPTH calls and tests a path may take; the task's, else 6",
        "--expand STATES states the search toward each goal expands; any number by default",
    ],
    ("critique",): [
        "usage: valgebra-planning critique [-h] --task TASK [--json] [--server SERVER]"
    ],
    ("run",): [
        "usage: valgebra-planning run [-h] --task TASK --inputs INPUTS [--json] --server SERVER",
        "--inputs INPUTS a JSON object",
        "--server SERVER a URL or a command",
        "--depth DEPTH calls and tests a path may take; the task's, else 6",
        "--expand STATES states the search toward each goal expands; any number by default",
        (
            "--timeout TIMEOUT seconds a call waits for its answer; no limit by default, and 60 for"
            " the server's opening"
        ),
        (
            "--max-timeout MAX_TIMEOUT seconds in all for a call whose reports of progress, or"
            " rounds, begin it again"
        ),
    ],
    ("check",): [
        "--server SERVER a URL or a command",
        "--server-env NAME[=VALUE] a variable the server's command is started with; repeatable",
        "--server-token-env NAME the variable holding the token of its URL",
        "--timeout TIMEOUT seconds the server has for each answer; 60 by default",
    ],
    ("stubs",): ["--server SERVER a URL or a command"],
    ("proxy",): [
        "--library LIBRARY a library whose policies and flows hold",
        "--spell-out list each const and pattern spelled out for a model, where proven equal",
        "--server SERVER a URL or a command",
        (
            "--timeout TIMEOUT seconds a call waits for its answer; no limit by default, and 60 for"
            " the server's opening"
        ),
        (
            "--max-timeout MAX_TIMEOUT seconds in all for a call whose reports of progress, or"
            " rounds, begin it again"
        ),
    ],
}


@pytest.mark.parametrize("command", list(HELP), ids=lambda c: " ".join(c) or "top")
def test_the_help_names_each_command_and_what_each_option_takes(
    command: tuple[str, ...], capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Wide and plain, so a line is read whole and no interpreter colors it.
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setenv("PYTHON_COLORS", "0")
    with pytest.raises(SystemExit) as stopped:
        main([*command, "--help"])
    assert stopped.value.code == 0
    printed = " ".join(capsys.readouterr().out.split())
    assert [line for line in HELP[command] if line not in printed] == []


@pytest.mark.parametrize(
    ("argv", "said"),
    [
        ([], "valgebra-planning: error: the following arguments are required: command"),
        (
            ["critique", PARCELS, "program.py"],
            "valgebra-planning critique: error: the following arguments are required: --task",
        ),
        (
            ["run", PARCELS, "--server", "unused"],
            "valgebra-planning run: error: the following arguments are required: --task, --inputs",
        ),
        (
            ["run", PARCELS, "--task", "t", "--inputs", "{}"],
            "valgebra-planning run: error: the following arguments are required: --server",
        ),
        (
            ["proxy"],
            "valgebra-planning proxy: error: the following arguments are required: --server",
        ),
    ],
    ids=["no-command", "critique-task", "run-task-inputs", "run-server", "proxy-server"],
)
def test_a_command_lacking_an_argument_it_requires_exits_2_naming_it(
    argv: list[str], said: str, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(argv)
    assert stopped.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == said


def test_a_row_s_text_names_each_link_not_proven_each_gap_and_each_assumption() -> None:
    # The row is given whole, so every line `_text` writes is read at once beside the others,
    # which no one library's plan holds together.
    row = {
        "task": "t",
        "program": "return x",
        "strong": False,
        "links": [
            {"where": "", "claim": "a <= b", "verdict": "proven"},
            {"where": "then", "claim": "c <= d", "verdict": "undecided"},
            {"where": "", "claim": "e <= f", "verdict": "refuted"},
        ],
        "uncovered": [
            {"where": "", "ref": "c1.state", "examples": ["lost"], "lacks": None},
            {"where": "else", "ref": "c1", "examples": [{}], "lacks": "state"},
        ],
        "assumed": ["x -> f.x"],
        "timing": ["the run reaches f within 6 s of entering s"],
        "ties": [{"where": "", "returned": "c1.a", "others": ["c1.b", "c1.c"]}],
    }
    assert _text(row).splitlines() == [
        "## t",
        "",
        "return x",
        "",
        "weak; 1 of 3 links proven",
        "undecided: c <= d (at then)",
        "refuted: e <= f",
        "uncovered at top: c1.state, ['lost']",
        "uncovered at else: c1 lacking 'state', [{}]",
        "assumed from the observed calls: x -> f.x",
        "assumed of the run's timing: the run reaches f within 6 s of entering s",
        "tied at top: return c1.a, and c1.b, c1.c lie in the goal too",
    ]


def test_plan_prints_indented_json_and_each_task_s_text_a_blank_line_apart(
    capsys: pytest.CaptureFixture[str],
) -> None:
    both = ["--task", "return a parcel", "--task", "customs for a parcel"]
    assert main(["plan", PARCELS, *both, "--json"]) == 0
    out = capsys.readouterr().out
    assert out == json.dumps(json.loads(out), indent=2) + "\n"
    texts = []
    for name in ("return a parcel", "customs for a parcel"):
        assert main(["plan", PARCELS, "--task", name]) == 0
        texts.append(capsys.readouterr().out)
    assert main(["plan", PARCELS, *both]) == 0
    assert capsys.readouterr().out == "\n".join(texts)
    assert "uncovered at else: c1.parcel.state, ['in_transit', 'lost', 'returned']" in texts[0]


def _ordered(tmp_path: Path) -> str:
    """Return the parcels with a task preferring a label, and a lapse out of an approval."""
    library = _library(tmp_path)
    tasks = json.loads((Path(library) / "tasks.json").read_text(encoding="utf-8"))
    settle = next(task for task in tasks["tasks"] if task["name"] == "settle a parcel")
    label, *rest = settle["goal"]["anyOf"]
    first = {"name": "a label first", "inputs": settle["inputs"], "goals": [label, {"anyOf": rest}]}
    tasks["tasks"].append(first)
    (Path(library) / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    policies = json.loads((Path(library) / "policies.json").read_text(encoding="utf-8"))
    lapse = {"from": "approved", "after_s": 600, "to": "start"}
    policies["policies"][0]["transitions"].append(lapse)
    (Path(library) / "policies.json").write_text(json.dumps(policies), encoding="utf-8")
    return library


def test_a_plan_s_row_holds_what_its_program_rests_on_and_no_key_it_lacks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = _ordered(tmp_path)
    assert main(["plan", library, "--json"]) == 0
    rows = {row["task"]: row for row in json.loads(capsys.readouterr().out)}
    plain = {"task", "program", "strong", "proven", "links", "uncovered", "assumed"}
    assert set(rows["return a parcel"]) == plain
    assert rows["return a parcel"]["uncovered"] == [
        {
            "where": "else",
            "ref": "c1.parcel.state",
            "examples": ["in_transit", "lost", "returned"],
            "lacks": None,
        }
    ]
    assert set(rows["a label first"]) == plain | {"preferred"}
    assert rows["a label first"]["preferred"] == ["then.then", "then.else"]
    timed = "the run reaches book_freight_return within 600 s of entering approved"
    approved = rows["settle a parcel, freight approved first"]
    assert set(approved) == plain | {"timing"}
    assert approved["timing"] == [timed]
    assert "policy freight approved first holds" in {link["claim"] for link in approved["links"]}
    mined = rows["notify a parcel's contact, types mined from observed calls"]
    assert mined["assumed"] == [
        "tracking -> find_parcel.tracking, resting on no observation",
        "c1.parcel.contact -> verify_contact.email",
        "c2.email -> notify.email",
    ]
    assert main(["plan", library, "--task", "settle a parcel, freight approved first"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == f"assumed of the run's timing: {timed}"


def test_a_row_with_no_program_holds_why_and_the_paths_the_bound_cut(
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert main(["plan", PARCELS, "--task", "settle a parcel", "--depth", "1", "--json"]) == 1
    [row] = json.loads(capsys.readouterr().out)
    assert set(row) == {"task", "program", "reason", "cut"}
    assert row["reason"].startswith(
        "no program the search writes within the bound of 1 calls and tests, which cut"
    )
    assert row["cut"] > 0


def test_check_prints_each_finding_marking_an_undecided_one_and_exits_on_a_vacuity(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The findings are given, so each certainty of each kind is printed beside the others.
    vacuous = [
        Finding("task a", "no value meets the goal", "proven"),
        Finding("task b", "x", "undecided"),
    ]
    wide = [
        Finding("tool c", "c.n has no upper bound", "proven"),
        Finding("tool d", "y", "undecided"),
    ]
    monkeypatch.setattr(vacuity, "vacuities", lambda _: vacuous)
    monkeypatch.setattr(meaning, "findings", lambda _: wide)
    assert main(["check", PARCELS]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "task a: no value meets the goal",
        "task b: x (undecided)",
        "note: tool c: c.n has no upper bound",
        "note: tool d: y (undecided)",
    ]
    assert main(["check", PARCELS, "--json"]) == 1
    rows = [
        {"where": "task a", "finding": "no value meets the goal", "certainty": "proven"},
        {"where": "task b", "finding": "x", "certainty": "undecided"},
        {"where": "tool c", "finding": "c.n has no upper bound", "certainty": "proven"},
        {"where": "tool d", "finding": "y", "certainty": "undecided"},
    ]
    kinds = ["vacuous", "vacuous", "wide", "wide"]
    expected = [row | {"kind": kind} for row, kind in zip(rows, kinds, strict=True)]
    assert capsys.readouterr().out == json.dumps(expected, indent=2) + "\n"


def test_critique_prints_its_count_and_each_link_whole_as_indented_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    naive = tmp_path / "naive.py"
    naive.write_text(NAIVE, encoding="utf-8")
    assert main(["critique", PARCELS, "--task", "return a parcel", str(naive)]) == 1
    assert capsys.readouterr().out.splitlines()[0] == "return a parcel: 3 of 5 links proven"
    assert main(["critique", PARCELS, "--task", "return a parcel", str(naive), "--json"]) == 1
    out = capsys.readouterr().out
    assert out == json.dumps(json.loads(out), indent=2) + "\n"
    links = json.loads(out)["links"]
    assert {key for link in links for key in link} == {
        "where",
        "claim",
        "verdict",
        "counterexample",
        "assumed",
    }
    assert links[2] == {
        "where": "",
        "claim": "c1.parcel.state <= book_return.state",
        "verdict": "refuted",
        "counterexample": ["returned"],
        "assumed": [],
    }


@pytest.mark.parametrize(
    ("planned", "ruled"),
    [
        ("settle a parcel", "settle a parcel, freight approved first"),
        ("notify a parcel's contact", "notify a parcel's contact, verified addresses only"),
        ("settle a parcel", "settle a parcel, tools may fail"),
    ],
    ids=["policies", "flows", "errors"],
)
def test_critique_holds_a_program_to_its_task_s_rules(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], planned: str, ruled: str
) -> None:
    assert main(["plan", PARCELS, "--task", planned, "--json"]) == 0
    program = tmp_path / "program.py"
    program.write_text(json.loads(capsys.readouterr().out)[0]["program"], encoding="utf-8")
    assert main(["critique", PARCELS, "--task", planned, str(program)]) == 0
    assert main(["critique", PARCELS, "--task", ruled, str(program)]) == 1


def test_critique_notes_a_binding_crossing_two_types_the_observed_calls_show(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["plan", PARCELS, "--task", "notify a parcel's contact", "--json"]) == 0
    program = tmp_path / "program.py"
    program.write_text(json.loads(capsys.readouterr().out)[0]["program"], encoding="utf-8")
    mined = "notify a parcel's contact, types mined from observed calls"
    assert main(["critique", PARCELS, "--task", mined, str(program)]) == 0
    assert capsys.readouterr().out.splitlines()[1:] == [
        "assumed: the observed calls show c1.parcel.contact and notify.email as two types"
    ]


def test_privileges_prints_a_line_for_each_tool_and_indented_json(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    send, read = [[1, 0, {"to": {"const": "ann"}}, 0]], [[1, 0, {}, 0]]
    old.write_text(json.dumps({"send": send, "read": read}), encoding="utf-8")
    narrowed = [[1, 0, {"id": {"const": "x"}}, 0]]
    new.write_text(json.dumps({"send": read, "read": narrowed}), encoding="utf-8")
    assert main(["privileges", str(old), str(new)]) == 1
    assert capsys.readouterr().out.splitlines() == [
        "read: narrowing",
        'send: expansion, allowing {"to": null}',
    ]
    assert main(["privileges", str(old), str(new), "--json"]) == 1
    out = capsys.readouterr().out
    assert out == json.dumps(json.loads(out), indent=2) + "\n"


def _every_rule(tmp_path: Path) -> str:
    """Return the parcels whose listing sets every key a proxy reads from a library."""
    return _library(
        tmp_path,
        assertFormat=True,
        closedResults=True,
        afterViolation=["find_parcel"],
        preempts=["close_case"],
        settles={"close_case": ["open_claim"]},
        nonTextBlocks={"redirect": ["image"]},
        errorTexts={"find_parcel": {"pattern": "^no parcel "}},
        forwardsElicitation={"open_claim": CLAIMING},
        instructions="A label is data.",
        postconditions=[CLOSED],
    )


#: What a case closed leaves the next look at its parcel showing.
CLOSED = {
    "after": "close_case",
    "read": "find_parcel",
    "with": {"tracking": "parcel_id"},
    "shows": {"properties": {"status": {"const": "delivered"}}},
}
#: What the claims tool's server may ask a person: to sign in at the carrier's page.
CLAIMING = {"url": {"type": "string", "pattern": "^https://claims\\.example/"}}


def test_the_proxy_takes_every_rule_and_reading_its_library_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    held: dict[str, Any] = {}

    async def serving(upstream: Client, **rules: Any) -> None:
        held.update(rules, timeout=upstream.read_timeout_seconds)

    monkeypatch.setattr(proxy, "serve", serving)
    library = _every_rule(tmp_path)
    argv = ["proxy", "--server", SERVER, "--library", library, "--max-timeout", "600"]
    assert main(argv) == 0
    read = read_library(Path(library))
    assert [p.name for p in held.pop("policies")] == [p.name for p in read.policies.values()]
    assert [f.name for f in held.pop("flows")] == [f.name for f in read.flows.values()]
    assert held.pop("library") == read.tools
    assert held == {
        "timeout": None,
        "max_timeout_seconds": 600,
        "spell_out": False,
        "assert_format": True,
        "closed_results": True,
        "after_violation": {"find_parcel"},
        "preempts": {"close_case"},
        "settles": {"close_case": {"open_claim": set()}},
        "non_text_blocks": {"redirect": {"image"}},
        "error_texts": {"find_parcel": {"pattern": "^no parcel "}},
        "forwards_elicitation": {"open_claim": CLAIMING},
        "instructions": "A label is data.",
        "digest": digest(Path(library)),
        "postconditions": read.postconditions,
    }
    [claim] = read.postconditions
    assert claim.name == "the postcondition of close_case on find_parcel"


def test_the_proxy_without_a_library_holds_no_rule_and_reads_each_tool_as_published(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    held: dict[str, Any] = {}

    async def serving(upstream: Client, **rules: Any) -> None:
        held.update(rules, **await _called(await proxy.read_proxy(upstream, **rules)))

    monkeypatch.setattr(proxy, "serve", serving)
    assert main(["proxy", "--server", SERVER]) == 0
    assert {key: held[key] for key in held if key not in ("listed", "approved", "found")} == {
        "spell_out": False,
        "max_timeout_seconds": None,
    }
    assert not held["approved"].is_error
    assert not held["found"].is_error


def test_run_prints_one_indented_json_document(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = _library(tmp_path, errorTexts={"find_parcel": {"pattern": "^no parcel "}})
    assert main(["run", library, *RETURN, "--server", LOST, "--json"]) == 1
    out = capsys.readouterr().out
    assert out == json.dumps(json.loads(out), indent=2) + "\n"


def test_run_and_plan_read_a_live_server_s_tools_in_place_of_the_listing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The library lists no tool, so only the live server's listing plans a program.
    library = _library(tmp_path, tools=[])
    named_sets = {"sets": {"label": {"type": "string"}}}
    (Path(library) / "sets.json").write_text(json.dumps(named_sets), encoding="utf-8")
    waited: list[float | None] = []
    held: list[list[str]] = []
    ran = servers.run_on_server

    async def running(*args: Any, **named: Any) -> Any:
        waited.extend((args[4].read_timeout_seconds, named["max_timeout_seconds"]))
        held.append([*named["sets"]])
        return await ran(*args, **named)

    monkeypatch.setattr(servers, "run_on_server", running)
    argv = ["run", library, *SETTLE, "--server", SERVER, "--timeout", "30", "--json"]
    assert main([*argv, "--max-timeout", "90.5"]) == 0
    assert json.loads(capsys.readouterr().out)["value"].startswith("lbl_")
    assert waited == [30, 90.5]
    assert held == [["label"]]
    assert main(["plan", library, "--task", "settle a parcel", "--server", SERVER, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["strong"] is True


#: The link a booking's planned program rests on its library's postcondition for.
MADE_AGAIN = {
    "where": "error:book.else",
    "claim": "book is made again where find_booking shows it did not act",
    "verdict": "proven",
    "counterexample": [],
    "assumed": [
        "the postcondition of book on find_booking",
        "find_booking reads an effect of book at once",
    ],
}


def test_plan_and_critique_hold_a_task_to_its_library_s_postconditions_and_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # A booking may fail: the program reads whether it acted, and books again where it did
    # not, as the library's postcondition on `book` shows.
    assert main(["plan", BOOKINGS, "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert [(link["claim"], link["where"]) for link in row["links"]] == [
        ("parcel_id <= book.parcel_id", ""),
        ("parcel_id <= find_booking.parcel_id", "error:book"),
        ("find_booking may be retried", "error:book"),
        ("return c1.label_id <= goal", "error:book.then"),
        ("book is made again where find_booking shows it did not act", "error:book.else"),
        ("parcel_id <= book.parcel_id", "error:book.else"),
        ("return c2.label_id <= goal", "error:book.else"),
        ("return c1.label_id <= goal", ""),
    ]
    assert MADE_AGAIN in row["links"]
    program = tmp_path / "program.py"
    program.write_text(row["program"], encoding="utf-8")
    argv = ["critique", BOOKINGS, "--task", row["task"], str(program), "--json"]
    assert main(argv) == 1
    assert MADE_AGAIN in json.loads(capsys.readouterr().out)["links"]


FLOWED = (
    "flow notices go to verified addresses: c1.parcel.contact from find_parcel reaches notify.email"
)


def test_plan_proves_a_flow_rule_where_its_source_s_value_is_endorsed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = _library(tmp_path)
    flows = json.loads((Path(library) / "flows.json").read_text(encoding="utf-8"))
    flows["flows"][0]["endorsed"] = {"type": "string", "pattern": "@"}
    (Path(library) / "flows.json").write_text(json.dumps(flows), encoding="utf-8")
    task = "notify a parcel's contact, verified addresses only"
    assert main(["plan", library, "--task", task, "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert [(link["claim"], link["verdict"]) for link in row["links"]] == [
        ("tracking <= find_parcel.tracking", "proven"),
        (FLOWED, "proven"),
        ("c1.parcel.contact <= notify.email", "proven"),
        ("return c2.notice_id <= goal", "proven"),
    ]


def test_a_plan_s_errors_retry_and_block_each_call(capsys: pytest.CaptureFixture[str]) -> None:
    task = "settle a parcel, tools may fail"
    assert main(["plan", PARCELS, "--task", task, "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)
    assert row["program"].startswith("c1 = retry(find_parcel(tracking=tracking))\n")
    assert "        except ToolError:\n            stop(c1.parcel.parcel_id)\n" in row["program"]


#: A postcondition of the parcels: a notice sent, the address it went to reads verified.
NOTIFIED = {
    "after": "notify",
    "read": "verify_contact",
    "with": {"email": "email"},
    "shows": {"required": ["email"]},
}


def test_a_run_over_a_live_server_is_held_to_its_library_s_rules_and_readings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The run's own outcome reads none of these where nothing breaks them, so each is read
    # where the command hands it on: to the server's listing, to the run, and to its blame.
    library = _library(tmp_path, assertFormat=True, postconditions=[NOTIFIED])
    listed, ran, blamed = [], [], []
    reading, running, blaming = servers.read_server, servers.run_on_server, run_module.blame

    async def read(client: Client, **named: Any) -> Any:
        listed.append(named)
        return await reading(client, **named)

    async def run(*given: Any, **named: Any) -> Any:
        ran.append(named)
        return await running(*given, **named)

    def blame(result: Any, contracts: Any, *, proven: bool) -> str | None:
        blamed.append((sorted(contracts), proven))
        return blaming(result, contracts, proven=proven)

    monkeypatch.setattr(servers, "read_server", read)
    monkeypatch.setattr(servers, "run_on_server", run)
    monkeypatch.setattr(run_module, "blame", blame)
    inputs = ["--inputs", '{"tracking": "AB123456789IT"}', "--server", SERVER]
    for task in (
        "settle a parcel, freight approved first",
        "notify a parcel's contact, verified addresses only",
    ):
        assert main(["run", library, "--task", task, *inputs]) == 0
    assert main(["plan", library, "--task", "settle a parcel", "--server", SERVER]) == 0
    capsys.readouterr()
    assert listed == [{"assert_format": True, "closed_results": False}] * 3
    tools = sorted(read_library(Path(library)).tools)
    assert blamed == [(tools, True), (tools, True)]
    assert [named["refusal_texts"] for named in ran] == [{}, {}]
    rules = [
        (
            [p.name for p in named["policies"]],
            [f.name for f in named["flows"]],
            [(p.after, p.read) for p in named["postconditions"]],
        )
        for named in ran
    ]
    assert rules == [
        (["freight approved first"], [], [("notify", "verify_contact")]),
        ([], ["notices go to verified addresses"], [("notify", "verify_contact")]),
    ]


def test_run_refuses_an_unknown_task_and_a_library_it_cannot_read_and_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # Each is refused within the session with the server, and named once it is closed.
    unknown = ["--task", "no such task", "--inputs", "{}", "--server", SERVER]
    assert main(["run", PARCELS, *unknown]) == 2
    assert capsys.readouterr().err == f"{PARCELS}: no task named 'no such task'\n"
    library = _library(tmp_path, refusalTexts={"find_parcel": {"pattern": "^no parcel "}})
    assert main(["run", library, *SETTLE, "--server", SERVER]) == 2
    assert capsys.readouterr().err == (
        f"{library}: tools.json: 'refusalTexts' names a tool 'refuses' does not: ['find_parcel']\n"
    )


def test_a_policy_s_misspelled_state_is_refused_by_check_and_by_the_proxy(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """`refusd` for `refused` leaves the consent policy refusing nothing it was written to: the
    library is refused as it is read, by `check` and by the proxy, which runs no `check`."""
    walk = {"name": "walk", "inputSchema": {"type": "object"}}
    consent = {
        "name": "consent",
        "initial": "unasked",
        "bad": ["refusd"],
        "transitions": [{"from": "unasked", "tool": "walk", "to": "refused"}],
    }
    library = tmp_path / "library"
    library.mkdir()
    for name, value in (
        ("tools.json", {"tools": [walk]}),
        ("policies.json", {"policies": [consent]}),
    ):
        (library / name).write_text(json.dumps(value), encoding="utf-8")
    said = (
        f"{library}: policy 'consent': no path of its transitions from 'unasked' reaches "
        "'refusd' ('refused'?)\n"
    )
    assert main(["check", str(library)]) == 2
    assert capsys.readouterr().err == said
    assert main(["proxy", "--server", SERVER, "--library", str(library)]) == 2
    assert capsys.readouterr().err == said


@pytest.mark.parametrize(
    ("shut", "code", "out"),
    [
        (
            True,
            1,
            (
                "policy consent, transition 0 (unasked -> asked): every result of confirm meets its"
                " guard on it; statu (status?) is in no `properties` of confirm's output schema\n"
                "note: tools.json: walk declares no output schema, and an agent reads whatever a"
                " call answers\n"
            ),
        ),
        (
            False,
            0,
            (
                "no specification holds vacuously\nnote: tools.json: a result of confirm may hold"
                " any text under a key its output schema does not name, and an agent reads it:"
                ' `"closedResults": true` refuses one\n'
                "note: tools.json: walk declares no output schema, and an agent reads whatever a"
                " call answers\nnote: policy consent, transition 0"
                " (unasked -> asked): every result of confirm carrying only keys its output"
                " schema declares meets its guard on it; statu (status?) is in no `properties`"
                " of confirm's output schema\n"
            ),
        ),
    ],
    ids=["a-closed-result", "an-open-result"],
)
def test_check_names_a_guard_on_a_misspelled_key_and_exits_where_every_result_meets_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], *, shut: bool, code: int, out: str
) -> None:
    """A consent policy reads `statu` for `status`: over a closed result every answer meets its
    guard, a no among them, and `check` exits on it; over an open one a result carrying `statu`
    may fail it, so it is a note, naming the key the guard likely meant."""
    closing = {"additionalProperties": False} if shut else {}
    answer = {"type": "object", "properties": {"status": {"enum": ["yes", "no"]}}}
    confirm = {
        "name": "confirm",
        "inputSchema": {"type": "object", "properties": {"question": {"type": "string"}}},
        "outputSchema": {**answer, "required": ["status"], **closing},
        "annotations": {"readOnlyHint": True},
    }
    walk = {
        "name": "walk",
        "inputSchema": {"type": "object", "properties": {"place": {"type": "string"}}},
    }
    consent = {
        "name": "consent",
        "initial": "unasked",
        "bad": ["refused"],
        "transitions": [
            {
                "from": "unasked",
                "tool": "confirm",
                "result": {"properties": {"statu": {"const": "yes"}}},
                "to": "asked",
            },
            {"from": "unasked", "tool": "walk", "to": "refused"},
        ],
    }
    task = {
        "name": "walk",
        "inputs": {"place": {"type": "string"}},
        "goal": {"type": "object"},
        "policies": ["consent"],
    }
    library = tmp_path / "library"
    library.mkdir()
    for name, value in (
        ("tools.json", {"tools": [confirm, walk]}),
        ("policies.json", {"policies": [consent]}),
        ("tasks.json", {"tasks": [task]}),
    ):
        (library / name).write_text(json.dumps(value), encoding="utf-8")
    assert main(["check", str(library)]) == code
    assert capsys.readouterr().out == out


def _capped(library: str, cap: int) -> str:
    """Return ``library``, whose own listing takes a parcel to book of at most ``cap`` grams."""
    path = Path(library) / "tools.json"
    listing = json.loads(path.read_text(encoding="utf-8"))
    [booking] = [tool for tool in listing["tools"] if tool["name"] == "book_return"]
    booking["inputSchema"]["properties"]["weight_g"]["maximum"] = cap
    path.write_text(json.dumps(listing), encoding="utf-8")
    return library


@pytest.mark.parametrize("command", ["plan", "critique", "stubs", "run"])
def test_a_command_reading_a_server_s_tools_names_where_they_part_from_the_library(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """A plan a person read over the library's bound is another over the server's."""
    library = _library(tmp_path)
    assert main(["plan", library, "--task", "settle a parcel", "--json"]) == 0
    program = tmp_path / "program.py"
    program.write_text(json.loads(capsys.readouterr().out)[0]["program"], encoding="utf-8")
    argv = {
        "plan": ["plan", library, "--task", "settle a parcel", "--json"],
        "critique": ["critique", library, "--task", "settle a parcel", str(program), "--json"],
        "stubs": ["stubs", library],
        "run": ["run", library, *SETTLE, "--json"],
    }[command] + ["--server", SERVER]
    code = main(argv)
    alike = capsys.readouterr()
    assert alike.err == ""
    _capped(library, 10000)
    assert main(argv) == code
    parted = capsys.readouterr()
    assert parted.out == alike.out
    [drift] = parted.err.splitlines()
    assert drift.startswith(f"{library}: tool book_return: the server's listing admits ")
    assert drift.endswith(" library's input refuses: a proxy given the library refuses the call")
    # A library that lists no tool is written to be read over a server's.
    listing = json.loads((Path(library) / "tools.json").read_text(encoding="utf-8"))
    (Path(library) / "tools.json").write_text(json.dumps(listing | {"tools": []}), encoding="utf-8")
    assert main(argv) == code
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("command", ["plan", "check", "run"])
def test_a_library_refused_starts_no_server(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    library = _library(tmp_path)
    listing = json.loads((Path(library) / "tools.json").read_text(encoding="utf-8"))
    listing["tools"].append(listing["tools"][0])
    (Path(library) / "tools.json").write_text(json.dumps(listing), encoding="utf-8")
    asked = SETTLE if command == "run" else []
    assert main([command, library, *asked, "--server", "no-such-command"]) == 2
    assert capsys.readouterr().err == f"{library}: tools.json lists two tools named 'find_parcel'\n"


def test_no_text_of_a_server_s_writes_more_than_its_line_of_a_screen(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = _library(tmp_path, errorTexts={"find_parcel": {"type": "string"}})
    assert main(["run", library, *RETURN, "--server", f"{SERVER} --clears"]) == 1
    printed = capsys.readouterr()
    assert r"its error: \u001b[2Jno parcel\nstrong; 2 of 2 links proven" in printed.out.splitlines()
    assert "\x1b" not in printed.out + printed.err
    listing = json.loads((Path(library) / "tools.json").read_text(encoding="utf-8"))
    listing["tools"].append({"name": "\x1b[2J\x1b[8m", "inputSchema": {"type": "object"}})
    (Path(library) / "tools.json").write_text(json.dumps(listing), encoding="utf-8")
    assert main(["check", library, "--server", SERVER]) == 0
    *_, noted = capsys.readouterr().out.splitlines()
    assert noted.startswith(r"note: tool \u001b[2J\u001b[8m: the library lists it, and the server")


def test_plan_prints_a_program_as_its_lines_and_all_else_a_line_each(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = Path(_library(tmp_path))
    tasks = json.loads((library / "tasks.json").read_text(encoding="utf-8"))
    for task in tasks["tasks"]:
        task["name"] = task["name"].replace(" ", "\n")
    (library / "tasks.json").write_text(json.dumps(tasks), encoding="utf-8")
    assert main(["plan", str(library), "--task", "return\na\nparcel"]) == 0
    printed = capsys.readouterr().out.splitlines()
    assert printed[0] == r"## return\na\nparcel"
    assert "c1 = find_parcel(tracking=tracking)" in printed


def test_a_name_or_a_reason_writes_no_more_than_its_line_of_a_screen(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Privileges name the tools a server named, and a rule's reason may be of several lines."""
    old, new = tmp_path / "old.json", tmp_path / "new.json"
    clears = "\x1b[2Jwalk"
    old.write_text(json.dumps({clears: [[1, 0, {"to": {"const": "ann"}}, 0]]}), encoding="utf-8")
    new.write_text(json.dumps({clears: [[1, 0, {}, 0]]}), encoding="utf-8")
    assert main(["privileges", str(old), str(new)]) == 1
    assert capsys.readouterr().out.startswith(r"\u001b[2Jwalk: expansion, allowing ")
    library = Path(_library(tmp_path))
    policies = json.loads((library / "policies.json").read_text(encoding="utf-8"))
    for policy in policies["policies"]:
        policy["reason"] = "freight is dear\nask first"
    (library / "policies.json").write_text(json.dumps(policies), encoding="utf-8")
    program = tmp_path / "program.py"
    program.write_text(
        "c1 = find_parcel(tracking=tracking)\n"
        "c2 = book_freight_return("
        "parcel_id=c1.parcel.parcel_id, state='delivered', weight_g=20001)\n"
        "return c2\n",
        encoding="utf-8",
    )
    held = "settle a parcel, freight approved first"
    assert main(["critique", str(library), "--task", held, str(program)]) == 1
    assert r"freight is dear\nask first" in capsys.readouterr().out


def test_check_notes_where_a_live_server_s_listing_parts_from_the_library(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = Path(_library(tmp_path))
    listing = json.loads((library / "tools.json").read_text(encoding="utf-8"))
    [booking] = [tool for tool in listing["tools"] if tool["name"] == "book_return"]
    booking["inputSchema"]["properties"]["weight_g"]["maximum"] = 10000
    listing["tools"].append({"name": "stop", "inputSchema": {"type": "object"}})
    (library / "tools.json").write_text(json.dumps(listing), encoding="utf-8")
    assert main(["check", str(library), "--server", SERVER]) == 0
    *_, booked, stopped = capsys.readouterr().out.splitlines()
    admits, refuses = "note: tool book_return: the server's listing admits ", ", which the"
    assert booked.startswith(admits)
    assert booked.endswith(" library's input refuses: a proxy given the library refuses the call")
    shown = json.loads(booked.removeprefix(admits).split(refuses)[0])
    assert 10000 < shown["weight_g"] <= 20000
    assert stopped == (
        "note: tool stop: the library lists it, and the server lists no tool of that name"
        " valgebra reads: a proxy given the library does not serve it"
    )
    assert main(["check", str(library), "--server", SERVER, "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    drifted = [f"note: {f['where']}: {f['finding']}" for f in found if f["kind"] == "drift"]
    assert drifted == [booked, stopped]
    assert main(["check", str(library)]) == 0
    assert "the server" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "named",
    [
        ["open_claim"],
        {"open_claim": True},
        {"open_claim": {}},
        {"open_claim": {"form": 1}},
        {"open_claim": {"text": {}}},
    ],
    ids=["a-list", "a-flag", "nothing-asked", "a-form-no-schema", "another-mode"],
)
def test_a_library_maps_each_tool_to_the_form_and_the_urls_its_server_may_ask(
    tmp_path: Path, named: object
) -> None:
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": [], "forwardsElicitation": named}), encoding="utf-8"
    )
    refused = (
        "^tools.json: 'forwardsElicitation' maps a tool's name to the JSON Schema of its 'form',"
        " its 'url' or both, not "
    )
    with pytest.raises(TypeError, match=refused):
        forwards_elicitation(tmp_path)
    asking = {"open_claim": CLAIMING, "confirm": {"form": {"type": "object"}, "url": True}}
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": [], "forwardsElicitation": asking}), encoding="utf-8"
    )
    assert forwards_elicitation(tmp_path) == asking


def test_the_proxy_serves_no_call_over_a_library_naming_a_format_valgebra_does_not_assert(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A format valgebra does not assert would bound no URL: the library is refused."""
    served: list[dict[str, Any]] = []

    async def serving(_: Client, **rules: Any) -> None:
        served.append(rules)

    monkeypatch.setattr(proxy, "serve", serving)
    anywhere = {"open_claim": {"url": {"type": "string", "format": "made-up"}}}
    library = _library(tmp_path, forwardsElicitation=anywhere)
    assert main(["proxy", "--server", SERVER, "--library", library]) == 2
    assert capsys.readouterr().err == (
        f"{library}: tools.json: 'forwardsElicitation': open_claim: keyword 'format' holds "
        "'made-up', which is not asserted here\n"
    )
    assert served == []


def _strict(text: str) -> Any:
    """Read JSON text, and refuse the ``Infinity`` and ``NaN`` Python reads and JSON lacks."""

    def refuse(word: str) -> Any:
        message = f"{word} is no JSON"
        raise ValueError(message)

    return json.loads(text, parse_constant=refuse)


def test_no_infinity_is_written_as_json() -> None:
    with pytest.raises(ValueError, match="not JSON compliant"):
        cli._json({"x": math.inf})


def test_a_json_document_holds_no_infinity_a_schema_lists(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A listing may hold `1e999`, which Python reads as an infinity: the document leaves it out as
    a counterexample and as an example of a stop, and the text says what the program may hold."""

    def tool(name: str, given: object, returned: object) -> dict[str, Any]:
        fields = {"inputSchema": given, "outputSchema": returned}
        return {
            "name": name,
            **{
                key: {"type": "object", "properties": {"x": held}, "required": ["x"]}
                for key, held in fields.items()
            },
        }

    listing = {
        "tools": [
            tool("read", {"type": "string"}, {"enum": [1, "far"]}),
            tool("walk", {"type": "number", "maximum": 5}, {"type": "boolean"}),
        ]
    }
    (tmp_path / "tools.json").write_text(
        json.dumps(listing).replace('"far"', "1e999"), encoding="utf-8"
    )
    task = {"name": "walk", "inputs": {"o": {"type": "string"}}, "goal": {"type": "boolean"}}
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": [task]}), encoding="utf-8")
    program = tmp_path / "program.py"
    program.write_text("c1 = read(x=o)\nc2 = walk(x=c1.x)\nreturn c2.x\n", encoding="utf-8")
    argv = ["critique", str(tmp_path), "--task", "walk", str(program)]
    assert main([*argv, "--json"]) == 1
    document = _strict(capsys.readouterr().out)
    [link] = [link for link in document["links"] if link["verdict"] == "refuted"]
    assert (link["claim"], link["counterexample"]) == ("c1.x <= walk.x", [])
    assert any("inf lies outside" in note for note in document["notes"])
    assert main(["plan", str(tmp_path), "--json"]) == 0
    [row] = _strict(capsys.readouterr().out)
    assert row["strong"] is False
    assert [stop["examples"] for stop in row["uncovered"]] == [[]]


@pytest.mark.parametrize(
    ("condition", "witness"),
    [
        ({"type": "number"}, sys.float_info.max),
        ({"enum": [1003, 1e999]}, 1003),
    ],
    ids=["unbounded", "listed"],
)
def test_a_wider_privilege_is_shown_by_a_call_json_writes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], condition: object, witness: object
) -> None:
    for name, held in (("old", {"type": "number", "maximum": 1000}), ("new", condition)):
        (tmp_path / name).write_text(
            json.dumps({"pay": [[1, 0, {"amount": held}, 0]]}), encoding="utf-8"
        )
    argv = ["privileges", str(tmp_path / "old"), str(tmp_path / "new"), "--json"]
    assert main(argv) == 1
    [row] = _strict(capsys.readouterr().out)
    assert row["witness"] == [{"amount": witness}]


def test_a_command_stopped_at_the_keyboard_says_so_and_exits_as_a_shell_reads_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def stopped(*_: Any) -> Any:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "read_library", stopped)
    assert main(["plan", PARCELS]) == 130
    assert capsys.readouterr() == ("", "interrupted\n")


_ID = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
_ANSWER = {"type": "object", "properties": {"yes": {"type": "boolean"}}}
_SENT = {"from": "asked", "tool": "send", "to": "sent"}
_NAMED = {"type": "object", "properties": {"id": {"const": "a"}}, "required": ["id"]}
_YES = {"properties": {"yes": {"const": True}}}
#: What a library's rules say, by a policy's steps or a flow rule's changes, and each line on them.
RULED: dict[str, tuple[list[dict[str, Any]], dict[str, Any], list[str]]] = {
    "each may fire": (
        [{"from": "in", "tool": "ask", "arguments": _NAMED, "to": "asked"}, _SENT],
        {},
        [],
    ),
    "a hint no tool sets": (
        [
            {"from": "in", "tool": "ask", "to": "asked"},
            {"from": "asked", "hint": "readOnlyHint", "to": "sent"},
        ],
        {},
        [
            "policy p, transition 1 (asked -> sent): reads readOnlyHint, which no tool sets",
            "policy p: no transition that can fire reaches a bad or pending state",
        ],
    ),
    "an answer lacking the key": (
        [
            {"from": "in", "tool": "ask", "result": _YES, "to": "asked"},
            _SENT | {"from": "in"},
        ],
        {},
        [
            (
                "note: policy p, transition 0 (in -> asked): a result of ask may leave out yes, "
                "and meets its guard on it without it: "
                '`"required": ["yes"]` in the guard asks for it'
            )
        ],
    ),
    "a set taking every value": (
        [{"from": "in", "tool": "ask", "to": "asked"}, _SENT],
        {"endorsed": {"type": "string"}},
        ["flow f: the endorsed set holds everything send.id takes"],
    ),
}


@pytest.mark.parametrize(("steps", "flow", "said"), RULED.values(), ids=RULED)
def test_the_proxy_says_at_its_start_what_check_finds_on_a_rule_it_holds(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    steps: list[dict[str, Any]],
    flow: dict[str, Any],
    said: list[str],
) -> None:
    """No task is held to either rule, which `check` says, and a proxy holds each all the same."""
    served: list[dict[str, Any]] = []

    async def serving(_: Client, **rules: Any) -> None:
        served.append(rules)

    monkeypatch.setattr(proxy, "serve", serving)
    listed = [
        {"name": "ask", "inputSchema": _ID, "outputSchema": _ANSWER},
        {"name": "send", "inputSchema": _ID},
    ]
    policy = {"name": "p", "initial": "in", "bad": ["sent"], "per": None, "transitions": steps}
    rule = {"name": "f", "sources": ["ask"], "sink": {"tool": "send", "argument": "id"}, **flow}
    for name, held in (("tools", listed), ("policies", [policy]), ("flows", [rule])):
        (tmp_path / f"{name}.json").write_text(json.dumps({name: held}), encoding="utf-8")
    assert main(["proxy", "--server", SERVER, "--library", str(tmp_path)]) == 0
    told = capsys.readouterr()
    lines = [*said, f"rules {digest(tmp_path)}"]
    assert (told.out, told.err.splitlines()) == ("", [f"{tmp_path}: {line}" for line in lines])
    [rules] = served
    assert rules["digest"] == digest(tmp_path)
    main(["check", str(tmp_path)])
    checked = capsys.readouterr().out.splitlines()
    unheld = [f"{rule}: no task is held to it" for rule in ("policy p", "flow f")]
    assert set(unheld) <= set(checked)
    rules = [line for line in checked if line.startswith(("policy", "flow", "note: policy"))]
    assert [line for line in rules if line not in unheld] == said


@pytest.mark.parametrize(
    ("argv", "says"),
    [
        (["critique", PARCELS, "--task", "return a parcel", "none.py"], "none.py: No such"),
        (["critique", PARCELS, "--task", "return a parcel", "latin.py"], "latin.py: 'utf-"),
        (["privileges", "none.json", "held.json"], "none.json: No such"),
        (["privileges", "held.json", "none.json"], "none.json: No such"),
    ],
    ids=["no-program", "no-text", "no-older-policy", "no-newer-policy"],
)
def test_a_file_that_cannot_be_read_is_named_in_a_line_and_is_no_verdict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], argv: list[str], says: str
) -> None:
    (tmp_path / "latin.py").write_bytes(b"# caf\xe9\n")
    (tmp_path / "held.json").write_text("{}", encoding="utf-8")
    # A path is told in the platform's own spelling, `\\` on Windows.
    here = [str(tmp_path / one) if one.endswith((".py", ".json")) else one for one in argv]
    assert main(here) == 2
    (line,) = capsys.readouterr().err.splitlines()
    assert line.startswith(str(tmp_path / says))


@pytest.mark.parametrize("given", ["[1]", "null", "{", ""], ids=["a-list", "null", "cut", "empty"])
def test_the_inputs_of_a_run_are_one_json_object(
    capsys: pytest.CaptureFixture[str], given: str
) -> None:
    with pytest.raises(SystemExit) as stopped:
        main(["run", PARCELS, "--task", "x", "--server", "unused", "--inputs", given])
    assert stopped.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        f"valgebra-planning run: error: argument --inputs: a JSON object, not {given}"
    )


def test_a_command_starts_where_python_keeps_no_docstring() -> None:
    entry = "from valgebra_planning.cli import main; raise SystemExit(main())"
    shown = subprocess.run(  # noqa: S603 - this interpreter, this package
        [sys.executable, "-OO", "-c", entry, "--help"],
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    assert "The command line: plan a library's tasks" in shown.stdout


@pytest.mark.parametrize("absent", ["mcp", "mcp.client.oauth", "httpx2"])
@pytest.mark.parametrize("asked", [["proxy"], ["check", PARCELS]], ids=["proxy", "check"])
def test_a_command_that_asks_a_server_names_the_extra_it_lacks(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    asked: list[str],
    absent: str,
) -> None:
    """A command that asks none runs without it."""
    package = sys.modules["valgebra_planning"]
    # Each is loaded by now, so the test puts it back: one it alone loaded would stay, and hold
    # another copy of `servers` than the tests past it patch.
    for module in (_sessions, servers, proxy):
        monkeypatch.delitem(sys.modules, module.__name__)
        monkeypatch.delattr(package, module.__name__.rpartition(".")[2])
    monkeypatch.setitem(sys.modules, absent, None)
    assert main([*asked, "--server", "robot"]) == 2
    assert capsys.readouterr().err == (
        "a command that asks a server needs the mcp extra: install valgebra-planning[mcp]\n"
    )
    assert main(["check", PARCELS]) == 0


def test_a_module_missing_from_no_extra_and_an_error_of_the_system_are_raised(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def absent(*_: Any, **__: Any) -> Any:
        raise ModuleNotFoundError(name="robot_driver")

    def closed(*_: Any, **__: Any) -> Any:
        raise BrokenPipeError(32, "Broken pipe")

    for fault, raised in ((absent, ModuleNotFoundError), (closed, BrokenPipeError)):
        monkeypatch.setattr("valgebra_planning.cli.read_library", fault)
        with pytest.raises(raised):
            main(["check", PARCELS])
