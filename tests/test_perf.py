"""The cases `tools/perf.py` counts run, and the performance page names code and tests that are."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import perf

from valgebra_planning import planner as loaded

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs" / "performance.md").read_text(encoding="utf-8")
#: A private name, or a class's, as the page writes one.
NAMED = re.compile(r"`(_[a-zA-Z_]+(?:\.[a-z_]+)?|[A-Z][A-Za-z]+\.[a-z_]+)`")
#: What cachegrind prints of a run.
PRINTED = "==7== Cachegrind\n==7== \n==7== I refs:        1,234,567\n"


def test_a_count_is_read_off_what_cachegrind_prints() -> None:
    assert perf.instructions(PRINTED) == 1234567
    assert perf.instructions("==7== Process terminating with SIGILL\n") is None


@pytest.mark.parametrize("case", perf.CASES)
def test_each_case_runs(case: str) -> None:
    """A case of a task no program meets, or of no example, would count nothing."""
    source = perf.program(case)
    assert (source is None) == case.startswith("import:")
    assert perf.workload(case, source)() is not None


def test_an_import_is_counted_of_every_module_it_loads_and_leaves_those_loaded_before() -> None:
    before = {name: module for name, module in sys.modules.items() if "valgebra_planning" in name}
    again = perf.workload("import:planner", None)()
    assert vars(again)["Block"] is not vars(loaded)["Block"]
    after = {name: module for name, module in sys.modules.items() if "valgebra_planning" in name}
    assert after == before
    assert vars(sys.modules["valgebra_planning"])["planner"] is loaded


def test_the_edited_programs_are_the_same_each_time_and_most_are_refuted() -> None:
    source = perf.program("mistakes:parcels:1") or ""
    assert perf.edited(source, 60) == perf.edited(source, 60)
    verified = perf.workload("mistakes:parcels:1", source)()
    assert isinstance(verified, list)
    refuted = [one for one in verified if one.count("refuted")]
    assert len(verified) > perf.MISTAKES // 2
    assert len(refuted) > len(verified) // 2


def _answering(monkeypatch: pytest.MonkeyPatch, code: int = 0) -> list[dict[str, Any]]:
    """Answer each run perf.py starts with ``code`` and a count its calls raise; return them all."""
    runs: list[dict[str, Any]] = []

    def run(command: list[str], **given: Any) -> subprocess.CompletedProcess[str]:
        calls = int(command[command.index("--run") + 2])
        printed = PRINTED.replace("1,234,567", f"{900 + 7 * calls:,}")
        runs.append({"command": command, **given})
        return subprocess.CompletedProcess(command, code, "", printed)

    monkeypatch.setattr(perf.subprocess, "run", run)
    return runs


def test_a_release_reads_the_examples_unpacked_beside_it(tmp_path: Path) -> None:
    """A key a rule gained since is one no older release reads, so it counts on its own library."""
    assert perf.examples(tmp_path) == perf.EXAMPLES
    (tmp_path / "examples").mkdir()
    assert perf.examples(tmp_path) == tmp_path / "examples"


def test_a_call_is_the_difference_of_two_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    _answering(monkeypatch)
    here = Path()
    assert perf.counted(here, "verify:parcels:0", here, first=False) == 7
    assert perf.counted(here, "plan:parcels:0", here, first=True) == 7
    monkeypatch.setattr(perf, "executed", lambda *_: None)
    assert perf.counted(here, "verify:parcels:0", here, first=False) is None


@pytest.mark.parametrize("more", [0, -7])
def test_a_run_of_more_calls_that_executes_no_more_is_no_count(
    monkeypatch: pytest.MonkeyPatch, more: int
) -> None:
    _answering(monkeypatch)
    monkeypatch.setattr(perf, "executed", lambda _python, _case, calls, _source: 900 + more * calls)
    assert perf.counted(Path(), "verify:parcels:0", Path(), first=False) is None


def test_both_runs_of_a_count_read_the_bytecode_a_run_before_them_wrote(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Another program run in the environment would write it between the two."""
    runs = _answering(monkeypatch)
    here = Path()
    assert perf.counted(here, "gate:robot-skills:9", here, first=True) == 7
    assert ["valgrind" in run["command"] for run in runs] == [False, True, True]
    assert ["PYTHONDONTWRITEBYTECODE" in run["env"] for run in runs] == [False, True, True]
    assert int(runs[0]["command"][runs[0]["command"].index("--run") + 2]) == 1
    _answering(monkeypatch, code=1)
    monkeypatch.setattr(perf, "executed", lambda _python, _case, calls, _source: calls)
    assert perf.counted(here, "gate:robot-skills:9", here, first=True) is None


def test_the_two_runs_of_a_count_differ_in_their_call_count_alone_in_as_many_digits(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Counts of two lengths lay the heap out apart, and the setup then costs the two runs apart."""
    runs = _answering(monkeypatch)
    here = Path()
    assert perf.counted(here, "gate:robot-skills:9", here, first=False) == 7
    assert perf.counted(here, "plan:parcels:0", here, first=True) == 7
    few, many, none, one = [run["command"] for run in runs if "valgrind" in run["command"]]
    assert [a for a, b in zip(few, many, strict=True) if a != b] == ["000005"]
    assert [b for a, b in zip(few, many, strict=True) if a != b] == ["000015"]
    assert [a for a, b in zip(none, one, strict=True) if a != b] == ["000000"]
    assert [b for a, b in zip(none, one, strict=True) if a != b] == ["000001"]


def test_a_run_collects_what_the_setup_left_before_its_first_call(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A collection inside the first call would walk start-up's objects, which no call made."""
    source = tmp_path / "0.txt"
    source.write_text("return 1\n", encoding="utf-8")
    done: list[str] = []

    def workload(case: str, text: str | None) -> Any:
        done.append(f"{case} {text!r}")
        return lambda: done.append("call")

    monkeypatch.setattr(perf, "workload", workload)
    monkeypatch.setattr(perf.gc, "collect", lambda: done.append("collect"))
    assert perf.main(["--run", "render:parcels:0", "000002", "--program", str(source)]) == 0
    assert done == ["render:parcels:0 'return 1\\n'", "collect", "call", "call"]


def test_a_row_reads_each_environment_against_the_first() -> None:
    assert perf.row("verify:parcels:0", [200, 50, None]).split() == [
        "verify:parcels:0",
        "200",
        "0.25",
        "no",
        "count",
    ]


def test_each_case_named_is_counted_and_printed_in_turn(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    def executed(python: Path, case: str, calls: int, source: Path) -> int | None:
        assert source.read_text(encoding="utf-8") == perf.program(case)
        if case == "stubs:bookings:0":
            return None
        return 100 * calls if tmp_path in python.parents else 50 * calls

    monkeypatch.setattr(perf.shutil, "which", lambda _: "valgrind")
    _answering(monkeypatch)
    monkeypatch.setattr(perf, "executed", executed)
    cases = ["verify:parcels:1", "render:bookings:0"]
    assert perf.main(["--against", str(tmp_path), *cases]) == 0
    head, *lines = capsys.readouterr().out.splitlines()
    assert head.split() == ["case", tmp_path.name, "the", "tree"]
    assert [line.split() for line in lines] == [[case, "100", "0.50"] for case in cases]
    assert perf.main(["--jobs", "1", "stubs:bookings:0", "verify:parcels:1"]) == 2
    assert "stubs:bookings:0 could not be counted" in capsys.readouterr().out


def test_without_valgrind_no_count_is_taken(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(perf.shutil, "which", lambda _: None)
    assert perf.main([]) == 2
    assert "valgrind is not on PATH" in capsys.readouterr().out


def _sources(folder: str) -> str:
    return "\n".join(
        path.read_text(encoding="utf-8") for path in sorted((ROOT / folder).glob("*.py"))
    )


def test_every_test_the_performance_page_names_is_one() -> None:
    named = set(re.findall(r"`(test_\w+)`", PAGE))
    assert named
    assert named <= set(re.findall(r"^(?:async )?def (test_\w+)", _sources("tests"), re.MULTILINE))


def test_every_name_the_performance_page_gives_is_defined() -> None:
    source = _sources("valgebra_planning")
    named = set(NAMED.findall(PAGE))
    assert {"_Walk.holds", "Slot.below", "_PAIRS"} <= named
    for name in named:
        owner, _, last = name.rpartition(".")
        assert not owner or re.search(rf"^class {owner}\b", source, re.MULTILINE), name
        defined = rf"^\s*(?:(?:async )?def|class) {last}\b|^\s*{last}\b\s*(?::|=)"
        assert re.search(defined, source, re.MULTILINE), name


def test_no_function_builds_a_parametrized_type() -> None:
    """`set[str]()` asks `typing` for the type at each call: an annotation costs nothing."""
    built = [
        f"{path.name}:{call.lineno}"
        for path in sorted((ROOT / "valgebra_planning").glob("*.py"))
        for function in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(function, ast.FunctionDef | ast.AsyncFunctionDef)
        for call in ast.walk(function)
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Subscript)
    ]
    assert built == []
