"""The mutation ratchet's reading of a sweep: what survives, is accepted, or cannot be read."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import mutation

FILE = "valgebra_planning/codemode.py"
STUB = "valgebra_planning.codemode.x_stub"


def _mutant(name: str, status: str, removed: str = "", added: str = "") -> dict[str, Any]:
    change = (
        f"--- {FILE}\n+++ {FILE}\n@@ -3,1 +3,1 @@\n-    {removed}\n+    {added}" if removed else ""
    )
    return {"name": name, "file": FILE, "status": status, "change": change}


SWEPT = mutation._report(
    [
        _mutant(f"{STUB}__mutmut_3", "survived", "a or b", "a and b"),
        _mutant(f"{STUB}__mutmut_1", "killed"),
        _mutant(f"{STUB}__mutmut_2", "survived", "a or b", "a and b"),
        _mutant(f"{STUB}__mutmut_9", "no tests", 'x = " = ..."', 'x = "XX = ...XX"'),
        _mutant("valgebra_planning.codemode.x_stubs__mutmut_1", "timeout"),
    ]
)


def test_a_survivor_is_named_by_its_function_its_change_and_its_place_among_alike() -> None:
    # Two mutants of `stub` change one condition alike: mutmut's numbering orders them, and a
    # survivor's name holds no line, which code around it moves.
    assert mutation.identities(SWEPT, mutation.SURVIVED) == {
        f"{FILE} :: {STUB} :: a or b -> a and b #1",
        f"{FILE} :: {STUB} :: a or b -> a and b #2",
        f'{FILE} :: {STUB} :: x = " = ..." -> x = "XX = ...XX" #1',
    }
    moved = json.loads(json.dumps(SWEPT).replace("@@ -3,1 +3,1 @@", "@@ -40,1 +40,1 @@"))
    assert mutation.identities(moved, mutation.SURVIVED) == mutation.identities(
        SWEPT, mutation.SURVIVED
    )


def test_a_survivor_the_baseline_does_not_accept_fails_the_gate_and_a_timeout_is_caught() -> None:
    accepted = {
        f"{FILE} :: {STUB} :: a or b -> a and b #1",
        f"{FILE} :: {STUB} :: a or b -> a and b #2",
    }
    code, lines = mutation.gate(SWEPT, accepted, new_only=False)
    assert code == 1
    assert lines[:-1] == [f'new survivor: {FILE} :: {STUB} :: x = " = ..." -> x = "XX = ...XX" #1']
    assert lines[-1] == "2 caught, 3 survived, 2 accepted"
    every = mutation.identities(SWEPT, mutation.SURVIVED)
    assert mutation.gate(SWEPT, every, new_only=False)[0] == 0


def test_an_accepted_survivor_no_mutant_answers_to_fails_a_whole_sweep_and_no_diff_s() -> None:
    # A whole sweep reads every mutant, so an entry none answers to is one a test now catches;
    # a diff's sweep reads a part of them, and an entry outside it is absent by construction.
    stale = mutation.identities(SWEPT, mutation.SURVIVED) | {
        f"{FILE} :: {STUB} :: a < b -> a <= b #1"
    }
    code, lines = mutation.gate(SWEPT, stale, new_only=False)
    assert code == 1
    assert (
        lines[0]
        == f"accepted survivor no mutant answers to: {FILE} :: {STUB} :: a < b -> a <= b #1"
    )
    assert mutation.gate(SWEPT, stale, new_only=True)[0] == 0


@pytest.mark.parametrize("status", ["not checked", "suspicious", "check was interrupted by user"])
def test_a_mutant_left_unjudged_is_no_verdict(status: str) -> None:
    unjudged = mutation._report([_mutant(f"{STUB}__mutmut_1", status)])
    assert mutation.gate(unjudged, set(), new_only=False) == (
        2,
        [f"outcome the gate does not read: {status}"],
    )


def test_a_diff_names_the_functions_and_methods_its_lines_lie_in() -> None:
    # A changed line in a nested function is its holder's, a decorator its function's, and a
    # class's own lines, outside any method, name nothing mutmut mutates.
    source = (
        "def plain():\n"  # 1
        "    def inner():\n"  # 2
        "        return 1\n"  # 3
        "    return inner\n"  # 4
        "@decorated\n"  # 5
        "def wrapped():\n"  # 6
        "    return 2\n"  # 7
        "class Holder:\n"  # 8
        "    size = 3\n"  # 9
        "    def method(self):\n"  # 10
        "        return 4\n"  # 11
    )
    named = mutation.changed_functions(source, {3, 5, 9, 11}, "valgebra_planning.m")
    assert named == {
        "valgebra_planning.m.x_plain",
        "valgebra_planning.m.x_wrapped",
        "valgebra_planning.m.xǁHolderǁmethod",
    }
    assert mutation.changed_functions(source, {9}, "valgebra_planning.m") == set()


def test_no_report_another_release_and_no_baseline_each_leave_the_gate_unrun(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    report = tmp_path / "mutation.json"
    baseline = tmp_path / "baseline.json"
    assert mutation.main(["--gate", str(report)]) == 2
    report.write_text(json.dumps({**SWEPT, "tool": "mutmut 3.8.0"}), encoding="utf-8")
    assert mutation.main(["--gate", str(report), "--baseline", str(baseline)]) == 2
    report.write_text(json.dumps(SWEPT), encoding="utf-8")
    assert mutation.main(["--gate", str(report), "--baseline", str(baseline)]) == 2
    assert mutation.main(["--record", str(report), "--baseline", str(baseline)]) == 0
    assert mutation.main(["--gate", str(report), "--baseline", str(baseline)]) == 0
    recorded = json.loads(baseline.read_text(encoding="utf-8"))
    assert recorded["survivors"] == sorted(mutation.identities(SWEPT, mutation.SURVIVED))
    printed = capsys.readouterr().out
    assert "the sweep did not run" in printed
    assert "was written with mutmut 3.8.0, and the sweep runs mutmut 3.9.0" in printed
    assert "record one from a whole sweep with --record" in printed
