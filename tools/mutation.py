"""Run mutmut over the package, or over the functions a diff changed; ratchet its survivors.

A mutant is the package with one operator, constant or branch changed, and the suite catches it
where a test fails on it. Equivalent mutants exist and no procedure tells them all apart, so the
gate asks for no survivor more, never for none: `tools/mutation_baseline.json` holds the survivors
accepted, each by its identity, its function, the lines its mutation changes and its place among
the function's mutants changing the same, never by a line number that moves with code around it.

    uv run --no-sync python tools/mutation.py --report mutation.json
    uv run --no-sync python tools/mutation.py --diff origin/main --report mutation.json
    uv run --no-sync python tools/mutation.py --gate mutation.json
    uv run --no-sync python tools/mutation.py --gate mutation.json --new-only
    uv run --no-sync python tools/mutation.py --record mutation.json

A sweep of the whole package is gated in both directions: a survivor the baseline does not
accept, and an accepted one no mutant answers to, which a test now catches or a change removed,
each fails it. A sweep of a diff's functions holds a part of the mutants alone, so `--new-only`
reads the first direction. Exit 0: the ratchet holds; 1: it does not; 2: it could not run, no
report, no baseline, one another release recorded, or a mutant left unjudged, which proves
nothing either way. `[tool.mutmut]` in `pyproject.toml` names what is swept and how.
"""

from __future__ import annotations

import argparse
import ast
import fnmatch
import json
import re
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = "valgebra_planning"
BASELINE = ROOT / "tools" / "mutation_baseline.json"
FORMAT = 1
#: The release the baseline is read against: another one numbers and writes its mutants apart.
TOOL = "mutmut 3.9.0"
#: How mutmut names each mutant's outcome. A mutant the suite fails on, times out on or crashes
#: on, or the type check refuses, behaves otherwise than the code; one the suite passes on, or
#: that no test reaches, survives; one mutmut skips is no mutant. Any other is left unjudged.
CAUGHT = frozenset({"killed", "timeout", "segfault", "caught by type check"})
SURVIVED = frozenset({"survived", "no tests"})
IGNORED = frozenset({"skipped"})
_NUMBERED = re.compile(r"__mutmut_\d+$")
#: What runs mutmut. mcp's stdio client sends a server's stderr to the stream `sys.stderr` held
#: when it was imported, and mutmut swaps the streams as it collects and runs the suite: imported
#: there, mcp held a stream closed by the time a test started a server, and every mutant was left
#: unjudged. Imported first, it holds this process's stderr, as a command run by hand does.
_SWEEP = """
import mcp.client.stdio
from mutmut.__main__ import cli

cli()
"""
#: What reads each mutant's outcome and a survivor's change, in the interpreter that swept: the
#: tester is the mutation group's alone, which the type check's environment does not hold.
_READ = """
import json, sys
from mutmut.mutation.data import SourceFileMutationData
from mutmut.mutation.diff_apply import get_diff_for_mutant
from mutmut.stats import status_by_exit_code
from mutmut.utils.file_utils import walk_mutatable_files

survived = set(sys.argv[1:])
found = []
for path in walk_mutatable_files():
    data = SourceFileMutationData(path=path)
    data.load()
    for name, code in data.exit_code_by_key.items():
        status = status_by_exit_code[code]
        change = get_diff_for_mutant(name, path=data.path) if status in survived else ""
        found.append({"name": name, "file": str(path), "status": status, "change": change})
json.dump(found, sys.stdout)
"""


def changed_functions(source: str, lines: Iterable[int], module: str) -> set[str]:
    """Return the mutmut name of each function and method of ``source`` a changed line lies in.

    mutmut mutates a module's functions and its classes' methods, a nested function inside the
    one holding it, and names them `x_name` and `xǁClassǁname`; a decorator is its function's.
    """
    changed = set(lines)
    found: set[str] = set()
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if changed.intersection(_span(node)):
                found.add(f"{module}.x_{node.name}")
        elif isinstance(node, ast.ClassDef):
            found.update(
                f"{module}.xǁ{node.name}ǁ{inner.name}"
                for inner in node.body
                if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef))
                and changed.intersection(_span(inner))
            )
    return found


def _span(node: ast.FunctionDef | ast.AsyncFunctionDef) -> range:
    first = min([node.lineno, *(decorator.lineno for decorator in node.decorator_list)])
    return range(first, (node.end_lineno or node.lineno) + 1)


def _changed_lines(base: str) -> dict[str, set[int]]:
    """Return the lines of each package file the diff from ``base``'s merge base changed."""
    # git on the PATH, over the ref the caller names, which git reads as a ref and no more.
    diff = subprocess.run(  # noqa: S603
        ["git", "diff", "--unified=0", f"{base}...HEAD", "--", f"{PACKAGE}/"],  # noqa: S607
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    found: dict[str, set[int]] = {}
    path = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            path = None if line == "+++ /dev/null" else line.removeprefix("+++ b/")
        elif line.startswith("@@") and path is not None:
            # `+start,count`: a hunk removing lines alone names the line after them.
            start, _, count = line.split(" ")[2].removeprefix("+").partition(",")
            first, many = int(start), int(count or "1")
            found.setdefault(path, set()).update(range(first, first + max(many, 1)))
    return found


def selected(base: str | None) -> list[str] | None:
    """Return the name patterns of the mutants to run: every one, or a diff's functions'."""
    if base is None:
        return None
    patterns: list[str] = []
    for path, lines in sorted(_changed_lines(base).items()):
        source = ROOT / path
        if not path.endswith(".py") or not source.exists():
            continue
        module = path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")
        functions = changed_functions(source.read_text(encoding="utf-8"), lines, module)
        patterns += [f"{name}__mutmut_*" for name in sorted(functions)]
    return patterns


def run(report: Path, base: str | None) -> int:
    """Run mutmut over the package, or a diff's functions, and write what each mutant did."""
    patterns = selected(base)
    if patterns == []:
        report.write_text(json.dumps(_report([])) + "\n", encoding="utf-8")
        print(f"the diff from {base} changes no function of the package: no mutant to run")
        return 0
    # mutmut and this interpreter from this environment, on the checkout: no input names either.
    swept = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _SWEEP, "run", *(patterns or [])], cwd=ROOT, check=False
    )
    read = subprocess.run(  # noqa: S603
        [sys.executable, "-c", _READ, *sorted(SURVIVED)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if read.returncode:
        print(read.stderr)
        return read.returncode
    mutants = json.loads(read.stdout)
    if patterns is not None:
        mutants = [m for m in mutants if any(fnmatch.fnmatchcase(m["name"], p) for p in patterns)]
    report.write_text(json.dumps(_report(mutants), indent=1) + "\n", encoding="utf-8")
    return swept.returncode


def _report(mutants: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {"format": FORMAT, "tool": TOOL, "mutants": list(mutants)}


def _change(diff: str) -> str:
    """Return the lines a mutant's diff removes and adds, as `removed -> added`."""
    body = [line for line in diff.splitlines() if not line.startswith(("---", "+++", "@@"))]
    removed = " / ".join(line[1:].strip() for line in body if line.startswith("-"))
    added = " / ".join(line[1:].strip() for line in body if line.startswith("+"))
    return f"{removed} -> {added}"


def identities(report: Mapping[str, Any], statuses: Iterable[str]) -> set[str]:
    """Return each mutant of ``statuses`` by its function, change and place among alike ones.

    Two mutants of one function changing the same, the two `or` of one condition, are told
    apart by their order, mutmut's numbering, so accepting one accepts no other.
    """
    wanted = frozenset(statuses)
    seen: dict[tuple[str, str], int] = {}
    found: set[str] = set()
    for mutant in sorted(report.get("mutants", []), key=_order):
        if mutant.get("status") not in wanted:
            continue
        function = _NUMBERED.sub("", str(mutant.get("name", "")))
        alike = (function, _change(str(mutant.get("change", ""))))
        seen[alike] = seen.get(alike, 0) + 1
        found.add(f"{mutant.get('file')} :: {alike[0]} :: {alike[1]} #{seen[alike]}")
    return found


def _order(mutant: Mapping[str, Any]) -> tuple[str, int]:
    name = str(mutant.get("name", ""))
    number = re.search(r"__mutmut_(\d+)$", name)
    return _NUMBERED.sub("", name), int(number[1]) if number else 0


def unread(report: Mapping[str, Any]) -> set[str]:
    """Return each outcome the report names that the gate does not read."""
    known = CAUGHT | SURVIVED | IGNORED
    return {str(m.get("status")) for m in report.get("mutants", []) if m.get("status") not in known}


def gate(report: Mapping[str, Any], accepted: set[str], *, new_only: bool) -> tuple[int, list[str]]:
    """Return the ratchet's exit code and its lines for ``report`` against ``accepted``."""
    if strange := unread(report):
        return 2, [f"outcome the gate does not read: {status}" for status in sorted(strange)]
    survivors = identities(report, SURVIVED)
    lines = [f"new survivor: {one}" for one in sorted(survivors - accepted)]
    if not new_only:
        stale = sorted(accepted - survivors)
        lines += [f"accepted survivor no mutant answers to: {one}" for one in stale]
    caught = sum(m.get("status") in CAUGHT for m in report.get("mutants", []))
    lines.append(
        f"{caught} caught, {len(survivors)} survived, {len(survivors & accepted)} accepted"
    )
    return (1 if len(lines) > 1 else 0), lines


def _read(path: Path) -> dict[str, Any] | None:
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return found if isinstance(found, dict) else None


def _recorded(path: Path, document: Mapping[str, Any]) -> str | None:
    """Return why a file is no report or baseline of this release's, or None where it is one."""
    if document.get("format") != FORMAT:
        return f"{path} is in no format this gate reads"
    if document.get("tool") != TOOL:
        return f"{path} was written with {document.get('tool')}, and the sweep runs {TOOL}"
    return None


def main(argv: list[str]) -> int:
    """Run a sweep, gate one, or record its survivors as the baseline."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--report", type=Path, help="run a sweep and write its report there")
    action.add_argument("--gate", type=Path, help="gate a sweep's report against the baseline")
    action.add_argument(
        "--record", type=Path, help="write a whole sweep's survivors as the baseline"
    )
    parser.add_argument("--diff", help="sweep the functions changed since this git ref alone")
    parser.add_argument("--new-only", action="store_true", help="read new survivors alone")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    args = parser.parse_args(argv)
    if args.report is not None:
        return run(args.report, args.diff)
    path = args.gate or args.record
    report = _read(path)
    if report is None:
        print(f"no report at {path}: the sweep did not run")
        return 2
    if (why := _recorded(path, report)) is not None:
        print(why)
        return 2
    if args.record is not None:
        survivors = sorted(identities(report, SURVIVED))
        recorded = {"format": FORMAT, "tool": TOOL, "survivors": survivors}
        args.baseline.write_text(json.dumps(recorded, indent=2) + "\n", encoding="utf-8")
        print(f"{len(survivors)} survivors recorded in {args.baseline}")
        return 0
    baseline = _read(args.baseline)
    if baseline is None:
        print(f"no baseline at {args.baseline}: record one from a whole sweep with --record")
        return 2
    if (why := _recorded(args.baseline, baseline)) is not None:
        print(why)
        return 2
    code, lines = gate(report, set(baseline.get("survivors", [])), new_only=args.new_only)
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
