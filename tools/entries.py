"""Ask each Fixed and Security entry of the changelog of a release, as the entry words it.

Such an entry says what this release does and what the last one did. Its probe in
`tests/entry_probes.py` holds both as answers to one question, with a control the two releases
answer alike.

    uv run --no-sync python tools/entries.py --against /tmp/last1
    uv run --no-sync python tools/entries.py --served /tmp/vp

`--against` takes an environment holding the last release, and asks it every entry above that
release's section, which it answers as the entry says it did. `--served` takes one holding a
release an index serves, and asks it the entries of its own section, which it answers as they say
it does. Each names an entry without one probe, and each answer the entry does not give, and then
exits 1.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
from collections.abc import Iterable, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
from entry_probes import PROBES, Probe

ROOT = Path(__file__).resolve().parent.parent

#: The headings of the changelog's subsections whose entries say what the last release did.
CORRECTING = ("Fixed", "Security")


def recorded(changelog: str) -> dict[str, list[str]]:
    """Return the Fixed and Security entries of each section, by its name, the newest first."""
    found: dict[str, list[str]] = {}
    section: list[str] = []
    keep = False
    for line in changelog.splitlines():
        if line.startswith("## ["):
            section = found.setdefault(line.removeprefix("## [").split("]")[0], [])
            keep = False
        elif line.startswith("### "):
            keep = line.removeprefix("### ").strip() in CORRECTING
        elif keep and line.startswith("- "):
            section.append(line.removeprefix("- "))
        elif keep and line.startswith("  "):
            section[-1] += f" {line.strip()}"
        elif line:
            keep = False
    return found


def paired(
    entries: Iterable[str], probes: Sequence[Probe]
) -> tuple[list[tuple[str, Probe]], list[str]]:
    """Return each entry one probe opens as, with it, and every entry none or several do."""
    pairs, left = [], []
    for entry in entries:
        named = [probe for probe in probes if entry.startswith(probe.entry)]
        if len(named) == 1:
            pairs.append((entry, named[0]))
        else:
            left.append(entry)
    return pairs, left


def answer(probe: Probe, case: object) -> Any:
    """Return what the installed package answers, as the JSON value a probe's answers are."""
    try:
        with contextlib.redirect_stdout(sys.stderr):
            given = probe.question(case)
    except Exception as error:  # noqa: BLE001 - a release may end in any error, and the entry names it
        return f"raises {type(error).__name__}"
    return json.loads(json.dumps(given))


def answers() -> dict[str, Any]:
    """Return the installed release, and what it answers each probe's case and control."""
    asked = {
        probe.entry: [answer(probe, probe.case), answer(probe, probe.control)] for probe in PROBES
    }
    return {"release": version("valgebra-planning"), "answers": asked}


def of(environment: Path) -> dict[str, Any]:
    """Return `answers` as an environment holding another release gives them."""
    command = [str(environment / "bin" / "python"), "-s", "-P", str(Path(__file__).resolve())]
    ran = subprocess.run(  # noqa: S603 - this tool, under the interpreter it was asked for
        [*command, "--answers"], cwd="/", check=True, stdout=subprocess.PIPE, encoding="utf-8"
    )
    return json.loads(ran.stdout)


def differing(read: dict[str, Any], changelog: str, *, served: bool) -> tuple[int, list[str]]:
    """Return how many entries were asked of the release ``read``, and a line for each problem."""
    sections, release = recorded(changelog), read["release"]
    if release not in sections:
        return 0, [f"the changelog holds no section of {release}"]
    names = list(sections)
    asked = [release] if served else names[: names.index(release)]
    entries = [entry for name in asked for entry in sections[name]]
    pairs, left = paired(entries, PROBES)
    lines = [f"{entry[:72]}...: not one probe opens as this entry" for entry in left]
    for _, probe in pairs:
        said = [probe.now if served else probe.then, probe.alike]
        for which, given, told in zip(
            ("case", "control"), read["answers"][probe.entry], said, strict=True
        ):
            if given != told:
                lines.append(
                    f"{probe.entry}: {release} answers the {which} {json.dumps(given)}, "
                    f"where the probe says {json.dumps(told)}"
                )
    return len(entries), lines


def main(argv: list[str]) -> int:
    """Print each entry a release does not answer as it is worded; return 1 where one is."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--against", type=Path, help="an environment holding the last release")
    group.add_argument("--served", type=Path, help="an environment holding a release served")
    group.add_argument("--answers", action="store_true", help="print this environment's answers")
    args = parser.parse_args(argv)
    if args.answers:
        print(json.dumps(answers()))
        return 0
    read = of(args.served or args.against)
    changelog = (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
    asked, lines = differing(read, changelog, served=args.served is not None)
    for line in lines:
        print(line)
    print(f"{asked} entries asked of {read['release']}: {len(lines)} problems")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
