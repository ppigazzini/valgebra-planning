"""Plan every task of the regression corpus, run each program on drawn worlds; write or check them.

The corpus is the package's examples and the libraries `tests/data/corpus` holds, each a
`tools.json` and a `tasks.json` whose inputs are one object schema, as valplan writes them. A task's
row says whether a program was found and is strong, how many of its links the verifier proves, and
on how many of `WORLDS` worlds a run of it returns with nothing broken: a world takes each input
from the cut's witnesses that lie in its set, every other world and each in turn, or draws it from
its schema, and draws each tool's answer from its output schema; the runner holds every call to its
contract. Each input and each tool's k-th call draws from a stream of its own, seeded by the world,
so two programs meet the same answers from a tool whatever else each calls, and each draw reads
every object's keys in sorted order, so no order a listing writes moves one. A witness is the value
a cell was shown inhabited by, a ticket's id or a tier's name, which a drawn string almost never is.
A count over drawn worlds shows a loss and never proves coverage; a task losing its program, a
proven link or a world is a regression, and `--check` names it before any other difference.

    uv run --no-sync python tools/regressions.py
    uv run --no-sync python tools/regressions.py --json docs/studies/regressions.json
    uv run --no-sync python tools/regressions.py --check docs/studies/regressions.json
    uv run --no-sync python tools/regressions.py --against /tmp/last1

`--against` reads the corpus in an environment holding another release, the last one PyPI
serves, and names each task the tree reads worse than it.
"""

from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from valgebra_jsonschema.sample import Sampler

from valgebra_planning.contracts import Contract, Task, read_contract, read_task
from valgebra_planning.library import read_library
from valgebra_planning.planner import plan
from valgebra_planning.run import run
from valgebra_planning.verify import verify

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES = ("parcels", "bookings", "robot-skills")
CORPUS = ROOT / "tests" / "data" / "corpus"
#: The worlds each program is run on, and the calls and tests a path may take.
WORLDS = 96
DEPTH = 6
FORMAT = 1
#: The kinds of program from the best down: losing a place is a regression.
KINDS = ("strong", "weak", "none")

Rules = dict[str, Any]


def _example(name: str) -> tuple[Mapping[str, Contract], list[tuple[Task, Rules]]]:
    """Return an example's tools and each task with the rules it is planned under."""
    library = read_library(ROOT / "examples" / name)
    tasks = []
    for problem in library.problems:
        rules: Rules = {
            "depth": problem.depth or DEPTH,
            "errors": problem.errors,
            "policies": list(problem.policies),
            "flows": list(problem.flows),
            "types": problem.types,
        }
        tasks.append((problem.task, rules))
    return library.tools, tasks


def _listing(directory: Path) -> tuple[Mapping[str, Contract], list[tuple[Task, Rules]]]:
    """Return a corpus library's tools and tasks, each input a property its object requires."""
    tools = json.loads((directory / "tools.json").read_text(encoding="utf-8"))["tools"]
    contracts = {tool["name"]: read_contract(tool) for tool in tools}
    specs = json.loads((directory / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    tasks = []
    for spec in specs:
        inputs = spec["inputs"]
        held = {name: inputs["properties"][name] for name in inputs.get("required", [])}
        tasks.append((read_task(spec["name"], held, spec["goal"]), {"depth": DEPTH}))
    return contracts, tasks


def libraries() -> list[tuple[str, Mapping[str, Contract], list[tuple[Task, Rules]]]]:
    """Return every library of the corpus, named, with its tools and its tasks."""
    found = [(name, *_example(name)) for name in EXAMPLES]
    found += [(path.name, *_listing(path)) for path in sorted(CORPUS.iterdir()) if path.is_dir()]
    return found


def _sorted(root: object, schema: object) -> tuple[object, object]:
    """Return ``root`` and ``schema`` with every object's keys in sorted order.

    A seeded draw consumes its stream in the order an object lists its keys, which a listing's
    author chooses and the schema's meaning does not hold: drawn from the sorted copy, a world is
    the same whatever order the listing writes. ``schema`` is the copy of the object ``root``
    holds, found by identity, so its references resolve in the copy as in the original.
    """
    copies: dict[int, object] = {}

    def copy(node: object) -> object:
        if isinstance(node, dict):
            copied = {key: copy(node[key]) for key in sorted(node)}
            copies[id(node)] = copied
            return copied
        if isinstance(node, list):
            return [copy(item) for item in node]
        return node

    copied_root = copy(root)
    return copied_root, copies.get(id(schema)) or copy(schema)


def _draw(root: object, schema: object, rng: random.Random) -> list[Any]:
    """Return one value drawn from ``schema``, read in the root it sits in, keys in sorted order."""
    copied_root, copied = _sorted(root, schema)
    return Sampler(copied_root, rng).draw(copied, 1)


def _answering(contract: Contract, world: str) -> Callable[..., Any]:
    """Return a tool answering each call with a value drawn from its output schema.

    Its k-th call in a world draws from a stream of its own, seeded by the world, the tool and
    k: two programs calling the tool meet the same answers whatever else each calls, so a count
    of worlds compares what they reach, not the order they draw in.
    """
    whole = contract.result()
    made = 0

    def call(**_: Any) -> Any:
        nonlocal made
        rng = random.Random(f"{world} {contract.name} {made}")
        made += 1
        drawn = _draw(whole.root, whole.schema, rng)
        return drawn[0] if drawn else None

    return call


def worlds(
    program: Any,
    contracts: Mapping[str, Contract],
    task: Task,
    rules: Rules,
    count: int,
    witnesses: Sequence[Any] = (),
) -> int:
    """Return on how many of ``count`` drawn worlds a run of ``program`` returns, nothing broken."""
    ruled = {key: rules[key] for key in ("policies", "flows") if rules.get(key)}
    returned = 0
    for world in range(count):
        seed = f"{task.name} {world}"
        inputs = {}
        for var, slots in sorted(task.held.items()):
            rng = random.Random(f"{seed} {var}")
            fitting = [value for value in witnesses if slots[0].values.is_valid(value)]
            if world % 2 and fitting:
                inputs[var] = fitting[(world // 2) % len(fitting)]
                continue
            drawn = _draw(slots[0].root, slots[0].schema, rng)
            if not drawn:
                break
            inputs[var] = drawn[0]
        else:
            tools = {name: _answering(contract, seed) for name, contract in contracts.items()}
            returned += run(program, contracts, task, inputs, tools, **ruled).ok
    return returned


def _witnesses(found: Any) -> list[Any]:
    """Return each cell's witness, the value it was shown inhabited by, in the cut's order."""
    return [value for cell in found.abstraction.cells for value in cell.witness]


def study(count: int = WORLDS) -> dict[str, Any]:
    """Return the corpus's rows: each task's program, its proven links and its worlds."""
    rows = []
    for name, contracts, tasks in libraries():
        for task, rules in tasks:
            planned = {key: value for key, value in rules.items() if value is not None}
            found = plan(contracts, task, **planned)
            row: dict[str, Any] = {"library": name, "task": task.name, "program": "none"}
            row |= {"links": 0, "proven": 0, "worlds": 0}
            if found.program is not None:
                checked = verify(
                    found.program,
                    contracts,
                    task,
                    errors=rules.get("errors", False),
                    policies=rules.get("policies", ()),
                    flows=rules.get("flows", ()),
                )
                row |= {
                    "program": "strong" if found.strong else "weak",
                    "links": len(checked.links),
                    "proven": checked.count("proven"),
                    "worlds": worlds(
                        found.program, contracts, task, rules, count, _witnesses(found)
                    ),
                }
            rows.append(row)
    return {"format": FORMAT, "worlds": count, "rows": rows}


def compared(before: dict[str, Any], after: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Return the regressions from ``before`` to ``after``, and every other difference."""
    old = {(r["library"], r["task"]): r for r in before["rows"]}
    new = {(r["library"], r["task"]): r for r in after["rows"]}
    worse, other = [], []
    for key in sorted(old.keys() | new.keys()):
        a, b = old.get(key), new.get(key)
        where = f"{key[0]}: {key[1]}"
        if a is None or b is None:
            other.append(f"{where}: {'added' if a is None else 'removed'}")
            continue
        losses = []
        if KINDS.index(b["program"]) > KINDS.index(a["program"]):
            losses.append(f"program {a['program']} -> {b['program']}")
        if b["proven"] < a["proven"]:
            losses.append(f"proven links {a['proven']} -> {b['proven']}")
        if b["worlds"] < a["worlds"]:
            losses.append(f"worlds {a['worlds']} -> {b['worlds']} of {after['worlds']}")
        if losses:
            worse.append(f"{where}: {', '.join(losses)}")
        elif a != b:
            moved = [f"{k} {a[k]} -> {b[k]}" for k in sorted(a) if a[k] != b.get(k)]
            other.append(f"{where}: {', '.join(moved)}")
    return worse, other


def _against(environment: Path, count: int) -> dict[str, Any]:
    """Return the corpus's rows as an environment holding another release reads them."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "rows.json"
        python = environment / "bin" / "python"
        command = [str(python), "-s", "-P", str(Path(__file__).resolve()), "--json", str(out)]
        subprocess.run(  # noqa: S603 - this tool, under the interpreter it was asked for
            [*command, "--worlds", str(count)], cwd="/", check=True
        )
        return json.loads(out.read_text(encoding="utf-8"))


def main(argv: list[str]) -> int:
    """Write, check or compare the corpus's rows."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--json", type=Path)
    group.add_argument("--check", type=Path)
    group.add_argument("--against", type=Path)
    parser.add_argument("--worlds", type=int, default=WORLDS)
    args = parser.parse_args(argv)
    result = study(args.worlds)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        return 0
    if args.check or args.against:
        if args.check:
            before = json.loads(args.check.read_text(encoding="utf-8"))
        else:
            before = _against(args.against, args.worlds)
        worse, other = compared(before, result)
        for line in worse:
            print(f"regression: {line}")
        for line in other:
            print(f"moved: {line}")
        if args.check and (worse or other):
            print(f"\nthe counts differ from {args.check}")
            return 1
        return 1 if worse else 0
    for row in result["rows"]:
        print(json.dumps(row))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
