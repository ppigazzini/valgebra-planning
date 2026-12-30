"""Count the instructions a call takes, in this tree and in other environments, under cachegrind.

    uv run --no-sync python tools/perf.py
    uv run --no-sync python tools/perf.py --against /tmp/last1 verify:parcels:2 plan:bookings:0
    uv run --no-sync python tools/perf.py --first --against /tmp/last1

A case names a function, an example and one of its tasks, as ``verify:parcels:2``; with none named,
each of ``CASES`` is counted. ``--against`` names an environment holding a release and its
examples, as `docs/dev/releasing.md` makes one, and each count is read against the first named. A
count is the difference of two runs of the case, so start-up and the reading of the library cancel:
the instructions of one call among many on one library, or, with ``--first``, of the first call on
contracts just read. The two runs are given their call counts in as many digits, ``DIGITS``, so they
lay the heap out alike up to the first call counted. A run of the case before the two writes the
bytecode both read: an environment just installed holds none, and another program running in it
writes some between them, so one run would compile the modules the other reads, 1,200 M
instructions of them. Each collects what the setup left before its first call, so a collection
inside a call walks no object of start-up, and one version installed or editable, beside few
packages or many, counts alike. The hash seed is fixed, so a count is the machine's and the
interpreter's, and load does not move it: ten readings of a case lie within 0.04% of each other,
eight made at once or one, the address layout random or fixed. ``--jobs`` runs are made at once, by
default half the processors. It sees no cache and no branch, so a claim about time is read as a
time.

``mistakes`` verifies ``MISTAKES`` programs, each the planned one with lines edited, most of them
refuted: what a critic reads most. ``gate`` holds one call and its result to a task's policies, as
the proxy does, in a session that named ``NAMED`` objects before it. ``timed`` holds them to
`TIMED`, one yes for every object, and ``timed_each`` to one for each of `TIMED_EACH`. ``refused``
holds to the gate a call whose arguments are each null. ``run`` runs the planned program on tools
that answer at once, so what it counts is the run's own checks. ``import:cli`` imports a module of
the package again, and each module of the package it loads, from the bytecode, which no call after
the first shows. Needs valgrind, and an interpreter built for no newer processor than it simulates,
as uv's are. Exits 2 where a count cannot be taken.
"""

from __future__ import annotations

import argparse
import functools
import gc
import importlib
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from valgebra_planning._valgebra import Sampler
from valgebra_planning.codemode import stubs
from valgebra_planning.contracts import Contract, Task
from valgebra_planning.critic import ProgramError, critique, read_program
from valgebra_planning.library import read_library
from valgebra_planning.meaning import findings
from valgebra_planning.planner import plan
from valgebra_planning.policy import Monitor, Policy, read_policy
from valgebra_planning.program import Block, render
from valgebra_planning.run import run
from valgebra_planning.verify import verify

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
CASES = (
    *(f"verify:parcels:{task}" for task in range(8)),
    "verify:bookings:0",
    "mistakes:parcels:1",
    "critique:parcels:0",
    "critique:parcels:2",
    "critique:bookings:0",
    "critique:robot-skills:0",
    "read_program:parcels:0",
    "render:parcels:0",
    "stubs:parcels:0",
    "plan:parcels:0",
    "plan:parcels:2",
    "plan:parcels:3",
    "plan:bookings:0",
    "plan:robot-skills:9",
    "verify:robot-skills:9",
    "findings:parcels:0",
    "findings:bookings:0",
    "findings:robot-skills:0",
    "gate:robot-skills:9",
    "timed:robot-skills:9",
    "timed_each:robot-skills:9",
    "refused:parcels:0",
    "refused:robot-skills:9",
    "run:parcels:2",
    "run:robot-skills:9",
    "import:cli",
    "import:planner",
    "import:proxy",
)
#: What the name of a module of the package starts with.
BELOW = "valgebra_planning."
#: How many programs with lines edited `mistakes` verifies.
MISTAKES = 60
#: How many draws of its tools' answers `run` looks for a return in.
DRAWS = 1000
#: How many objects the session `gate` calls in asked about before.
NAMED = 1000
#: How many objects `timed_each` asked about before: under a lapse a call copies each one's state.
TIMED_EACH = 100
#: A yes that lasts for longer than any count takes, so a state is held under its lapse and none is
#: met.
TIMED = {
    "name": "a yes lasts",
    "initial": "unasked",
    "bad": ["violated"],
    "transitions": [
        *(
            {
                "from": held,
                "tool": "confirm_with_user",
                "result": {"properties": {"confirmed": {"const": True}}, "required": ["confirmed"]},
                "to": "yes",
            }
            for held in ("unasked", "yes")
        ),
        {"from": "unasked", "tool": "grasp", "to": "violated"},
        {"from": "yes", "after_s": 1e6, "to": "unasked"},
    ],
}
#: The two call counts a count is the difference of, by the function.
CALLS = {"plan": (1, 3), "findings": (2, 6), "mistakes": (1, 2), "render": (20, 60)}
#: The digits a run is given its call count in. A count in fewer digits is a string of another size,
#: so its run lays the heap out apart from the other's, and the work before the first call, which
#: the difference cancels, costs the two runs apart.
DIGITS = 6
IREFS = re.compile(r"I\s+refs:\s+([\d,]+)")


def edited(source: str, count: int) -> list[str]:
    """Return ``count`` programs, each ``source`` with a line's fields and a line's test edited."""
    rng = random.Random(0)
    lines = source.split("\n")
    fields = sorted(set(re.findall(r"\.([a-z_]+)", source)))
    found = []
    for _ in range(count):
        edit = list(lines)
        at = rng.randrange(len(edit))
        edit[at] = re.sub(r"\.[a-z_]+\b(?!\()", lambda _: f".{rng.choice(fields)}", edit[at])
        at = rng.randrange(len(edit))
        edit[at] = re.sub(r" in \w+\.\w+:", f" in ({rng.randrange(400)}, 'lost'):", edit[at])
        found.append("\n".join(edit))
    return found


def gated(
    tools: Mapping[str, Contract], policies: Sequence[Policy], named: int = NAMED
) -> Callable[[], object]:
    """Return one call held to the policies with its result, in a session of ``named`` others."""
    # The proxy's module reads the `mcp` extra, which no other case needs.
    from valgebra_planning.proxy import Gate  # noqa: PLC0415 - as the line above says

    gate = Gate(tools, [Monitor(policy) for policy in policies], [])

    def asked(which: int) -> list[str | None]:
        call = {"object_id": f"obj_{which}", "action": "grasp"}
        refused = gate.before("confirm_with_user", call)
        return [refused, gate.after("confirm_with_user", {"confirmed": True}, call)]

    for which in range(named):
        asked(which)
    return lambda: asked(0)


def refused(tools: Mapping[str, Contract]) -> Callable[[], object]:
    """Return a call of the first tool with null for each argument, as a gate refuses it."""
    # As in `gated`: no other case needs the `mcp` extra.
    from valgebra_planning.proxy import Gate  # noqa: PLC0415 - as the line above says

    gate = Gate(tools, [], [])
    tool, contract = next(iter(tools.items()))
    given = dict.fromkeys(slot.path[0] for slot in contract.arguments)
    return lambda: gate.before(tool, given)


def answered(
    program: Block, tools: Mapping[str, Contract], task: Task, rules: Mapping[str, Any]
) -> Callable[[], object]:
    """Return a run of ``program`` on tools each answering one value, the first drawn it returns on.

    A value is drawn from the set a tool's schema or the task's declares, by a fixed seed. Raises
    `LookupError` where the program returns on none of ``DRAWS`` draws.
    """
    given = {
        var: next(slot for slot in slots if slot.path == ()) for var, slots in task.held.items()
    }
    named = {name: contract for name, contract in tools.items() if contract.returns is not None}

    def answering(value: Any) -> Callable[..., Any]:
        return lambda **_: value

    for seed in range(DRAWS):
        rng = random.Random(seed)

        def drawn(slot: Any, rng: random.Random = rng) -> Any:
            return rng.choice(Sampler(slot.root, rng).draw(slot.schema, 8))

        inputs = {var: drawn(slot) for var, slot in given.items()}
        made = {name: answering(drawn(contract.result())) for name, contract in named.items()}
        call = functools.partial(run, program, tools, task, inputs, made, **rules)
        if call().ok:
            return call
    message = f"the program returns on none of {DRAWS} draws"
    raise LookupError(message)


def examples(environment: Path) -> Path:
    """Return the examples an environment reads: its release's where it holds them, or the tree's.

    A library here may name what a release does not read, as a new key of a rule.
    """
    own = environment / "examples"
    return own if own.is_dir() else EXAMPLES


def workload(case: str, source: str | None) -> Callable[[], object]:
    """Return the call a case names, on a library read here; ``source`` is the program it reads."""
    if case.startswith("import:"):
        return imported(case.partition(":")[2])
    function, example, task = case.split(":")
    library = read_library(examples(Path(sys.prefix)) / example)
    problem = library.problems[int(task)]
    rules: dict[str, Any] = {
        "policies": problem.policies,
        "flows": problem.flows,
        "errors": problem.errors,
        "postconditions": library.postconditions,
    }
    depth: dict[str, Any] = {} if problem.depth is None else {"depth": problem.depth}

    def read(text: str) -> Any:
        try:
            return read_program(text)
        except ProgramError:
            return None

    programs = [] if source is None else [read(source)]
    if function == "mistakes" and source is not None:
        programs = [found for text in edited(source, MISTAKES) if (found := read(text)) is not None]

    def verified() -> object:
        return [verify(program, library.tools, problem.task, **rules) for program in programs]

    calls: dict[str, Callable[[], object]] = {
        "verify": verified,
        "mistakes": verified,
        "critique": lambda: critique(source or "", library.tools, problem.task, **rules),
        "read_program": lambda: read_program(source or ""),
        "render": lambda: render(programs[0]),
        "stubs": lambda: stubs(library.tools),
        "plan": lambda: plan(library.tools, problem.task, **depth, **rules),
        "program": lambda: plan(library.tools, problem.task, **depth, **rules).program,
        "findings": lambda: findings(library),
    }
    if function in {"gate", "timed", "timed_each"}:
        timed = {**TIMED, "per": "object_id"} if function == "timed_each" else TIMED
        policies = problem.policies if function == "gate" else [read_policy(timed)]
        return gated(library.tools, policies, TIMED_EACH if function == "timed_each" else NAMED)
    if function == "refused":
        return refused(library.tools)
    if function == "run":
        held = {name: rule for name, rule in rules.items() if name != "errors"}
        return answered(programs[0], library.tools, problem.task, held)
    return calls[function]


def imported(module: str) -> Callable[[], object]:
    """Return an import of ``module`` that finds no module of the package loaded.

    The modules loaded before are put back after it, so a process holds one class of each name.
    """
    package, name = importlib.import_module("valgebra_planning"), f"valgebra_planning.{module}"

    def again() -> object:
        named = dict(vars(package))
        held = {one: sys.modules.pop(one) for one in [*sys.modules] if one.startswith(BELOW)}
        try:
            return importlib.import_module(name)
        finally:
            for one in [one for one in sys.modules if one.startswith(BELOW)]:
                del sys.modules[one]
            sys.modules.update(held)
            vars(package).clear()
            vars(package).update(named)

    return again


def program(case: str) -> str | None:
    """Return the text of the program the planner finds for a case's task, if it finds one."""
    if case.startswith("import:"):
        return None
    _, example, task = case.split(":")
    found = workload(f"program:{example}:{task}", None)()
    return render(found) if isinstance(found, Block) else None


def instructions(text: str) -> int | None:
    """Return the instructions a run of cachegrind says it executed, or None."""
    found = IREFS.search(text)
    return None if found is None else int(found[1].replace(",", ""))


def ran(
    python: Path, case: str, calls: int, source: Path, *under: str, **environment: str
) -> subprocess.CompletedProcess[str]:
    """Run a case ``calls`` times in an environment of its own, the command ``under`` before it."""
    # Keep this script's folder and the working directory off the path: the environment's package
    # is the one counted.
    script = str(Path(__file__).resolve())
    worker = [str(python), "-s", "-P", script, "--run", case, f"{calls:0{DIGITS}}"]
    return subprocess.run(  # noqa: S603 - this tool, under the interpreter it was asked for
        [*under, *worker, "--program", str(source)],
        env={"PATH": "/usr/bin:/bin", "PYTHONHASHSEED": "0", **environment},
        cwd="/",
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )


def executed(python: Path, case: str, calls: int, source: Path) -> int | None:
    """Return the instructions ``python`` executes over ``calls`` calls of a case, or None."""
    command = ["valgrind", "--tool=cachegrind", "--cache-sim=no", "--cachegrind-out-file=/dev/null"]
    run = ran(python, case, calls, source, *command, PYTHONDONTWRITEBYTECODE="1")
    return instructions(run.stderr) if run.returncode == 0 else None


def counted(python: Path, case: str, source: Path, *, first: bool) -> int | None:
    """Return the instructions one call of a case takes, or None where none could be counted.

    A run of more calls that executes no more is no count of them: the two did other work apart.
    """
    low, high = (0, 1) if first else CALLS.get(case.partition(":")[0], (5, 15))
    # Write the bytecode both runs read, that of a module the call itself imports included.
    if ran(python, case, 1, source).returncode != 0:
        return None
    few = executed(python, case, low, source)
    many = executed(python, case, high, source)
    if few is None or many is None or many <= few:
        return None
    return (many - few) // (high - low)


def row(case: str, counts: Sequence[int | None]) -> str:
    """Return a case's line: the first environment's count, and each other's against it."""
    base = counts[0]
    cells = [f"{case:<24}", f"{base:>14,}" if base is not None else f"{'no count':>14}"]
    for count in counts[1:]:
        read = None if base is None or count is None else count / base
        cells.append(f"{'no count' if read is None else f'{read:.2f}':>10}")
    return "".join(cells)


def worker(case: str, calls: int, source: Path) -> None:
    """Run a case ``calls`` times."""
    text = source.read_text(encoding="utf-8")
    call = workload(case, text or None)
    # Leave the calls no object of the setup for a collection inside them to walk.
    gc.collect()
    for _ in range(calls):
        call()


def main(argv: list[str]) -> int:
    """Count the cases named, or each, in this tree and in the environments named."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases", nargs="*", default=[])
    parser.add_argument("--against", type=Path, action="append", default=[])
    parser.add_argument("--first", action="store_true")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 1) // 2))
    parser.add_argument("--run", nargs=2, metavar=("CASE", "CALLS"), help=argparse.SUPPRESS)
    parser.add_argument("--program", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.run:
        worker(args.run[0], int(args.run[1]), args.program)
        return 0
    if shutil.which("valgrind") is None:
        print("perf: valgrind is not on PATH")
        return 2
    pythons = [*(env.absolute() / "bin" / "python" for env in args.against), Path(sys.executable)]
    names = [*(env.name for env in args.against), "the tree"]
    print(f"{'case':<24}{names[0]:>14}" + "".join(f"{name:>10}" for name in names[1:]))
    cases = args.cases or CASES
    with tempfile.TemporaryDirectory() as folder, ThreadPoolExecutor(args.jobs) as pool:
        runs = []
        for at, case in enumerate(cases):
            source = Path(folder) / f"{at}.txt"
            source.write_text(program(case) or "", encoding="utf-8")
            runs.append(
                [pool.submit(counted, env, case, source, first=args.first) for env in pythons]
            )
        for case, counting in zip(cases, runs, strict=True):
            counts = [future.result() for future in counting]
            print(row(case, counts), flush=True)
            if None in counts:
                print(f"perf: {case} could not be counted in every environment")
                pool.shutdown(cancel_futures=True)
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
