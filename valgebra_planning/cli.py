"""The command line: plan a library's tasks, or critique a program written for one.

    valgebra-planning plan LIBRARY [--task NAME] [--depth N] [--server SERVER] [--json]
    valgebra-planning critique LIBRARY --task NAME PROGRAM [--server SERVER] [--json]
    valgebra-planning run LIBRARY --task NAME --inputs JSON --server SERVER [--depth N]
        [--timeout S] [--max-timeout S] [--json]
    valgebra-planning check LIBRARY [--server SERVER] [--json]
    valgebra-planning privileges OLD NEW [--library LIBRARY] [--json]
    valgebra-planning stubs LIBRARY [--server SERVER]
    valgebra-planning proxy --server SERVER [--library LIBRARY] [--timeout S] [--max-timeout S]
        [--http HOST:PORT --resource URL --issuer URL --verifier MODULE:NAME [--scope S]...
        [--origin ORIGIN]...]

``LIBRARY`` is a directory `valgebra_planning.library.read_library` reads. ``plan`` prints each
task's program and its verification; it exits 1 when a task gets no program. ``critique`` reads a
program written in Python, verifies it under the task's rules and prints what is not proven; it
exits 1 when the program is not accepted. ``run`` plans a task and runs the program against a
live server, failing closed; it exits 1 when the run does not return a value inside the goal, and
130 or 143 when Ctrl-C or a termination signal stopped it, what the run left pending printed.
``check`` lists every specification that holds vacuously and exits 1 when it finds one.
``privileges`` compares two privilege policies in Progent's format and exits 1 unless the new one
narrows the old for every tool it names; it notes each call the new one allows that its author
likely does not mean, with ``--library`` reading what the library's tools take. ``proxy``
serves an MCP server over stdio in front of ``SERVER``, holding every call to the contracts and
to the library's policies and flow rules; with ``--http`` it serves Streamable HTTP to every
client holding a token issued for ``--resource`` by ``--issuer``, which the verifier
``MODULE:NAME`` reads.
``stubs`` prints the tools as typed Python stubs, their schemas in their docstrings, for a model
to write a program against.
``SERVER`` is a URL or a command starting a stdio server; its tools replace ``tools.json``, and
it needs the ``mcp`` extra. A command is split as a POSIX shell splits it, on Windows as well, so
a path holding a backslash or a space is quoted. Each command that takes it takes ``--server-env
NAME[=VALUE]``, repeatable, a variable of the environment a command is started with, and
``--server-token-env NAME``, the variable holding the token a URL is asked with. With ``--json``
each prints one JSON document. A command Ctrl-C stops exits 130.
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import sys
from collections.abc import Callable, Coroutine, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar

from valgebra_planning.codemode import stubs
from valgebra_planning.contracts import FINITE, Contract, unwritable
from valgebra_planning.critic import ProgramError, critique
from valgebra_planning.library import (
    Library,
    Problem,
    after_violation,
    asserts_format,
    error_texts,
    forwards_elicitation,
    non_text_blocks,
    preempts,
    read_library,
    reads_closed,
    refusal_texts,
    settles,
)
from valgebra_planning.meaning import drifts, findings
from valgebra_planning.planner import DEPTH, Plan, plan
from valgebra_planning.privilege import (
    Rule,
    allowed,
    describe,
    notes,
    read_privileges,
    updates,
)
from valgebra_planning.program import render
from valgebra_planning.vacuity import UNHELD, Finding, vacuities
from valgebra_planning.verify import Verification, verify

if TYPE_CHECKING:
    from valgebra_planning.run import Run

_T = TypeVar("_T")

#: The exit statuses of a command Ctrl-C stopped and of a run SIGTERM did, as a shell reads each:
#: 128 and the signal's number, 2 and 15.
_INTERRUPTED, _TERMINATED = 130, 143


def _json(rows: Any) -> str:
    """Return ``rows`` as JSON text, which writes no infinity (RFC 8259, §6)."""
    return json.dumps(rows, indent=2, allow_nan=False)


def _written(values: Iterable[Any]) -> list[Any]:
    """Return the values JSON text writes: a schema may list an infinity, which it does not."""
    return [value for value in values if FINITE.is_valid(value)]


def _links(checked: Verification) -> list[dict[str, Any]]:
    return [
        {
            "where": link.where,
            "claim": link.claim,
            "verdict": link.verdict,
            "counterexample": _written(link.counterexample),
            "assumed": list(link.assumed),
        }
        for link in checked.links
    ]


def _planned(
    library: Library, problem: Problem, depth: int | None = None
) -> tuple[dict[str, Any], Plan]:
    """Return a problem's row, its program verified, and the plan the row reads.

    The depth is ``depth`` where given, else the task's own, else the planner's default.
    """
    found = plan(
        library.tools,
        problem.task,
        depth=depth or problem.depth or DEPTH,
        errors=problem.errors,
        policies=problem.policies,
        flows=problem.flows,
        types=problem.types,
        postconditions=problem.postconditions,
        sets=library.sets,
    )
    row: dict[str, Any] = {"task": problem.task.name, "program": None}
    if found.program is None:
        return row | {"reason": found.reason, "cut": found.cut}, found
    checked = verify(
        found.program,
        library.tools,
        problem.task,
        errors=problem.errors,
        policies=problem.policies,
        flows=problem.flows,
        postconditions=problem.postconditions,
        sets=library.sets,
        ties=True,
    )
    tied = [
        {"where": t.where, "returned": t.returned, "others": list(t.others)} for t in checked.tied
    ]
    return row | {
        "program": render(found.program, held=problem.task.held),
        "strong": found.strong,
        "proven": checked.proven,
        "links": _links(checked),
        "uncovered": [
            {"where": u.where, "ref": u.ref, "examples": _written(u.examples), "lacks": u.lacks}
            for u in found.uncovered
        ],
        "assumed": list(found.assumed),
    } | ({"preferred": list(found.preferred)} if problem.task.preferred else {}) | (
        {"timing": list(found.timing)} if found.timing else {}
    ) | ({"ties": tied} if tied else {}), found


def _text(row: dict[str, Any]) -> str:
    lines = [f"## {row['task']}", ""]
    if row["program"] is None:
        return "\n".join([*lines, row["reason"]])
    proven = sum(link["verdict"] == "proven" for link in row["links"])
    kind = "strong" if row["strong"] else "weak"
    lines += [row["program"], "", f"{kind}; {proven} of {len(row['links'])} links proven"]
    lines += [
        f"{link['verdict']}: {link['claim']}" + (f" (at {link['where']})" if link["where"] else "")
        for link in row["links"]
        if link["verdict"] != "proven"
    ]
    lines += [
        f"uncovered at {u['where'] or 'top'}: {u['ref']}"
        + (f" lacking {u['lacks']!r}" if u.get("lacks") else "")
        + f", {u['examples']}"
        for u in row["uncovered"]
    ]
    lines += [f"assumed from the observed calls: {binding}" for binding in row["assumed"]]
    lines += [f"assumed of the run's timing: {reached}" for reached in row.get("timing", ())]
    lines += [
        f"tied at {tie['where'] or 'top'}: return {tie['returned']}, and "
        + ", ".join(tie["others"])
        + " lie in the goal too"
        for tie in row.get("ties", ())
    ]
    return "\n".join(lines)


def _plan(
    library: Library, names: Sequence[str] | None, depth: int | None, *, as_json: bool
) -> int:
    problems = [library.problem(name) for name in names] if names else list(library.problems)
    rows = [_planned(library, problem, depth)[0] for problem in problems]
    print(_json(rows) if as_json else "\n\n".join(map(_text, rows)))
    return 0 if all(row["program"] is not None for row in rows) else 1


def _critique(library: Library, name: str, source: Path, *, as_json: bool) -> int:
    problem = library.problem(name)
    try:
        checked = critique(
            source.read_text(encoding="utf-8"),
            library.tools,
            problem.task,
            errors=problem.errors,
            policies=problem.policies,
            flows=problem.flows,
            types=problem.types,
            postconditions=problem.postconditions,
            sets=library.sets,
        )
    except ProgramError as error:
        print(f"{source}: {error}", file=sys.stderr)
        return 2
    if as_json:
        print(
            _json(
                {
                    "task": name,
                    "accepted": checked.accepted,
                    "links": _links(checked.verification),
                    "notes": list(checked.notes),
                }
            )
        )
    else:
        proven = checked.verification.count("proven")
        print(f"{name}: {proven} of {len(checked.verification.links)} links proven")
        print("\n".join(checked.notes) if checked.notes else "accepted")
    return 0 if checked.accepted else 1


def _ended(session: Coroutine[Any, Any, _T]) -> _T:
    """Return what a session with a server ends with.

    asyncio is imported here, and what imports it where a server is asked: a command asking none
    makes no use of an import that takes a fifth of its start-up.
    """
    import asyncio  # noqa: PLC0415 - a session alone needs it

    return asyncio.run(session)


def _reached(args: argparse.Namespace, parser: argparse.ArgumentParser) -> dict[str, Any]:
    """Return how `valgebra_planning.servers.connect` reaches ``--server``, past its address.

    A variable is refused where the command's own environment holds none of its name: a server
    left without one joins the robot its default names. A token is named by its variable, since a
    command line is read by every user of the host.
    """
    named, token = args.server_env, args.server_token_env
    if not named and token is None:
        return {}
    if args.server is None or args.server.startswith(("http://", "https://")) != bool(token):
        parser.error("--server-env is for a --server command, and --server-token-env for its URL")
    env = {}
    for each in named if token is None else [token]:
        name, given, value = each.partition("=")
        held = value if given else os.environ.get(name)
        if not name or held is None or (token is not None and (given or not held)):
            option = "--server-env" if token is None else "--server-token-env"
            parser.error(f"{option} names a variable this command was given, not {name!r}")
        env[name] = held
    if token is None:
        return {"env": env}
    from mcp.client.oauth import BearerAuth  # noqa: PLC0415 - the mcp extra

    return {"auth": BearerAuth(env[token])}


def _seconds(text: str) -> float:
    """Return the seconds ``text`` names, a positive number: a wait of none answers no call."""
    try:
        seconds = float(text)
    except ValueError:
        seconds = math.nan
    if not 0 < seconds < math.inf:
        message = f"a positive number of seconds, not {text}"
        raise argparse.ArgumentTypeError(message)
    return seconds


def _served(server: str, reached: Mapping[str, Any], directory: Path) -> Mapping[str, Contract]:
    """Return the contracts of a live server's tools, read as the library reads its own."""
    from valgebra_planning.servers import connect, read_server  # noqa: PLC0415 - the mcp extra

    # Read before the session, whose task groups would raise a refusal inside an exception group.
    asserted, closing = asserts_format(directory), reads_closed(directory)

    async def listed() -> dict[str, Contract]:
        async with connect(server, **reached) as client:
            return await read_server(client, assert_format=asserted, closed_results=closing)

    return _ended(listed())


async def _stoppable(run: Callable[[], Coroutine[Any, Any, Run]]) -> tuple[Run, int]:
    """Return what a run ended in, and the exit status of the signal that stopped it, or 0.

    `asyncio.run` makes the first Ctrl-C a cancel of this task. SIGTERM ends a process with no
    word of what its robot holds, so while the run goes on the first is made a cancel too. A
    second of either ends the process as it would any other.
    """
    # A command asking no server uses none of the three, and `import` finds them loaded here.
    import asyncio  # noqa: PLC0415
    import signal  # noqa: PLC0415
    import threading  # noqa: PLC0415

    from valgebra_planning.run import CanceledRunError  # noqa: PLC0415 - it imports asyncio

    # A coroutine runs in a task.
    task: Any = asyncio.current_task()
    loop = asyncio.get_running_loop()
    status = _INTERRUPTED

    def stop(*_: object) -> None:
        nonlocal status
        status = _TERMINATED
        signal.signal(signal.SIGTERM, before)
        loop.call_soon_threadsafe(task.cancel)

    # Ctrl-C while the plan was made: it is raised here, before the first call.
    await asyncio.sleep(0)
    # Python takes a signal in the main thread alone, and sets a handler there alone.
    main = threading.current_thread() is threading.main_thread()
    before = signal.signal(signal.SIGTERM, stop) if main else None
    try:
        return await run(), 0
    except asyncio.CancelledError as cancel:
        # The session closes past the stop, and awaits as it does.
        task.uncancel()
        ended: Any = cancel if isinstance(cancel, CanceledRunError) else cancel.__cause__
        return ended.run, status
    finally:
        if main:
            signal.signal(signal.SIGTERM, before)


def _run(
    directory: Path,
    name: str,
    inputs: dict[str, Any],
    server: str,
    *,
    reached: Mapping[str, Any],
    depth: int | None,
    timeouts: tuple[float | None, float | None],
    as_json: bool,
) -> int:
    """Plan a task over a live server's tools and run the program against it, in one session.

    ``timeouts`` are the seconds a call may be silent, and those it may take in all.
    """
    from valgebra_planning.run import blame  # noqa: PLC0415 - it imports asyncio
    from valgebra_planning.servers import (  # noqa: PLC0415 - the mcp extra
        connect,
        read_server,
        run_on_server,
    )

    if not FINITE.is_valid(inputs):
        # Python reads `1e999` and `Infinity` as a number no JSON text of a call writes.
        msg = f"--inputs: {unwritable(inputs, frozenset(inputs))}a number past the float range"
        raise ValueError(msg)
    asserted, closing = asserts_format(directory), reads_closed(directory)
    silence, longest = timeouts

    async def ran() -> int | Exception:
        async with connect(server, read_timeout_seconds=silence, **reached) as client:
            # A refusal raised in the session reaches `main` inside the exception groups its
            # task groups raise, which `main` does not read: it is raised once the session ends.
            try:
                served = await read_server(client, assert_format=asserted, closed_results=closing)
                library = read_library(directory, served)
                problem = library.problem(name)
                row, found = _planned(library, problem, depth)
                program = found.program
                if program is None:
                    print(_json(row) if as_json else _text(row))
                    return 1
                result, stopped = await _stoppable(
                    lambda: run_on_server(
                        program,
                        library.tools,
                        problem.task,
                        inputs,
                        client,
                        max_timeout_seconds=longest,
                        policies=problem.policies,
                        postconditions=problem.postconditions,
                        sets=library.sets,
                        flows=problem.flows,
                        error_texts=error_texts(directory),
                        refusal_texts=refusal_texts(directory),
                        settles=settles(directory),
                        preempts=preempts(directory),
                    )
                )
            except (KeyError, TypeError, ValueError) as refused:
                return refused
            row |= {
                "outcome": result.outcome,
                "ok": result.ok,
                "value": result.value,
                "stopped": result.stopped,
                "refused": result.refused,
                "error": result.error,
                "broken": list(result.broken),
                "pending": list(result.pending),
                "blame": blame(result, library.tools, proven=row["proven"]),
            }
            # Printed before the session closes, which a second signal or a dead server may break.
            print(_json(row) if as_json else _ending(row), flush=True)
            return stopped or int(not result.ok)

    ended = _ended(ran())
    if isinstance(ended, Exception):
        raise ended
    return ended


def _ending(row: dict[str, Any]) -> str:
    """Return a run's row as text: its plan, how it ended, what it left pending, and the cause."""
    if row["refused"]:
        ended = f"refused: {row['refused']}"
    elif row["outcome"] == "canceled":
        # What it left pending is in the text.
        ended = row["stopped"]
    elif row["stopped"]:
        ended = f"stopped on {row['stopped']}"
    else:
        ended = f"returned {row['value']!r}"
    left = [] if row["outcome"] == "canceled" else [f"left pending: {o}" for o in row["pending"]]
    said = [f"its error: {row['error']}"] if row["error"] else []
    cause = [f"cause: {row['blame']}"] if row["blame"] else []
    return "\n".join([_text(row), "", ended, *row["broken"], *left, *said, *cause])


def _line(found: Finding) -> str:
    """Return a finding as a command prints it: where it stands, what it says, and how surely."""
    return f"{found.where}: {found.finding}{'' if found.certainty == 'proven' else ' (undecided)'}"


def _check(library: Library, *, as_json: bool, drifted: Sequence[Finding] = ()) -> int:
    """Print the vacuous specifications, then the contracts wider than their keywords.

    Then, as notes too, where a server's listing parts from the library's, ``drifted``. The exit
    status reads the first alone: a wide contract is a note, the author's to keep.
    """
    found = vacuities(library)
    wide = findings(library)
    if as_json:
        print(
            _json(
                [
                    {"where": f.where, "finding": f.finding, "certainty": f.certainty, "kind": kind}
                    for kind, listed in (("vacuous", found), ("wide", wide), ("drift", drifted))
                    for f in listed
                ]
            )
        )
    else:
        print("\n".join(map(_line, found)) if found else "no specification holds vacuously")
        for f in (*wide, *drifted):
            print(f"note: {_line(f)}")
    return 1 if found else 0


def _policy(path: Path) -> dict[str, tuple[Rule, ...]]:
    """Return the privilege policy ``path`` holds, each tool's set built, so a refusal is raised."""
    policy = read_privileges(json.loads(path.read_text(encoding="utf-8")))
    for rules in policy.values():
        allowed(rules)
    return policy


def _privileges(old: Path, new: Path, library: Path | None, *, as_json: bool) -> int:
    """Compare two privilege policies in Progent's format, tool by tool, and note the new one.

    The notes read what ``library``'s tools take where it is given. A policy refused, as one
    holding a pattern valgebra-jsonschema does not read, and a library refused, are named, and
    the exit status is then 2.
    """
    read = []
    for path in (old, new):
        try:
            read.append(_policy(path))
        except (TypeError, ValueError) as refused:
            print(f"{path}: {refused}", file=sys.stderr)
            return 2
    older, newer = read
    found = updates(older, newer)
    try:
        tools = None if library is None else read_library(library).tools
    except (TypeError, ValueError) as refused:
        print(f"{library}: {refused}", file=sys.stderr)
        return 2
    noted = notes(newer, tools)
    if as_json:
        rows = [
            {
                "tool": u.tool,
                "change": u.change,
                "witness": list(u.witness),
                "python": u.python,
                "unread": list(u.unread),
                "notes": [n.finding for n in noted if n.where == u.tool],
            }
            for u in found
        ]
        print(_json(rows))
    else:
        print("\n".join([*map(describe, found), *(f"note: {n.where}: {n.finding}" for n in noted)]))
    return 0 if all(u.change == "narrowing" for u in found) else 1


def _verifier(named: str) -> Any:
    """Return the token verifier ``module:name`` names, its module found from the working directory.

    A verifier is an object with ``verify_token``, mcp's ``TokenVerifier``; reading a token
    issued by the deployment's authorization server is its own.
    """
    module, colon, attribute = named.partition(":")
    if not colon or not module or not attribute:
        msg = f"--verifier names `module:name`, not {named!r}"
        raise ValueError(msg)
    here = str(Path.cwd())
    if here not in sys.path:
        sys.path.insert(0, here)
    found: Any = importlib.import_module(module)
    for part in attribute.split("."):
        found = getattr(found, part)
    if not callable(getattr(found, "verify_token", None)):
        msg = f"--verifier {named} has no `verify_token`: it is no token verifier"
        raise TypeError(msg)
    return found


def _address(given: str) -> tuple[str, int]:
    """Return the host and the port ``HOST:PORT`` names, a bracketed IPv6 host unbracketed."""
    host, colon, port = given.rpartition(":")
    if not colon or not host or not port.isdigit():
        msg = f"--http names `HOST:PORT`, not {given!r}"
        raise ValueError(msg)
    return host.removeprefix("[").removesuffix("]"), int(port)


def _held(directory: Path | None) -> dict[str, Any]:
    """Return what a proxy takes from a library: its contracts, rules and reading of tools.

    Without a library it takes nothing, and `valgebra_planning.proxy.serve` holds no rule and
    each tool as published. What `check` finds on a rule is printed (`_on_rules`).
    """
    if directory is None:
        return {}
    library = read_library(directory, every_rule=True)
    for line in _on_rules(library):
        print(f"{directory}: {line}", file=sys.stderr)
    return {
        "library": library.tools,
        "policies": tuple(library.policies.values()),
        "flows": tuple(library.flows.values()),
        # The server's tools are read as the library reads its own listing.
        "assert_format": asserts_format(directory),
        "closed_results": reads_closed(directory),
        "after_violation": after_violation(directory),
        "preempts": preempts(directory),
        "settles": settles(directory),
        "non_text_blocks": non_text_blocks(directory),
        "error_texts": error_texts(directory),
        "forwards_elicitation": forwards_elicitation(directory),
    }


def _on_rules(library: Library) -> list[str]:
    """Return what `check` prints of a library's policies and flow rules, for a proxy holding them.

    A proxy makes every call a rule that never fires was written to refuse, and its agent hears
    nothing of the rule, so it is told as the proxy starts. A proxy holds every rule, so that no
    task is held to one is not.
    """
    said = [_line(found) for found in vacuities(library) if found.finding != UNHELD]
    said += [f"note: {_line(found)}" for found in findings(library)]
    return [one for one in said if one.removeprefix("note: ").startswith(("policy ", "flow "))]


def _proxy(args: argparse.Namespace, reached: Mapping[str, Any]) -> int:
    """Serve a proxy in front of a server, holding calls to a library's rules.

    It serves the agent starting it over stdio, or every client holding a token over HTTP. What
    `check` finds on a rule is printed first to the standard error, since stdio serves on the
    standard output, and stops no proxy.
    """
    from valgebra_planning.proxy import read_proxy, serve, serve_http  # noqa: PLC0415 - the mcp extra
    from valgebra_planning.servers import connect  # noqa: PLC0415 - the mcp extra

    http = None if args.http is None else (_address(args.http), _verifier(args.verifier))
    try:
        held = _held(args.library)
    except (TypeError, ValueError) as refused:
        print(f"{args.library}: {refused}", file=sys.stderr)
        return 2

    async def served() -> None:
        upstream_client = connect(
            args.server,
            read_timeout_seconds=args.timeout,
            forwards_elicitation=bool(held.get("forwards_elicitation")),
            **reached,
        )
        timed = {"max_timeout_seconds": args.max_timeout}
        async with upstream_client as upstream:
            if http is None:
                await serve(upstream, spell_out=args.spell_out, **timed, **held)
                return
            front = await read_proxy(upstream, spell_out=args.spell_out, **timed, **held)
            (host, port), verifier = http
            await serve_http(
                front,
                host=host,
                port=port,
                resource=args.resource,
                issuer=args.issuer,
                verifier=verifier,
                scopes=args.scope,
                origins=args.origin,
            )

    _ended(served())
    return 0


def _proxy_parser(commands: Any) -> argparse.ArgumentParser:
    """Add the ``proxy`` command and the arguments it alone takes."""
    proxied = commands.add_parser("proxy", help="serve an MCP proxy holding calls to the rules")
    proxied.add_argument("--library", type=Path, help="a library whose policies and flows hold")
    proxied.add_argument(
        "--spell-out",
        action="store_true",
        help="list each const and pattern spelled out for a model, where proven equal",
    )
    proxied.add_argument(
        "--http", metavar="HOST:PORT", help="serve Streamable HTTP, every client authenticated"
    )
    proxied.add_argument("--resource", help="the proxy's URL, the audience of its tokens")
    proxied.add_argument("--issuer", help="the URL of the authorization server issuing them")
    proxied.add_argument(
        "--verifier", metavar="MODULE:NAME", help="the token verifier, found from this directory"
    )
    proxied.add_argument(
        "--scope", action="append", default=[], help="a scope every token holds; repeatable"
    )
    proxied.add_argument(
        "--origin", action="append", default=[], help="an Origin a client may send; repeatable"
    )
    return proxied


def _add_server(command: argparse.ArgumentParser, *, required: bool) -> None:
    """Add the server a command asks, and how it is reached (`_reached`)."""
    command.add_argument("--server", required=required, help="a URL or a command")
    command.add_argument(
        "--server-env",
        action="append",
        metavar="NAME[=VALUE]",
        help="a variable the server's command is started with; repeatable",
    )
    command.add_argument(
        "--server-token-env", metavar="NAME", help="the variable holding the token of its URL"
    )


def _add_timeouts(command: argparse.ArgumentParser) -> None:
    """Add how long a command that makes calls waits for each."""
    command.add_argument(
        "--timeout",
        type=_seconds,
        help="seconds a call waits for its answer; no limit by default",
    )
    command.add_argument(
        "--max-timeout",
        type=_seconds,
        help="the same, begun again by each report of progress, in all",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command the arguments name and return its exit status."""
    try:
        return _main(argv)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return _INTERRUPTED


def _main(argv: Sequence[str] | None) -> int:
    """Read the arguments, run the command they name, and return its exit status."""
    parser = argparse.ArgumentParser(prog="valgebra-planning", description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    planning = commands.add_parser("plan", help="plan and verify a library's tasks")
    planning.add_argument("library", type=Path)
    planning.add_argument("--task", action="append", help="a task by name; repeatable")
    planning.add_argument("--json", action="store_true")
    critic = commands.add_parser("critique", help="verify a program written for one task")
    critic.add_argument("library", type=Path)
    critic.add_argument("--task", required=True)
    critic.add_argument("program", type=Path)
    critic.add_argument("--json", action="store_true")
    running = commands.add_parser("run", help="plan a task and run it against a live server")
    running.add_argument("library", type=Path)
    running.add_argument("--task", required=True)
    running.add_argument("--inputs", required=True, type=json.loads, help="a JSON object")
    running.add_argument("--json", action="store_true")
    checking = commands.add_parser("check", help="find specifications that hold vacuously")
    checking.add_argument("library", type=Path)
    checking.add_argument("--json", action="store_true")
    privileged = commands.add_parser("privileges", help="compare two Progent privilege policies")
    privileged.add_argument("old", type=Path)
    privileged.add_argument("new", type=Path)
    privileged.add_argument(
        "--library",
        type=Path,
        help="a library whose tools say which arguments a call may leave out",
    )
    privileged.add_argument("--json", action="store_true")
    stubbed = commands.add_parser("stubs", help="print typed Python stubs of a library's tools")
    stubbed.add_argument("library", type=Path)
    proxied = _proxy_parser(commands)
    for command in (planning, critic, running, checking, stubbed, proxied):
        _add_server(command, required=command in (running, proxied))
    for command in (planning, running):
        command.add_argument(
            "--depth", type=int, help=f"calls and tests a path may take; the task's, else {DEPTH}"
        )
    for command in (running, proxied):
        _add_timeouts(command)
    args = parser.parse_args(argv)
    # A depth of 0 would read as none given, and the task's or the default would plan.
    if args.command in {"plan", "run"} and args.depth is not None and args.depth < 1:
        (planning if args.command == "plan" else running).error(
            f"--depth is a positive integer, as a task's 'depth' is, not {args.depth}"
        )
    if args.command == "privileges":
        return _privileges(args.old, args.new, args.library, as_json=args.json)
    if args.command == "proxy":
        authority = (args.resource, args.issuer, args.verifier)
        given = any(authority) or args.scope or args.origin
        if (args.http is None and given) or (args.http is not None and not all(authority)):
            proxied.error(
                "--http serves authenticated clients alone, and takes --resource, --issuer and"
                " --verifier, which, with --scope and --origin, serve --http alone"
            )
        return _proxy(args, _reached(args, proxied))
    reached = _reached(args, parser)
    try:
        return _on_library(args, reached)
    except KeyError as missing:
        print(f"{args.library}: no task named {missing}", file=sys.stderr)
        return 2
    except (TypeError, ValueError) as refused:
        print(f"{args.library}: {refused}", file=sys.stderr)
        return 2


def _on_library(args: argparse.Namespace, reached: Mapping[str, Any]) -> int:
    """Run a command that reads a library, and return its exit status."""
    if args.command == "run":
        return _run(
            args.library,
            args.task,
            args.inputs,
            args.server,
            reached=reached,
            depth=args.depth,
            timeouts=(args.timeout, args.max_timeout),
            as_json=args.json,
        )
    tools = None if args.server is None else _served(args.server, reached, args.library)
    library = read_library(args.library, tools)
    if args.command == "plan":
        return _plan(library, args.task, args.depth, as_json=args.json)
    if args.command == "check":
        drifted = () if tools is None else drifts(read_library(args.library).tools, tools)
        return _check(library, as_json=args.json, drifted=drifted)
    if args.command == "stubs":
        rules = {"policies": [*library.policies.values()], "flows": [*library.flows.values()]}
        print(stubs(library.tools, library.sets, **rules))
        return 0
    return _critique(library, args.task, args.program, as_json=args.json)
