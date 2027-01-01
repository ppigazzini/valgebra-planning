"""Specifications that hold for a trivial reason, decided over a library's sets.

A goal no value meets makes every task over it unsolvable, and one every value meets makes any
program a solution. A policy transition never fires whose guard no argument record of its tool
meets, or whose guard on the result no result of it does; nor does one the transitions taken before
it from its state take every value of, the first whose guards hold being taken and those on a call
before those on its result, or one from a bad state, which is never left, or from a state none that
can fire reaches. A guard every argument record of its tool meets, or every result, is the other
constant: the transition takes every call of its tool, or every result, as one with no guard does,
so the guard tests none of what it was written to, and it is named beside them. A policy whose bad
and pending states no transition that can fire reaches is never violated, and no program goes
through a pending state nothing leads on from to one a run may end in. A flow rule whose endorsed
set misses the sink's argument lets nothing through, and one that holds it refuses nothing; a
postcondition whose condition meets no result of its call covers no read, and one whose read's set
meets no result, or holds every one, says nothing possible or nothing at all. Each is a
specification satisfied vacuously (Kupferman and Vardi 1999, Def. 2), a check that passes without
testing what its author meant, and each is a set question valgebra decides: emptiness, inclusion, a
meet.

The cheap question is asked first: values drawn from a schema are tried for membership, and a member
found is a proof the set is inhabited, so valgebra is asked only where none is. A question valgebra
leaves undecided is reported as undecided, never as vacuous.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from difflib import get_close_matches
from types import GenericAlias
from typing import Any, Literal

from valgebra_planning._valgebra import (
    JSON,
    Unsupported,
    Validator,
    anything,
    complement,
    intersection,
    nothing,
    union,
)
from valgebra_planning.contracts import (
    EDGES,
    Contract,
    Postcondition,
    Slot,
    declared_slot,
    first_drawn,
)
from valgebra_planning.flows import Flow
from valgebra_planning.library import Library
from valgebra_planning.policy import Lapse, Policy, Report, Transition
from valgebra_planning.program import printable

__all__ = ["Certainty", "Finding", "vacuities"]

Certainty = Literal["proven", "undecided"]

#: What `check` says of one transition, each with its certainty.
_Said = list[tuple[str, Certainty]]

#: How many values are drawn from a schema to look for a member before valgebra is asked.
DRAWS = 24


@dataclass(frozen=True, slots=True)
class Finding:
    """A specification holding vacuously, where it is written, and whether valgebra proves it."""

    where: str
    finding: str
    certainty: Certainty

    @property
    def line(self) -> str:
        """Return it on one line of a screen: where it stands, what it says, and how surely."""
        undecided = "" if self.certainty == "proven" else " (undecided)"
        return printable(f"{self.where}: {self.finding}{undecided}")


def _drawn(schema: object, root: object) -> list[Any]:
    """Return values drawn from a schema with a fixed seed, none where it cannot be drawn from."""
    try:
        return first_drawn(root, schema, 0, DRAWS)
    except (Unsupported, RecursionError):
        return []


def _records(contract: Contract) -> list[Any]:
    """Return argument records drawn from a tool's input schema."""
    if not contract.arguments:
        return [{}]
    root = contract.arguments[0].root
    return _drawn(root, root)


def _empty(values: Validator[Any], candidates: Iterable[Any] = ()) -> Certainty | None:
    """Return whether ``values`` is empty: not where a candidate lies in it, else valgebra's."""
    if any(values.is_valid(candidate) for candidate in candidates):
        return None
    answer = values.relation_to(nothing)
    return "proven" if answer == "subset" else ("undecided" if answer == "undecided" else None)


def _below(
    subject: Validator[Any], target: Validator[Any], candidates: Iterable[Any] = ()
) -> Certainty | None:
    """Return whether ``subject`` lies in ``target``: not where a candidate parts them."""
    if any(subject.is_valid(c) and not target.is_valid(c) for c in candidates):
        return None
    answer = subject.relation_to(target)
    return "proven" if answer == "subset" else ("undecided" if answer == "undecided" else None)


def _every(
    values: Validator[Any], guard: Validator[Any], candidates: Iterable[Any]
) -> Certainty | None:
    """Return whether every value of ``values`` meets ``guard``, a guard some JSON value fails.

    A guard every JSON value meets is written to restrict nothing, as ``"result": true`` takes a
    transition when the result arrives, whatever it holds, and is not asked.
    """
    if _below(JSON, guard, EDGES) is not None:
        return None
    return _below(values, guard, candidates)


def unnamed(schema: object, names: Sequence[str], where: str) -> str:
    """Return a clause naming each key a guard reads at its root that ``names`` lacks, or none.

    A key is read where the guard's `properties` or `required` names it, each a mapping and a
    list of names in any guard a policy reads, and each is shown with the nearest of ``names``
    `difflib` finds, the key a misspelling of it likely meant.
    """
    if not isinstance(schema, dict):
        return ""
    read = {*schema.get("properties", {}), *schema.get("required", [])}
    unread = sorted(read.difference(names))
    if not unread:
        return ""
    return (
        f"; {likened(unread, names)} {'is' if len(unread) == 1 else 'are'} in no `properties` of "
        f"{where}"
    )


def likened(keys: Iterable[str], names: Iterable[str]) -> str:
    """Return ``keys`` as a note lists them, each beside the nearest of ``names``, if any is."""
    known, shown = sorted(names), []
    for key in keys:
        near = get_close_matches(key, known)
        shown.append(f"{key} ({near[0]}?)" if near else key)
    return ", ".join(shown)


def _unrestricted(transition: Transition, contract: Contract) -> _Said:
    """Return each guard of a transition that every value its tool's contract admits meets."""
    tool, said = transition.tool, _Said()
    every = _every(contract.accepts, transition.guard, _records(contract))
    if every is not None:
        names = [slot.path[0] for slot in contract.arguments]
        unread = unnamed(transition.guard_schema, names, f"{tool}'s input schema")
        said.append((f"every argument record of {tool} meets its guard{unread}", every))
    if transition.result is None or contract.returns is None:
        return said
    whole = contract.result()
    every = _every(contract.returns, transition.result, _drawn(whole.schema, whole.root))
    if every is not None:
        unread = unnamed(transition.result_schema, whole.declared(), f"{tool}'s output schema")
        said.append((f"every result of {tool} meets its guard on it{unread}", every))
    return said


def _found(where: str, finding: str, certainty: Certainty | None) -> list[Finding]:
    return [] if certainty is None else [Finding(where, finding, certainty)]


def _tools(tools: dict[str, Contract]) -> list[Finding]:
    found = []
    for name, contract in tools.items():
        accepted = _empty(contract.accepts, _records(contract))
        found += _found(f"tool {name}", "no argument record is accepted", accepted)
        if contract.returns is not None:
            whole = contract.result()
            drawn = _drawn(whole.schema, whole.root)
            returned = _empty(contract.returns, drawn)
            if returned and contract.declared is not None and not _empty(contract.declared, drawn):
                # The server's set is inhabited: the closed reading empties it, so every link
                # over the result holds vacuously under the assumption alone.
                said = "no result is returned read closed, though its output schema admits one"
                found += _found(f"tool {name}", said, returned)
            else:
                found += _found(f"tool {name}", "no result is returned", returned)
    return found


def _reached(policy: Policy, live: list[Transition], start: str) -> set[str]:
    """Return the states the transitions that can fire reach from ``start``, itself among them.

    A bad state is never left.
    """
    reached, frontier = {start}, [start]
    while frontier:
        state = frontier.pop()
        if state in policy.bad:
            continue
        for step in (*live, *policy.uncalled):
            if step.source == state and step.target not in reached:
                reached.add(step.target)
                frontier.append(step.target)
    return reached


def _shadowed(
    policy: Policy, at: int, contracts: Iterable[Contract]
) -> tuple[str, Certainty] | None:
    """Return why the transition at ``at`` never fires on a call to ``contracts``, or None.

    A state's transitions on one call are taken first in file order, and those on the call before
    those on its result (`Policy.step`), so one is read on what these leave: on the call, the
    records outside each earlier guard on the call; on the result, the pairs of a record whose
    call leaves the state held (`_staying`) and a result, outside each earlier pair of guards.
    Where nothing is left of any contract's, it never fires.
    """
    transition, why = policy.transitions[at], None
    source, reading = transition.source, transition.result is not None
    for contract in contracts:
        beside = [
            (other.result is not None, place < at, other)
            for place, other in enumerate(policy.transitions)
            if other.source == source and other.reads(contract.name, contract.hints)
        ]
        earlier = [other for on_result, before, other in beside if before and on_result == reading]
        leaving = reading and any(not on_result for on_result, _, _ in beside)
        if not earlier and not leaving:
            return None
        record, candidates = intersection(contract.accepts, transition.guard), _records(contract)
        said = f"the transitions on the call from {source} take every call it reads"
        certainty = None
        if leaving:
            record = _staying(policy, source, contract, record)
            certainty = _empty(record, candidates)
        if certainty is None and earlier:
            what, taken = "argument record", [other.guard for other in earlier]
            if transition.result is not None:
                what, candidates = "result", []
                record = _answered(record, contract, transition.result)
                taken = [_pair(o.guard, o.result) for o in earlier if o.result is not None]
            said = f"the transitions before it from {source} take every {what} it reads"
            certainty = _empty(intersection(record, complement(union(*taken))), candidates)
        if certainty is None:
            return None
        if why is None or certainty == "undecided":
            why = said, certainty
    return why


def _pair(record: Validator[Any], result: Validator[Any]) -> Validator[Any]:
    """Return the pairs of a call's argument record and its result, each in its set."""
    return Validator(GenericAlias(tuple, (record, result)))


def _answered(record: Validator[Any], contract: Contract, result: Any) -> Validator[Any]:
    """Return the pairs of a record in ``record`` and a result of the tool in ``result``."""
    returned = contract.returns if contract.returns is not None else anything
    return _pair(record, intersection(returned, result))


def _staying(
    policy: Policy, source: str, contract: Contract, record: Validator[Any]
) -> Validator[Any]:
    """Return the records of ``record`` whose result may be read from the state ``source``.

    The transitions on the call are taken when it is made, wherever the file lists them, so a
    record one of them takes elsewhere has its result read from there. A record is read from
    ``source`` where its call is made there and leaves it held, where it leads into it from
    another state, and where a lapse does while the call is out.
    """
    moves = [
        move
        for move in policy.transitions
        if move.result is None and move.reads(contract.name, contract.hints)
    ]
    kept: list[Validator[Any]] = []
    for state in dict.fromkeys(step.source for step in (*policy.transitions, *policy.uncalled)):
        rest = record
        for move in moves:
            if move.source == state and state not in policy.bad:
                if source in policy.due(frozenset({move.target})):
                    kept.append(intersection(rest, move.guard))
                rest = intersection(rest, complement(move.guard))
        if source in policy.due(frozenset({state})):
            kept.append(rest)
    return union(*kept)


def _unmet(transition: Transition, contract: Contract) -> Certainty | None:
    """Return whether no result of its tool meets the guard a transition has on the result."""
    if transition.result is None:
        return None
    if contract.returns is None:
        return _empty(transition.result)
    whole = contract.result()
    drawn = _drawn(whole.schema, whole.root)
    return _empty(intersection(contract.returns, transition.result), drawn)


def _named(step: Lapse | Report) -> str:
    """Return how a finding names a move no call makes."""
    return f"event {step.event}" if isinstance(step, Report) else "lapse"


def _moves(policy: Policy, live: list[tuple[str, Transition]]) -> list[Finding]:
    """Return each state of a policy a run never enters or never ends past, where it is written.

    Every state of a protocol is reached from its first one, and reaches one a run may end in
    (Sikaroudi 2026, Def. 1). A transition from a state none that can fire reaches changes no
    verdict of the policy, a subformula that does not affect it (Kupferman and Vardi 1999, Def.
    2), and a pending state none leads on from refuses every program through it.
    """
    where, found = f"policy {policy.name}", []
    firing = [transition for _, transition in live]
    reached = _reached(policy, firing, policy.initial)
    uncalled = [
        (f"{where}, {_named(one)} ({one.source} -> {one.target})", one) for one in policy.uncalled
    ]
    for step, move in (*live, *uncalled):
        if move.source in policy.bad:
            said = f"starts from {move.source}, a bad state, which is never left"
            found.append(Finding(step, said, "proven"))
        elif move.source not in reached:
            said = f"starts from {move.source}, which no transition that can fire reaches"
            found.append(Finding(step, said, "proven"))
    if not reached & (policy.bad | policy.pending):
        said = "no transition that can fire reaches a bad or pending state"
        found.append(Finding(where, said, "proven"))
    for state in sorted((reached & policy.pending) - policy.bad):
        if _reached(policy, firing, state) <= policy.bad | policy.pending:
            said = f"nothing leads from {state}, pending, to a state a run may end in"
            found.append(Finding(where, said, "proven"))
    return found


def _policy(policy: Policy, tools: dict[str, Contract]) -> list[Finding]:
    """Return what holds vacuously in a policy, its transitions first and then its states."""
    found: list[Finding] = []
    live: list[tuple[str, Transition]] = []
    for at, transition in enumerate(policy.transitions):
        step = f"policy {policy.name}, transition {at} ({transition.source} -> {transition.target})"
        said, fires = (_on_hint if transition.hint else _on_tool)(policy, at, tools)
        found += [Finding(step, *one) for one in said]
        if fires:
            live.append((step, transition))
    return found + _moves(policy, live)


def _on_hint(policy: Policy, at: int, tools: dict[str, Contract]) -> tuple[_Said, bool]:
    """Return what holds vacuously of a transition on a hint, and whether it may fire."""
    hint = policy.transitions[at].hint
    setting = [contract for contract in tools.values() if hint in contract.hints]
    if not setting:
        return [(f"reads {hint}, which no tool sets", "proven")], False
    why = _shadowed(policy, at, setting)
    return ([] if why is None else [why]), why is None or why[1] != "proven"


def _on_tool(policy: Policy, at: int, tools: dict[str, Contract]) -> tuple[_Said, bool]:
    """Return what holds vacuously of a transition on a tool, and whether it may fire."""
    transition, said = policy.transitions[at], _Said()
    tool, contract = transition.tool, tools.get(transition.tool)
    if contract is None:
        return [(f"names {tool}, no tool", "proven")], False
    dead = _empty(intersection(contract.accepts, transition.guard), _records(contract))
    if dead is not None:
        names = [slot.path[0] for slot in contract.arguments]
        unread = unnamed(transition.guard_schema, names, f"{tool}'s input schema")
        said.append((f"no argument record of {tool} meets its guard{unread}", dead))
    unmet = None if dead == "proven" else _unmet(transition, contract)
    if unmet is not None:
        unread = ""
        if contract.returns is not None:
            names = contract.result().declared()
            unread = unnamed(transition.result_schema, names, f"{tool}'s output schema")
        said.append((f"no result of {tool} meets its guard on it{unread}", unmet))
    if "proven" in (dead, unmet):
        return said, False
    why = _shadowed(policy, at, [contract])
    if why is not None:
        said.append(why)
        if why[1] == "proven":
            return said, False
    return said + _unrestricted(transition, contract), True


def _flow(flow: Flow, tools: dict[str, Contract], inputs: set[str]) -> list[Finding]:
    where = f"flow {flow.name}"
    found = [
        Finding(where, f"source {source} names no tool and no task input", "proven")
        for source in sorted(flow.sources - set(tools) - inputs)
    ]
    contract = tools.get(flow.tool)
    names = (
        [] if contract is None else [s for s in contract.arguments if s.path == (flow.argument,)]
    )
    if not names:
        return [*found, Finding(where, f"sink {flow.sink} is no tool's argument", "proven")]
    if flow.endorsed is not None:
        sink, taken = names[0].values, _drawn(names[0].schema, names[0].root)
        meets = _empty(intersection(sink, flow.endorsed), taken)
        found += _found(where, f"the endorsed set meets nothing {flow.sink} takes", meets)
        holds = _below(sink, flow.endorsed, taken)
        found += _found(where, f"the endorsed set holds everything {flow.sink} takes", holds)
    return found


def _postcondition(post: Postcondition, tools: dict[str, Contract]) -> list[Finding]:
    """Return what holds vacuously in a postcondition: a claim never made, or made of nothing.

    One whose ``when`` meets no result of its ``after`` covers no read, one whose ``shows``
    meets no result of its ``read`` says no read is possible, and one whose ``shows`` holds
    every such result narrows nothing (Kupferman and Vardi 1999, Def. 2).
    """
    where = f"postcondition of {post.after} on {post.read}"
    after, read = tools[post.after], tools[post.read]
    returned = JSON if after.returns is None else after.returns
    read_back = JSON if read.returns is None else read.returns
    covers = _empty(intersection(returned, post.when))
    found = _found(where, f"its when meets no result of {post.after}", covers)
    possible = _empty(intersection(read_back, post.shows))
    found += _found(where, f"its shows meets no result of {post.read}", possible)
    narrows = _below(read_back, post.shows)
    return found + _found(where, f"its shows holds every result of {post.read}", narrows)


#: What is said of a rule no task names: a proxy holds every rule, whichever a task names.
UNHELD = "no task is held to it"


def vacuities(library: Library) -> list[Finding]:
    """Return every specification of ``library`` that holds vacuously, or may."""
    tools = dict(library.tools)
    found = _tools(tools)
    inputs = {name for problem in library.problems for name in problem.task.held}
    named_policies = {rule.name for problem in library.problems for rule in problem.policies}
    named_flows = {rule.name for problem in library.problems for rule in problem.flows}
    for problem in library.problems:
        task = problem.task
        where = f"task {task.name}"
        goal = _empty(task.goal, _drawn(task.goal_schema, task.goal_schema))
        found += _found(where, "no value meets the goal", goal)
        found += _found(where, "every JSON value meets the goal", _below(JSON, task.goal, EDGES))
        for name, slots in task.held.items():
            whole = next(slot for slot in slots if slot.path == ())
            held = _empty(whole.values, _drawn(whole.schema, whole.root))
            found += _found(where, f"no value meets the input {name}", held)
    for name, policy in library.policies.items():
        if name not in named_policies:
            found.append(Finding(f"policy {name}", UNHELD, "proven"))
        found += _policy(policy, tools)
    for name, flow in library.flows.items():
        if name not in named_flows:
            found.append(Finding(f"flow {name}", UNHELD, "proven"))
        found += _flow(flow, tools, inputs)
    for post in library.postconditions:
        found += _postcondition(post, tools)
    places = _declared(library) if library.sets else []
    for name, named in library.sets.items():
        found += _set(f"set {name}", named, places)
    return found


def _set(where: str, named: Slot, places: Sequence[Slot]) -> list[Finding]:
    """Return what holds vacuously of a named set, which a program tests a value against.

    A test of a set no value lies in, or every one does, has one answer, and so has a test of one
    that holds all of the values of each of ``places`` or none of them, whichever is tested.
    """
    found = _found(
        where, "no value meets it", _empty(named.values, _drawn(named.schema, named.root))
    )
    found += _found(where, "every JSON value meets it", _below(JSON, named.values, EDGES))
    if found or not places:
        return found
    parted: Certainty = "proven"
    for place in places:
        drawn = _drawn(place.schema, place.root)
        answers = (
            _below(place.values, named.values, drawn),
            _empty(intersection(place.values, named.values), drawn),
        )
        if answers == (None, None):
            return []
        if "proven" not in answers:
            parted = "undecided"
    said = "a test of it parts no value a tool's output schema or a task's input declares"
    return _found(where, said, parted)


#: The most places of a library's values a named set is asked of.
_PLACES = 256


def _declared(library: Library) -> list[Slot]:
    """Return each place a tool's result or a task's input declares a value at, at any depth.

    None is returned where they are not all known, and a set is then asked of none: a tool that
    declares no result may return any value, a field the companion compiles only in its document
    has no set apart, and past `_PLACES` a schema may hold itself.
    """
    contracts = library.tools.values()
    if any(contract.returns is None for contract in contracts):
        return []
    found = [contract.result() for contract in contracts]
    tasks = [problem.task for problem in library.problems]
    return _places_of(
        found
        + [slot for task in tasks for held in task.held.values() for slot in held if not slot.path]
    )


def _places_of(slots: Sequence[Slot]) -> list[Slot]:
    """Return ``slots`` and each place one of them declares below it, none where not all known."""
    found = [*slots]
    for slot in found:
        below = [declared_slot(slot, key) for key in slot.declared()]
        if None in below or len(found) > _PLACES:
            return []
        found += [*(one for one in below if one is not None), *slot.elements()[:1]]
    return found
