"""Programs of calls and type tests, searched over the cells.

A state maps every reference the agent holds to the cells of the set it lies in. A call is
enabled when each required argument can be bound to a reference whose cells all lie inside
the argument's cells, and, where the input schema relates its arguments, valgebra proves the
whole record inside it. A guarded call handles a reference that only overlaps an argument:
it branches on the reference lying in the argument, calls the tool on the narrowed value,
and goes on with the rest in the other branch. A program is strong when every path returns
a reference whose cells lie inside the goal's: strong planning under nondeterministic
outcomes (Cimatti et al. 2003, Def. 2.10), the outcomes partitioned by the cells rather
than listed, and a branch on a runtime type test as an observation (Bertoli et al. 2006,
Def. 2.8).

The search deepens on the calls and tests along a path, so the first strong program found is a
shallowest one: a state that fails is remembered by what every rule reads of it, so a failure
through one origin is never taken for a state another reaches. Where none exists within the
bound, one search at the full bound lets a branch stop once its sibling returns and no
continuation exists within the depth its path has left, and each stop names the cells it leaves
uncovered. Where a policy names a tool, a call to it that nothing reads is left out wherever
`valgebra_planning.verify.verify`, which reads neither the cells nor the search, reads the
program the same without it; the command line verifies every program it prints.
"""

from __future__ import annotations

import itertools
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from typing import Any

from valgebra_planning import _instances as instances
from valgebra_planning._alike import proven_as, unsaid
from valgebra_planning._ranking import _cheapest, _fits, _left, _ranked, _returning, _ties
from valgebra_planning._reach import _meets, _reachable
from valgebra_planning._reasons import (
    _given,
    _literal,
    _never,
    _reason,
    _spent,
    _typed_apart,
    _unsettled,
)
from valgebra_planning._search import (
    _argument_name,
    _checked_key,
    _endorsed_name,
    _endorsing,
    _guards,
    _input_key,
    _Name,
    _named_tests,
    _recorded,
    _result_key,
    _result_name,
    _Search,
    _set_name,
    _SpentError,
    _State,
)
from valgebra_planning._tidying import (
    _aimed,
    _improved,
    _once,
    _preferred,
    _Read,
    _reading,
    _test_first,
    _tidy,
    _unpadded,
    _unrepeated,
    _untested,
)
from valgebra_planning._valgebra import (
    Validator,
)
from valgebra_planning.cells import Abstraction, Predicate, abstract, gather
from valgebra_planning.contracts import (
    Contract,
    Postcondition,
    Slot,
    Task,
    field_slot,
    fixes,
    is_record,
    listed,
    minted,
    retry_assumptions,
    unshadowed,
)
from valgebra_planning.flows import Flow
from valgebra_planning.mining import Types
from valgebra_planning.policy import Policy
from valgebra_planning.program import (
    Block,
    Branch,
    Call,
    Ref,
    Stop,
    aliases,
    place,
)
from valgebra_planning.verify import UNREAD, Verification, verify

__all__ = ["DEPTH", "Plan", "Uncovered", "plan", "predicates"]


#: The calls and tests a path may take.
DEPTH = 6


_GOAL: _Name = ("goal",)


#: What the reference a task's constant is held under starts with, which no program names.
_CONSTANT = "constant:"


#: A name a result may be written under, `valgebra_planning.program.renumber`'s ``c1``, ``c2`` ...
_RESULT = re.compile(r"c([1-9][0-9]*)")


def _held_name(slot: Slot) -> _Name:
    return ("held", slot.tool, *slot.path)


@dataclass(frozen=True, slots=True)
class Uncovered:
    """A stop of a weak program: where, the reference, and the values it leaves uncovered.

    ``examples`` holds a member of each uncovered cell that has one; ``undecided`` counts
    the uncovered cells that may be empty. Where the side of a key test lacking the key stops,
    ``lacks`` names the key, and ``examples`` holds a value of the record without it, which no
    cell tells apart from one holding it.
    """

    where: str
    ref: str
    examples: tuple[Any, ...]
    undecided: int
    lacks: str | None = None


@dataclass(frozen=True, slots=True)
class Plan:
    """A program for a task, whether it is strong, and what its stops leave uncovered.

    ``assumed`` names each binding that rests on a mined semantic type or on an output schema
    inferred from observed calls, and each retry, which rests on its tool's errors being
    transient and, unless its server is trusted, on its annotations. ``timing`` names what no
    search reads of the run: when it must reach each call for the policies whose states lapse to
    hold, and the calls each failure of which must be an answer, since one that timed out may act
    after the calls that follow it.
    """

    program: Block | None
    strong: bool
    uncovered: tuple[Uncovered, ...]
    abstraction: Abstraction
    expanded: int
    assumed: tuple[str, ...] = ()
    #: Why no program was found, where none was: whether the depth bound cut a path or none
    #: reached it, and each argument only a task input fills, under a test.
    reason: str | None = None
    #: For a task naming goals in an order, where each return the verifier proves inside the
    #: first lies: the rest return in a goal the task accepts after it.
    preferred: tuple[str, ...] = ()
    timing: tuple[str, ...] = ()
    #: For a strong program, each other tool a strong program within the same bound calls
    #: first, in their names' order: the program returned makes the fewest calls that may act of
    #: them all, and is the earliest by name of those that make as few. For a weak one, each other
    #: tool a program ranking as it does calls first, of as small a share of stops in as few calls.
    ties: tuple[str, ...] = ()
    #: Where no program was found, the paths the depth bound cut short of the goal, none where no
    #: path reached it. The count follows the calls the search tries and what its memo keys on, so
    #: it moves with the search's speed and never with the verdict: the reason says whether the
    #: bound cut a path.
    cut: int = 0
    #: Each choice among the task's inputs or a call's arguments that no set, rule or constant
    #: makes: the program making it the other way is proven too.
    alike: tuple[str, ...] = ()


def _united(search: _Search, goals: Iterable[frozenset[int]], task: Task) -> _Search:
    """Return a search toward the union of a task's goals, sharing what no goal moves.

    Any set of states is a goal (Cimatti et al. 2003, Def. 2.9). The cells, the fields and the
    policies' steps either search reads are the other's too, so each is read once; a failure, the
    steps left to a return, and a test of a field or a key into the goal, are the goal's own.
    """
    return replace(
        search,
        goal=frozenset().union(*goals),
        goal_values=task.goal,
        failed={},
        insides={},
        tellings={},
        recorded={},
        distances={},
    )


def _strongly(search: _Search, start: _State, bounds: range) -> tuple[Block, int] | None:
    """Return a strong program toward the search's goal, and the first of ``bounds`` it is in."""
    for bound in bounds:
        search.cut, search.seeking = 0, (bound, False)
        found = search.solve(start, bound, weak=False)
        if found is not None:
            return found, bound
    return None


def _sought(
    searches: list[_Search],
    start: _State,
    task: Task,
    bounds: range,
    *,
    weak: bool,
    tidied: Callable[[Block], Block],
    planned: Callable[..., Plan],
    checked: Callable[[Block], Verification],
) -> Plan | None:
    """Return the plan the searches toward a task's goals find, or None, the first's `cut` set.

    A strong program toward the first goal comes first, then one toward it whose stops are each
    filled toward the next. Both are strong for the union of the goals (Cimatti et al. 2003, Def.
    2.9), so where a strong program alone is asked for, the union is searched first. Where it has
    none there is none, and neither is in a bound below the one its own is in. Its own is returned
    where both leave a stop, as a strategy wins the goal it can be sure of before it keeps a better
    one open (De Giacomo et al. 2025, Def. 4). A block verifying an effect before a retry, which a
    weak search alone writes (`_Search.checked`), is no exception: an error leaves each policy in
    the states it was in among others, so what fills the stop after the second error is a program
    after the first.

    Of the strong programs within the bound one is found in, one for each tool the start may call
    first (`_ties`), the one returned makes the fewest calls that may act on its worst path
    (`_Search.acting`), and each side of a test below its start is weighed in turn (`_cheapest`).
    """

    def strong(one: _Search, found: tuple[Block, int]) -> Plan:
        program, bound = found
        spent = sum(each.expanded for each in searches)
        tied = _ties(one, start, bound, program)
        # The search's own comes first among them, so the names' order decides between two that act
        # as much.
        program = min(tied.values(), key=one.acting, default=program)
        others = tuple(tool for tool, other in tied.items() if other is not program)
        plan = planned(one, _cheapest(one, program, tidied), strong=True)
        return replace(plan, expanded=spent, ties=others)

    search, sure = searches[0], None
    if task.preferred and not weak:
        union = _united(search, [one.goal for one in searches], task)
        searches.append(union)
        whole = _strongly(union, start, bounds)
        if whole is None:
            search.cut = union.cut
            return None
        sure = partial(strong, union, whole)
        bounds = bounds[whole[1] :]
    found = _strongly(search, start, bounds)
    if found is not None:
        return strong(search, found)
    if not (weak or task.preferred):
        return None
    ranked = _weakly(search, start, bounds[-1], tidied, checked)
    if ranked is not None:
        program, ties = ranked
        gaps = tuple(_uncovered(program, search))
        if weak or not gaps:
            covered = bool(task.preferred) and not gaps
            return replace(planned(search, program, strong=covered, gaps=gaps), ties=ties)
    return None if sure is None else sure()


def _weakly(
    search: _Search,
    start: _State,
    depth: int,
    tidied: Callable[[Block], Block],
    checked: Callable[[Block], Verification],
) -> tuple[Block, tuple[str, ...]] | None:
    """Return the weak program toward the search's goal, each stop filled toward a later goal.

    Beside it are the tools the others ranking as it does call first (`_ranked`).

    One search at the full bound: a branch stops only where no continuation exists within the
    depth its path has left, not where a shallower bound ran out. Where it finds none, a
    program toward the next goal is the one returned. Each is kept only where valgebra proves
    some return reached (`_returning`).
    """
    search.failed.clear()
    search.cut, search.seeking = 0, (depth, True)
    passes = search.passes()
    for asks in passes:
        search.asks, search.final = asks, asks == passes[-1]
        ranked = _ranked(search, start, depth, tidied, checked)
        if ranked is not None:
            return ranked
    found = None if search.fallback is None else search.fallback.toward(start, depth)
    if found is None:
        return None
    program = tidied(found)
    return (program, ()) if _returning(search, program, checked) else None


def _timing(
    program: Block,
    calls: Sequence[Call],
    policies: Sequence[Policy],
    checked: Callable[[Block], Verification],
) -> tuple[str, ...]:
    """Return what the program's links rest on of the run: when it reaches a call, and answers."""
    if not any(call.on_error for call in calls) and not any(p.uncalled for p in policies):
        return ()
    links = checked(program).links
    found = (named for link in links for named in link.assumed if named.startswith("the run "))
    return tuple(dict.fromkeys(found))


def _minted(
    program: Block,
    mints: Mapping[str, Sequence[tuple[str, ...]]],
    checked: Callable[[Block], Verification],
) -> tuple[str, ...]:
    """Return each field a tool mints that a link of the program rests on, as the link names it."""
    claims = {minted(tool, path) for tool, paths in mints.items() for path in paths}
    if not claims:
        return ()
    links = checked(program).links
    return tuple(dict.fromkeys(a for link in links for a in link.assumed if a in claims))


def _formats(
    program: Block,
    calls: Sequence[Call],
    contracts: Mapping[str, Contract],
    task: Task,
    checked: Callable[[Block], Verification],
) -> tuple[str, ...]:
    """Return each value whose ``format`` a link of the program rests on, as the link names it."""
    if task.formatted() is None and not any(contracts[call.tool].formats() for call in calls):
        return ()
    links = checked(program).links
    return tuple(dict.fromkeys(a for link in links for a in link.assumed if a.startswith(UNREAD)))


def _calls(program: Block) -> list[Call]:
    """Return each call the program makes, on any path."""
    calls, left = [], [program]
    while left:
        block = left.pop()
        calls += block.calls
        left += [call.on_error for call in block.calls if call.on_error is not None]
        if isinstance(block.end, Branch):
            left += block.end.then, block.end.otherwise
    return calls


def _assumed(
    block: Block,
    types: Types | None,
    contracts: Mapping[str, Contract],
    made: Mapping[str, str] | None = None,
) -> list[str]:
    """Return every binding and retry resting on an assumption, as `Plan.assumed` names them."""
    made = dict(made or {})
    found = []
    for call in block.calls:
        for name, ref in call.bindings:
            if isinstance(ref, Ref):
                found += _resting(ref, (call.tool, name), made.get(ref.variable), types, contracts)
        if call.retry:
            found += [f"retry {call.tool}: {a}" for a in retry_assumptions(contracts[call.tool])]
        if call.on_error is not None:
            found += _assumed(call.on_error, types, contracts, made)
        made[call.result] = call.tool
    end = block.end
    if isinstance(end, Branch):
        found += _assumed(end.then, types, contracts, made)
        found += _assumed(end.otherwise, types, contracts, made)
    return found


def _alike(
    block: Block,
    alike: Mapping[tuple[str, str], tuple[str, ...]],
    made: frozenset[str] = frozenset(),
) -> list[str]:
    """Return each input a call writes into one of several optional arguments its set fills alike.

    The planner writes such an input into the first the tool lists (`_Search.reading`), a choice
    no set makes, so the plan names it with the arguments it chose among.
    """
    found = []
    for call in block.calls:
        for name, ref in call.bindings:
            if not isinstance(ref, Ref) or ref.variable in made:
                continue
            choice = alike.get((call.tool, ref.variable))
            if choice is not None and choice[0] == name:
                found.append(
                    f"{ref} -> {place(call.tool, (name,))}, of {' and '.join(choice)}, sets alike"
                )
        if call.on_error is not None:
            found += _alike(call.on_error, alike, made | {call.result})
        made |= {call.result}
    end = block.end
    if isinstance(end, Branch):
        found += _alike(end.then, alike, made)
        found += _alike(end.otherwise, alike, made)
    return found


def _resting(
    ref: Ref,
    argument: tuple[str, str],
    source: str | None,
    types: Types | None,
    contracts: Mapping[str, Contract],
) -> list[str]:
    """Return what a binding of ``ref`` into ``argument``, a tool and its argument, rests on.

    It rests on a mined type or on an output seen.

    ``source`` is the tool whose result ``ref`` reads, None for a task input. Under mined types
    a slot no observation typed agrees with every argument (`valgebra_planning.mining.Types`),
    so a binding into or out of one rests on the absence of an observation, and is named so: a
    location no call shows keeps no type a merge could refute (Guo et al. 2022, §7.4).
    """
    key = _input_key(ref) if source is None else _result_key(source, ref)
    tool, name = argument
    into = place(tool, (name,))
    found = []
    if types is not None and types.typed(key, ("argument", tool, (name,))):
        found.append(f"{ref} -> {into}")
    elif types is not None:
        found.append(f"{ref} -> {into}, resting on no observation")
    if source is not None and contracts[source].inferred:
        found.append(f"{ref} -> {into}, from the output of {source} as observed")
    if source is not None and contracts[source].declared is not None:
        found.append(f"{ref} -> {into}, from the output of {source} read closed")
    return found


def _readable(values: Validator[Any], consumers: Sequence[Validator[Any]]) -> bool:
    """Return whether some argument or the goal may hold a value of ``values``."""
    return any(_meets(values, consumer) for consumer in consumers)


def predicates(
    contracts: Mapping[str, Contract],
    task: Task,
    policies: Sequence[Policy] = (),
    postconditions: Sequence[Postcondition] = (),
    sets: Mapping[str, Slot] | None = None,
    flows: Sequence[Flow] = (),
) -> list[Predicate]:
    """Return every argument and the goal, and each result or input some of them may read.

    Each set is named by its kind, then a slot's by its tool or input and each step of its path
    apart, so each place is read under a predicate of its own: one abstract variable stands for
    one concrete predicate (Graf and Saidi 1997, §2.2), and a text joining a tool and a path
    would spell the argument ``c`` of ``a.b`` and the argument ``b.c`` of ``a`` alike, reading
    the second under the first's set. A value no argument and no goal can hold is never passed
    on, so its cells cost the search and decide nothing; it is left out, with its reference. The
    sets are gathered in the order of their names, which fixes the cut: valgebra leaves some
    meets undecided, and which ones depends on the order the cut splits by and draws its members
    in, so a listing order of its own would make a library's count that order's. The members a
    policy's guard on a result lists cut the cells too, so the field it reads is held and a test
    can split on it, and so does the field a key test on an acted postcondition's read opens. So
    does each of ``sets``, which the library names, that a test decides a guard by
    (`valgebra_planning._search._deciding`), and the result or the field that test reads is held,
    and the set each of ``flows`` endorses, where a test puts a value in it
    (`valgebra_planning._search._endorsing`).
    """
    named = _named_tests(contracts, policies, sets)
    tested = {(tool, test.path) for tool, tests in named.items() for test in tests}
    listings = [
        (("guard", tool, str(index)), values)
        for tool, held in sorted(_guards(policies).items())
        for index, (_, values) in enumerate(test for guard in held for test in guard.tests)
    ]
    listings += [
        (("telling", tool, str(index)), values)
        for tool, contract in contracts.items()
        for index, (_, values) in enumerate(
            test
            for goal in (task.goal, *(values for values, _ in task.preferred))
            for tests in _recorded(contract, goal).values()
            for test in tests
        )
    ]
    arguments = [slot for contract in contracts.values() for slot in contract.arguments]
    consumers = [slot.values for slot in arguments] + [task.goal]
    consumers += [listed(list(values)) for _, values in listings]
    entries = [(_argument_name(slot), slot.values, slot.schema, slot.root) for slot in arguments]
    entries += [
        (_result_name(slot), slot.values, slot.schema, slot.root)
        for contract in contracts.values()
        for slot in (
            *contract.returned(),
            *_opened({contract.name: contract}, postconditions),
        )
        if (contract.name, slot.path) in tested or _readable(slot.values, consumers)
    ]
    endorsing = [
        rule for rules in _endorsing(contracts, flows, sets).values() for rule in rules.items()
    ]
    slots = {test.slot.path[0]: test.slot for tests in named.values() for test in tests}
    slots |= {test.named: test.slot for _, test in endorsing if test.named}
    entries += [
        (_set_name(name), slot.values, slot.schema, slot.root) for name, slot in slots.items()
    ]
    entries += [
        (_held_name(slot), slot.values, slot.schema, slot.root)
        for slots in task.held.values()
        for slot in slots
        if _readable(slot.values, consumers)
    ]
    entries += [
        (_endorsed_name(flows[at]), test.slot.values, test.slot.schema, test.slot.root)
        for at, test in endorsing
        if not test.named
    ]
    entries.append((_GOAL, task.goal, task.goal_schema, task.goal_schema))
    entries += [
        ((*_GOAL, str(index)), values, schema, schema)
        for index, (values, schema) in enumerate(task.preferred)
    ]
    entries += [
        (name, listed(list(values)), {"enum": list(values)}, {"enum": list(values)})
        for name, values in listings
    ]
    return gather(sorted(entries, key=lambda entry: entry[0]))


def _uncovered(
    block: Block,
    search: _Search,
    where: str = "",
    made: Mapping[str, str] | None = None,
    lacked: tuple[tuple[Ref, str], ...] = (),
) -> list[Uncovered]:
    """Return every stop of a program with the values it leaves uncovered.

    ``lacked`` holds each record and the key a test on the way found it lacking.
    """
    made = dict(made or {})
    found = []
    for call in block.calls:
        if call.on_error is not None:
            at = f"{where}.error:{call.tool}" if where else f"error:{call.tool}"
            found += _uncovered(call.on_error, search, at, made, lacked)
        elif search.ending(call):
            found.append(Uncovered(where, f"an error of {call.tool}", (), 0))
        made[call.result] = call.tool
    return found + _ending_uncovered(block, search, where, made, lacked)


def _ending_uncovered(
    block: Block,
    search: _Search,
    where: str,
    made: Mapping[str, str],
    lacked: tuple[tuple[Ref, str], ...],
) -> list[Uncovered]:
    end = block.end
    if isinstance(end, Branch):
        # A place names each side as the program writes it: a negated test writes `then` last.
        named = {inside: name for _, inside, name in end.written}
        then = f"{where}.{named[True]}" if where else named[True]
        otherwise = f"{where}.{named[False]}" if where else named[False]
        past = (*lacked, (end.ref, end.key)) if end.key else lacked
        lacking = _lacking(end, search, made, otherwise, lacked)
        rest = [lacking] if lacking else _uncovered(end.otherwise, search, otherwise, made, past)
        among = _among(end, then)
        first = [among] if among else _uncovered(end.then, search, then, made, lacked)
        # The stops come in the order the program writes the sides.
        return [*rest, *first] if end.negated else [*first, *rest]
    if not isinstance(end, Stop):
        return []
    cells = search.stops.get(id(end), frozenset())
    examples = tuple(v for i in sorted(cells) for v in search.abstraction.members(i))
    return [Uncovered(where, str(end.ref), examples, search.abstraction.undecided(cells))]


def _lacking(
    end: Branch,
    search: _Search,
    made: Mapping[str, str],
    where: str,
    lacked: tuple[tuple[Ref, str], ...] = (),
) -> Uncovered | None:
    """Return the stop of a key test's side lacking the key, named by the key, or None.

    The stop names the record whole, which no cell holds apart from one carrying the key, so its
    example is a value of the record in a result the contract shows, carrying neither the key nor
    any other a test on the way found the record lacking (``lacked``).
    """
    side, path = end.otherwise, end.ref.path
    if not end.key or side.calls or not isinstance(side.end, Stop) or side.end.ref != end.ref:
        return None
    # A key test the search writes tests a result of a call the path made (`_Search.present`,
    # `_Search.checked`), or a field of one.
    contract = search.contracts[made[end.ref.variable]]
    values = contract.result().values
    wholes = (one for one in (contract.carrying(path), *contract.shown()) if values.is_valid(one))
    lacking = (one for one in (_at(whole, path) for whole in wholes) if isinstance(one, dict))
    keys = {end.key, *(key for ref, key in lacked if ref == end.ref)}
    examples = tuple(itertools.islice((one for one in lacking if keys.isdisjoint(one)), 1))
    return Uncovered(where, str(side.end.ref), examples, 0, lacks=end.key)


def _among(end: Branch, where: str) -> Uncovered | None:
    """Return the stop of a member test's side among its members, uncovered at them, or None.

    There the value tested is one of the members, each a value its slot admits, so they are its
    examples where no cell holds the value, as none holds one no argument and no goal reads.
    """
    side = end.then
    if (
        end.key
        or end.tool
        or side.calls
        or not isinstance(side.end, Stop)
        or side.end.ref != end.ref
    ):
        return None
    return Uncovered(where, str(end.ref), end.values, 0)


def _at(value: Any, path: tuple[str, ...]) -> Any:
    """Return what ``value`` holds at ``path``, or None where it holds nothing there."""
    for key in path:
        value = value.get(key) if isinstance(value, dict) else None
    return value


def _opened(
    contracts: Mapping[str, Contract], postconditions: Sequence[Postcondition]
) -> list[Slot]:
    """Return the field of each acted postcondition's read its key test makes the program hold."""
    opened = []
    for post in postconditions:
        key = _checked_key(post)
        if key is None or post.read not in contracts or not contracts[post.read].results:
            continue
        if is_record(read := contracts[post.read].result()):
            opened.append(field_slot(read, key))
    return opened


def _first_result(task: Task, tools: Iterable[str]) -> int:
    """Return the number the first result is named for: past each held input's and tool's name.

    A result named like an input rebinds it, so a call after it that reads the input reads the
    result, and one named like a tool makes the program call the value it holds, which
    `valgebra_planning.critic` refuses. A tool's alias is a result's name only where its own
    name is (`valgebra_planning.program.alias`), and an input the task does not hold is read by
    no program.
    """
    names = (*task.held, *tools)
    numbers = [int(found[1]) for name in names if (found := _RESULT.fullmatch(name))]
    return max(numbers, default=0) + 1


def _within(
    searches: Sequence[_Search], seek: Callable[[], Plan | None]
) -> tuple[Plan | None, str]:
    """Return the plan ``seek`` finds, or None and why, where a search spent its states first."""
    try:
        return seek(), ""
    except _SpentError:
        return None, _spent([*searches, *searches[0].settlers])


def _bounds(depth: int, expand: int | None) -> tuple[range, int]:
    """Return the bounds the strong search deepens through, and the states a search may expand.

    The bounds are no call, then one more to ``depth``.

    A program of no calls is strong where the start holds the goal, so the bounds start at
    none: from one, a plan bounded at none returns that program as weak. Raises `ValueError`
    for a negative ``depth`` and an ``expand`` below 1, which bound no search.
    """
    if expand is not None and expand < 1:
        message = f"expand is the states a search may expand, 1 or more, not {expand}"
        raise ValueError(message)
    if depth < 0:
        message = f"depth is the calls and tests a path may take, 0 or more, not {depth}"
        raise ValueError(message)
    return range(depth + 1), expand or -1


def plan(
    contracts: Mapping[str, Contract],
    task: Task,
    *,
    depth: int = DEPTH,
    expand: int | None = None,
    seed: int = 0,
    weak: bool = True,
    errors: bool = False,
    policies: Sequence[Policy] = (),
    flows: Sequence[Flow] = (),
    types: Types | None = None,
    postconditions: Sequence[Postcondition] = (),
    sets: Mapping[str, Slot] | None = None,
) -> Plan:
    """Search a program for ``task`` over ``contracts``: strong first, then weak if asked.

    A path of the program takes at most ``depth`` calls and tests, so at a ``depth`` of 0 the
    program returns a value the task holds or there is none. With ``expand``, the search toward
    each goal the task names expands at most that many states, a count that is the same on every
    machine: a program found before they are spent is returned, weighed against those found by
    then, and with none found the reason says what was being searched for. With ``errors``, any
    tool may answer with an error, and every call is retried or given a block for it, as
    `valgebra_planning.verify.verify` holds with the same flag. A call is made only where
    valgebra proves it keeps every policy away from its bad states, and a call a policy needs is
    kept even where no result of it is read, a call it names and does not need is left out; a
    path ends, in a return or a stop, only where no policy holds a pending state. A value
    reaches a flow rule's sink only as `valgebra_planning.verify.verify` holds it with the same
    rules. With mined ``types``, a value fills an argument only where their types agree, and the
    plan names every binding that rests on one. Where ``errors`` is set, a weak program answers
    an error of a call an acted postcondition covers by reading its effect first
    (`_Search.checked`). A task naming fallbacks has the union of its goals for a goal (Cimatti
    et al. 2003, Def. 2.9): where no program is strong toward the first, the search filling each
    stop toward the next is run whether or not ``weak`` is asked, and a program it leaves no
    stop in is strong, and returned. Where it leaves one, as where a call toward the first goal
    rules the next out, ``weak`` returns that program, and without it the one returned is strong
    toward the union, if there is one. Where a policy's guard on a result lists no members, a
    result is tested against one of ``sets``, which the library names, whose test decides it.
    Raises `ValueError` for a task naming an input as a tool, for a tool named ``sets`` beside
    a named set, for two tools one alias spells
    (`valgebra_planning.program.aliases`), as the program written would call one for the other,
    and for a negative ``depth`` and an ``expand`` below 1, which bound no search.
    """
    bounds, most = _bounds(depth, expand)
    fixes(task, contracts)
    unshadowed(contracts, sets or {})
    aliases(contracts)
    first = _first_result(task, contracts)
    # The tools are tried in their names' order, so a server listing them in another order
    # gets the same program.
    contracts = dict(sorted(contracts.items()))
    kept = frozenset(tool for policy in policies for tool in policy.tools()) | frozenset(
        name
        for name, contract in contracts.items()
        if any(policy.hints() & contract.hints for policy in policies)
    )
    kept |= frozenset(post.read for post in postconditions if _checked_key(post) is not None)
    # The reason names an argument of a tool the goal needs even where nothing can call it.
    listed = contracts
    contracts, mattering = _reachable(contracts, task, kept, policies)
    guards = _guards(policies)
    named = _named_tests(contracts, policies, sets)
    endorsing = _endorsing(contracts, flows, sets)
    abstraction = abstract(
        predicates(contracts, task, policies, postconditions, sets, flows), seed=seed
    )
    # A task naming goals in an order gets a search toward each, the first's stops filled from
    # the next's: one toward their union would return in whichever is shallowest.
    names = [(*_GOAL, str(index)) for index in range(len(task.preferred))] or [_GOAL]
    searches = [
        _Search(
            contracts,
            abstraction,
            abstraction.cells_of(abstraction.index(name)),
            errors=errors,
            policies=tuple(policies),
            flows=tuple(flows),
            types=types,
        )
        for name in names
    ]
    # Each constant the task fixes is held under a reference no program names, in the cell its
    # value lies in, and written as the literal once the search returns.
    fixed = {
        (tool, argument): Ref(f"{_CONSTANT}{index}")
        for index, (tool, argument, _) in enumerate(task.constants)
    }
    literals = {fixed[tool, argument]: value for tool, argument, value in task.constants}
    parametric = any(policy.per for policy in policies)
    mints = {name: c.mints for name, c in contracts.items() if c.mints and parametric}
    goals = [values for values, _ in task.preferred] or [task.goal]
    for one, goal in zip(searches, goals, strict=True):
        one.fixed, one.literals, one.guards = fixed, literals, guards
        one.named, one.sets, one.endorsing = named, sets or {}, endorsing
        one.fresh, one.postconditions = frozenset(task.fresh), tuple(postconditions)
        one.mints, one.most = mints, most
        one.goal_values = goal
        one.given_input = min(map(Ref, task.held), key=str, default=None)
    for one, after in itertools.pairwise(searches):
        one.fallback = after
        after.stops, after.settlers = searches[0].stops, searches[0].settlers
    search = searches[0]
    start = _State(
        tuple(
            (ref, frozenset(i for i, c in enumerate(abstraction.cells) if c.values.is_valid(value)))
            for ref, value in literals.items()
        )
        + tuple(
            (Ref(var, slot.path), search.cells_of(_held_name(slot)))
            for var, slots in task.held.items()
            for slot in slots
            if search.holds(_held_name(slot))
        ),
        frozenset(),
        first,
        tuple(frozenset({policy.initial}) for policy in policies),
        reading=task.reads,
        instances=instances.initial(policies),
    )
    if search.reads_labels():
        start = start._replace(labels=tuple([(var, search.labeling(var)) for var in task.held]))
    start = start._replace(
        paired=len({(ref.variable, cells) for ref, cells in start.refs}) < len(start.refs)
    )

    checked = _once(
        partial(
            verify,
            contracts=contracts,
            task=task,
            errors=errors,
            policies=policies,
            flows=flows,
            postconditions=postconditions,
            sets=sets,
        )
    )

    def reading(program: Block) -> _Read:
        return _reading(checked(program))

    tidy = partial(_tidy, stops=search.stops, kept=kept, first=first)
    left = partial(_left, search, start)
    unrepeated = partial(_unrepeated, search=search, start=start)
    changes = (
        _unpadded,
        unrepeated,
        partial(
            _untested,
            left=left,
            fits=partial(_fits, search, start),
            preferring=bool(task.preferred),
        ),
        _test_first,
        unrepeated,
    )

    def tidied(program: Block) -> Block:
        program = _improved(tidy(_literal(program, literals)), reading, changes, tidy)
        return _aimed(program, contracts)

    def alike(program: Block, other: Block) -> bool:
        return proven_as(checked(program), checked, other)

    def planned(
        one: _Search, program: Block, *, strong: bool, gaps: tuple[Uncovered, ...] = ()
    ) -> Plan:
        calls = _calls(program)
        return Plan(
            program,
            strong=strong,
            uncovered=gaps,
            abstraction=abstraction,
            expanded=sum(each.expanded for each in [*searches, *search.settlers]),
            assumed=(
                *_assumed(program, types, contracts),
                *_minted(program, mints, checked),
                *_formats(program, calls, contracts, task, checked),
            ),
            preferred=_preferred(program, contracts, task, sets),
            timing=_timing(program, calls, policies, checked),
            alike=(
                *_alike(program, one.alike),
                *unsaid(program, contracts, task, flows, policies, partial(alike, program), types),
            ),
        )

    found, spent = _within(
        searches,
        partial(
            _sought,
            searches,
            start,
            task,
            bounds,
            weak=weak,
            tidied=tidied,
            planned=planned,
            checked=checked,
        ),
    )
    if found is not None:
        return found
    return Plan(
        None,
        strong=False,
        uncovered=(),
        abstraction=abstraction,
        expanded=sum(one.expanded for one in [*searches, *search.settlers]),
        reason=spent
        or _reason(
            search.cut,
            depth,
            contracts,
            task,
            mattering,
            listed,
            weak=weak,
            unreturned=search.unreturned,
            never=_never(searches, start),
            policies=policies,
            sets=sets,
            flows=flows,
        )
        + _typed_apart(listed, task, types)
        + _unsettled(search.settlers)
        + _given(searches, start),
        cut=search.cut,
    )
