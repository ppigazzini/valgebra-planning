"""The program a search returns among those it finds, which the tools' order would otherwise pick.

The search returns the first program it finds. Among strong ones, each other tool the start may
call first is tried for its own (`_ties`), and each side below the start is weighed again from
where the search found it (`_cheapest`); among weak ones, each opening is tried and ranked by
the share of the outcomes it stops on (`_left`, `_rank`, `_ranked`), until `RANKING` expansions
are spent.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from functools import cache, partial
from typing import TYPE_CHECKING, Any, NamedTuple, cast

from valgebra_planning.program import (
    Block,
    Branch,
    Ref,
    Return,
    Stop,
    steps,
)
from valgebra_planning.verify import Verification

if TYPE_CHECKING:
    from valgebra_planning._search import _Search, _State


#: The expansions spent trying the other first calls once a weak program is found, so the weak
#: program stopping on the smallest share of its outcomes among them is the one returned.
RANKING = 2_000


#: The part of the odds of a stop each call more of a weak program is to take off. The share a
#: program stops on counts each cell as any other, so two a few cells apart are one estimate.
_WORTH = Fraction(1, 100)


class _SpentError(Exception):
    """A search that expanded every state it may, the program it sought not found."""


def _returning(search: _Search, program: Block, checked: Callable[[Block], Verification]) -> bool:
    """Return whether valgebra proves some return of a program the weak search wrote reached.

    A weak program reaches the goal on some execution (Cimatti et al. 2003, Def. 2.10). The
    search finds one over the cells, which keep each part of a set valgebra does not prove
    empty, so they hold more values than any run, and a path through them to a return
    establishes no execution: such an abstraction proves what holds on every path and nothing
    of some path (Godefroid 2014, §7). The program counts only where its verification proves a
    value reaches a return (`Verification.returns`); the last left out is kept for the reason.
    """
    verification = checked(program)
    if verification.returns:
        return True
    search.unreturned = verification
    return False


class _Shares(NamedTuple):
    """What the outcomes of a weak program come to, as `_left` counts them."""

    #: The share stopping, by the errors on the way: none first.
    left: tuple[Fraction, ...]
    #: By the errors on the way, none first, and for each goal of a task naming them in an order
    #: but the last, the share returning in none of the goals up to it: none for a task naming
    #: one goal.
    past: tuple[tuple[Fraction, ...], ...] = ()


def _left(search: _Search, start: _State, program: Block) -> _Shares:
    """Return the shares of its outcomes ``program`` stops on and returns past each goal on.

    A test for an argument parts a value's cells, and its sides take the outcomes in the shares of
    the cells each holds, a cell counted as any other. A test of a result's key or of its members
    parts them in half. A stop ends a leaf of the program's belief execution tree (Bertoli et al.
    2006, Def. 3.6) and takes the share of the outcomes that come to it, so a program that stops on
    part of what another stops on, and on nothing else, leaves a smaller share than it, where a
    count of the cells each stop names reads a second test as a second stop's worth. Stopped
    shares are counted by the errors on the way, none first.

    A return lies in the first goal, in the task's order, that holds it, as the search writes it
    (`_Search.returnable`): a value past a test of its members in the goal holding each member
    (`_Search.observed`), a record past the tests that put it in a goal in that one
    (`_Search.records`), any other in the goal its cells lie inside. A value tested for a key, or
    against members, whose sides no cells of it tell apart, is read as lying in the first, as
    `_fits` reads it fitting.
    """
    goals, one = [search], search.fallback
    while one is not None:
        goals.append(one)
        one = one.fallback
    left = [Fraction(0)]
    past: list[list[Fraction]] = []

    def count(
        block: Block,
        held: dict[Ref, frozenset[int]],
        told: dict[Ref, tuple[Any, ...]],
        made: dict[str, str],
        share: Fraction,
        errors: int,
    ) -> None:
        for call in block.calls:
            if call.on_error is not None:
                count(call.on_error, held, told, made, share, errors + 1)
            elif search.ending(call):
                left.extend([Fraction(0)] * (errors + 2 - len(left)))
                left[errors + 1] += share
            given = search.given(search.contracts[call.tool])
            held = held | {Ref(call.result, path): cells for path, cells in given}
            made = made | {call.result: call.tool}
        end = block.end
        if isinstance(end, Stop):
            left.extend([Fraction(0)] * (errors + 1 - len(left)))
            left[errors] += share
        elif isinstance(end, Return) and len(goals) > 1:
            past.extend([Fraction(0)] * (len(goals) - 1) for _ in range(errors + 1 - len(past)))
            for at in range(_lying(goals, end.ref, held, told, made.get(end.ref.variable))):
                past[errors][at] += share
        elif isinstance(end, Branch):
            cells, (inside, part) = held.get(end.ref, frozenset()), _parted(search, end, held)
            members = told | {end.ref: end.values} if end.values else told
            inner, outer = held | {end.ref: inside}, held | {end.ref: cells - inside}
            count(end.then, inner, members, made, share * part, errors)
            count(end.otherwise, outer, told, made, share * (1 - part), errors)

    count(program, dict(search.held(start)), {}, {}, Fraction(1), 0)
    return _Shares(tuple(left), tuple(map(tuple, past)))


def _parted(
    search: _Search, end: Branch, held: Mapping[Ref, frozenset[int]]
) -> tuple[frozenset[int], Fraction]:
    """Return the cells of the value a test reads that its ``then`` side holds, and its share.

    A test for an argument parts the value's cells, and a test of a key or of members, whose
    sides no cells tell apart, parts the outcomes in half and holds no cell on its ``then`` side.
    """
    cells = held.get(end.ref)
    if not (cells and end.tool):
        return frozenset(), Fraction(1, 2)
    inside = cells & search.taken_by(end)
    return inside, Fraction(len(inside), len(cells))


def _lying(
    goals: Sequence[_Search],
    ref: Ref,
    held: Mapping[Ref, frozenset[int]],
    told: Mapping[Ref, tuple[Any, ...]],
    tool: str | None,
) -> int:
    """Return the first of ``goals`` a return of ``ref`` lies in, as `_left` reads it.

    ``tool`` is the one whose result ``ref`` reads, None for an input. It is the last where no goal
    before it holds the return, as a stop filled toward it returns there.
    """
    listed = told.get(ref)
    for at, goal in enumerate(goals[:-1]):
        if listed is None:
            tests = goal.records(goal.contracts[tool]).get(ref.path, ()) if tool else ()
            past = [told.get(Ref(ref.variable, path)) == values for path, values in tests]
            if held.get(ref, frozenset()) <= goal.goal or (past and all(past)):
                return at
        elif all(goal.goal_values.is_valid(value) for value in listed):
            return at
    return len(goals) - 1


def _fits(search: _Search, start: _State, program: Block) -> bool:
    """Return whether each value ``program`` uses lies in the cells its use takes, as they tell.

    A call takes the cells of its argument's set and a return those of the goal, or of a goal a
    stop is filled toward. A value the cells hold outside it leaves a link the verifier does not
    prove, so a program that does not fit is not asked of it. A value tested for a key or against
    members, whose sides no cells of it tell apart, is read as fitting past the test.
    """
    goal, after = search.goal, search.fallback
    while after is not None:
        goal, after = goal | after.goal, after.fallback

    def fits(block: Block, held: dict[Ref, frozenset[int]]) -> bool:
        for call in block.calls:
            contract = search.contracts[call.tool]
            for name, given in call.bindings:
                if isinstance(given, Ref) and not held.get(given, frozenset()) <= search.taken(
                    contract, contract.argument(name)
                ):
                    return False
            if call.on_error is not None and not fits(call.on_error, held):
                return False
            held = held | {Ref(call.result, path): cells for path, cells in search.given(contract)}
        end = block.end
        if isinstance(end, Return):
            return held.get(end.ref, frozenset()) <= goal
        if not isinstance(end, Branch):
            return True
        then, otherwise = search.narrowed_by(end, held)
        return fits(end.then, held | then) and fits(end.otherwise, held | otherwise)

    return fits(program, dict(search.held(start)))


def _returned(block: Block) -> Iterator[str]:
    """Yield the variable each path of ``block`` returns a value of, its error blocks' too."""
    for call in block.calls:
        if call.on_error is not None:
            yield from _returned(call.on_error)
    if isinstance(block.end, Return):
        yield block.end.ref.variable
    elif isinstance(block.end, Branch):
        yield from _returned(block.end.then)
        yield from _returned(block.end.otherwise)


def _called(block: Block) -> int:
    """Return the most calls a path of ``block`` makes where no tool errs."""
    sides = (block.end.then, block.end.otherwise) if isinstance(block.end, Branch) else ()
    return len(block.calls) + max(map(_called, sides), default=0)


#: What ranks a weak program, the least first (`_rank`).
_Rank = tuple[
    Fraction | float,
    tuple[Fraction | float, ...],
    int,
    tuple[tuple[Fraction, tuple[Fraction, ...]], ...],
]


def _rank(shares: _Shares, called: int) -> _Rank:
    """Return what ranks a weak program whose outcomes come to ``shares`` past ``called`` calls.

    The odds of a stop where no tool errs, each call weighed as `_WORTH` of them; then, where the
    task names goals in an order, for each goal but the last the odds of a stop or of a value
    returned in none of the goals up to it, weighed alike; then the calls; then for each count of
    errors the share stopping and the share returned past each goal.
    """
    left, past = shares.left, shares.past
    width = len(past[0]) if past else 0
    sides = [
        (
            left[at] if at < len(left) else Fraction(0),
            past[at] if at < len(past) else (Fraction(0),) * width,
        )
        for at in range(max(len(left), len(past)))
    ]
    stops, beyond = sides[0]
    later = tuple(_odds(stops + share, called) for share in beyond)
    return _odds(stops, called), later, called, tuple(sides[1:])


def _odds(share: Fraction, called: int) -> Fraction | float:
    """Return the odds of the outcomes ``share`` of them against the rest, past ``called`` calls.

    Each call is weighed as `_WORTH` of them: a count of cells is an estimate, so a call more is
    to take a hundredth off the odds.
    """
    rest = 1 - share
    return share / rest / _weight(called) if rest else math.inf


@cache
def _weight(called: int) -> Fraction:
    """Return what ``called`` calls leave of the odds they weigh, each `_WORTH` of them."""
    return (1 - _WORTH) ** called


def _ranked(
    search: _Search,
    start: _State,
    depth: int,
    tidied: Callable[[Block], Block],
    checked: Callable[[Block], Verification],
) -> tuple[Block, tuple[str, ...]] | None:
    """Return the weak program stopping on the smallest share of outcomes among the openings tried.

    Beside it is each other tool one ranking as it does calls first, by name (`Plan.ties`).

    The search returns the first weak program it finds, which the tools' order decides, so each tool
    the start may call first is tried for its own, then each test of a value it holds
    (`_Search.opened`), each searched again within fewer steps where its program takes every step of
    the bound, while the shorter ranks no worse (`_shortest`); once one is found, the others are
    tried until `RANKING` more expansions are spent. A weak plan for a goal is one some execution
    reaches it on (Cimatti et al. 2003, Def. 2.10), and of two such, the one stopping on less of
    what its values may hold (`_left`) covers more of it. What no tool's error leads to is counted
    first: a program stopping only in error blocks reaches the goal on every outcome of the calls
    that answer, strong over the domain with no error (Cimatti et al. 2003, Def. 2.1), where one
    stopping on a path no error took leaves inputs uncovered whatever the tools do, as a read of a
    booking that may not exist does in place of the booking. A run makes the calls of that path
    whether or not one errs, so a call more is to lower the odds of a stop there by a hundredth
    (`_rank`), and of two leaving as much the one making fewer ranks first: none is made for a
    second value to try again with. Then what one error leads to is counted before what two lead to,
    and so on: a program that calls another tool where the first errs stops only where both do.
    Where the task names goals in an order, each share stopping is followed by the share returned
    past each goal, as a strategy wins the goal it can be sure of before it keeps a better one open
    (De Giacomo et al. 2025, Def. 4): a stop filled toward a later goal leaves no stop, and a return
    in an earlier goal keeps the better one. A tie goes to the earlier opening, a call before a test
    and an earlier tool by name before a later one. The first in that order whose verification
    proves a return reached is returned (`_returning`).
    """
    if not depth:
        # A call takes a step of the bound, so none is made at the bound of none: the start, where
        # the strong search returned no value, is the one path, and the bound cuts it.
        search.cut = 1
        return None
    if search.expanded == search.most:
        raise _SpentError
    search.expanded += 1
    ranked: dict[tuple[Any, ...], Block] = {}
    budget: int | None = None
    openings = itertools.chain(
        (partial(search.call, start, it, weak=True) for it in search.contracts.values()),
        (partial(search.opened, start, *test) for test in search.splits(start)),
    )
    for order, opening in enumerate(openings):
        if budget is not None and search.expanded >= budget:
            break
        try:
            found = opening(depth)
        except _SpentError:
            if budget is None:
                raise
            break
        if found is None:
            continue
        program, rank = _shortest(search, start, opening, (depth, found), tidied)
        ranked[*rank, order] = program
        if budget is None:
            budget = search.expanded + RANKING
    # Verify in the ranking's order, so a plan whose first program counts verifies one.
    keys = iter(sorted(ranked))
    best = next((key for key in keys if _returning(search, ranked[key], checked)), None)
    if best is None:
        return None
    alike = [ranked[key] for key in itertools.takewhile(lambda key: key[:-1] == best[:-1], keys)]
    chosen = _opening(ranked[best])
    tied = [
        tool
        for program in alike
        if (tool := _opening(program)) not in {None, chosen}
        and _returning(search, program, checked)
    ]
    return ranked[best], tuple(dict.fromkeys(filter(None, tied)))


def _opening(program: Block) -> str | None:
    """Return the tool a program calls first, or None where it calls none.

    It is read below the tests the program opens with, on the side each holds, where a guarded
    call makes it.
    """
    while not program.calls and isinstance(program.end, Branch):
        program = program.end.then
    return program.calls[0].tool if program.calls else None


def _shortest(
    search: _Search,
    start: _State,
    opening: Callable[[int], Block | None],
    reached: tuple[int, Block],
    tidied: Callable[[Block], Block],
) -> tuple[Block, _Rank]:
    """Return the shortest program ``opening`` reaches that ranks no worse than the one ``reached``.

    ``reached`` is the bound and the program the search found within it. The search returns the
    first program it finds, and past a call it searches on before it tests the guard a policy
    reads off the result (`_Search.rest`), so it reaches the test only where no further call fits:
    a question is asked again on the answer before it, once for each step of the bound, and the
    program found takes every step of it. A weak plan has no length (Cimatti et al. 2003, Def.
    2.10), and a call more is to lower the odds of a stop by a hundredth (`_rank`), so where the
    program found takes every step of its bound, the opening is searched again within the steps
    of the program kept less one, and the shorter kept where it ranks no worse, until none is
    found, one ranks worse or one takes fewer steps than its bound. The paths those searches cut
    are no paths the plan's bound cut, so the count of those stays the first search's. The rank
    is returned beside it.
    """
    bound, found = reached
    program = tidied(found)
    rank = _rank(_left(search, start, program), _called(program))
    cut = search.cut
    while steps(found) == bound and (bound := min(bound, steps(program)) - 1) > 0:
        try:
            again = opening(bound)
        except _SpentError:
            again = None
        if again is None:
            break
        found, shorter = again, tidied(again)
        ranked = _rank(_left(search, start, shorter), _called(shorter))
        if ranked > rank:
            break
        program, rank = shorter, ranked
    search.cut = cut
    return program, rank


def _ties(search: _Search, start: _State, bound: int, program: Block) -> dict[str, Block]:
    """Return the strong programs within ``bound``, each by the tool it calls first.

    The search returns the first strong program it finds, which the tools' order decides, so
    each other tool the start may call first is tried for its own at the bound the program was
    found within (Cimatti et al. 2003, Def. 2.10), until `RANKING` expansions are spent. The
    search's own leads them, and the others follow in their tools' order. The
    program is the search's own, before it is tidied. One calling nothing (`_opening`), a return of
    what the task holds, has no tie.
    """
    chosen = _opening(program)
    if chosen is None:
        return {}
    budget = search.expanded + RANKING
    tied = {chosen: program}
    for name, contract in search.contracts.items():
        if search.expanded >= budget:
            break
        if name == chosen:
            continue
        search.cut = 0
        try:
            found = search.call(start, contract, bound, weak=False)
        except _SpentError:
            break
        if found is not None:
            tied[name] = found
    return tied


class _Weighing:
    """The program `_cheapest` keeps, it tidied and its cost, and the expansions it may spend."""

    def __init__(self, search: _Search, tidied: Callable[[Block], Block], program: Block) -> None:
        self.search, self.tidied, self.program = search, tidied, program
        self.best = tidied(program)
        self.cost = _cost(search, self.best)
        self.budget = search.expanded + RANKING


def _cost(search: _Search, program: Block) -> tuple[int, ...]:
    """Return the calls that may act on each run of ``program`` where no tool errs, dearest first.

    Its first is the program's worst case (`_Search.acting`), and two programs alike there are
    told apart by their next dearest run, and so on.
    """
    return tuple(sorted(_runs(search, program), reverse=True))


def _runs(search: _Search, block: Block) -> list[int]:
    """Return the calls that may act on each path of ``block`` where no tool errs."""
    own = sum("readOnlyHint" not in search.contracts[call.tool].hints for call in block.calls)
    end = block.end
    if not isinstance(end, Branch):
        return [own]
    return [own + more for side in (end.then, end.otherwise) for more in _runs(search, side)]


def _cheapest(search: _Search, program: Block, tidied: Callable[[Block], Block]) -> Block:
    """Return the strong ``program``, tidied, each side swapped where the whole then costs less.

    The strong search deepens its bound from the start, so the side the bound is cut on takes
    the fewest steps it may; a side of a test with steps to spare keeps the first program the
    tools' order reaches within them. A program's worst case is the cost of its dearest run
    (Aineto and Scala 2025, Def. 6), so each side `_Search.solve` found is weighed against a
    program from each other tool, from the same state within the same bound, until `RANKING`
    expansions are spent, and takes its place where the whole program, tidied as a plan is, then
    costs less (`_cost`): a call tidying leaves out costs nothing, and of two programs with one
    worst case, the one whose next dearest run costs less is kept, so two sides as dear as each
    other are each swapped. The sides are weighed from the start down, each one's in turn.
    """
    weighing = _Weighing(search, tidied, program)
    _weigh(weighing, ())
    return weighing.best


def _weigh(weighing: _Weighing, at: tuple[bool, ...]) -> None:
    """Weigh each side of the test ending the block ``at`` names, and their sides in turn."""
    if isinstance(_at(weighing.program, at).end, Branch):
        _side(weighing, (*at, True))
        _side(weighing, (*at, False))


def _side(weighing: _Weighing, at: tuple[bool, ...]) -> None:
    """Put in place of the side ``at`` names the program from where it was found costing least."""
    search, side = weighing.search, _at(weighing.program, at)
    found = search.solved.get(id(side))
    if found is not None and found.program is side:
        tools = search.contracts.values()
        for contract in itertools.takewhile(lambda _: search.expanded < weighing.budget, tools):
            # The side is the program the search found from this tool first.
            if contract.name == found.tool:
                continue
            try:
                other = search.call(found.state, contract, found.depth, weak=False)
            except _SpentError:
                return
            if other is None:
                continue
            whole = _put(weighing.program, at, other)
            tidied = weighing.tidied(whole)
            cost = _cost(search, tidied)
            if cost < weighing.cost:
                weighing.program, weighing.best, weighing.cost = whole, tidied, cost
    _weigh(weighing, at)


def _at(block: Block, at: tuple[bool, ...]) -> Block:
    """Return the block ``at`` names below ``block``: of each test, its holding side for `True`."""
    for holding in at:
        end = cast("Branch", block.end)
        block = end.then if holding else end.otherwise
    return block


def _put(block: Block, at: tuple[bool, ...], side: Block) -> Block:
    """Return ``block`` with ``side`` in place of the block ``at`` names."""
    if not at:
        return side
    end = cast("Branch", block.end)
    if at[0]:
        return Block(block.calls, replace(end, then=_put(end.then, at[1:], side)))
    return Block(block.calls, replace(end, otherwise=_put(end.otherwise, at[1:], side)))
