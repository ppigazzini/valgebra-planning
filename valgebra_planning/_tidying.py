"""The program a search found, rewritten into the one `valgebra_planning.planner.plan` returns.

A call nothing reads is left out (`_prune`), and one a policy names only where the program's
links read the same without it (`_unpadded`); a read made again with no call that may act
between is left out (`_unrepeated`); a call one branch alone reads moves into it where every
link and every stop read as before (`_test_first`); and a test is named for the argument its
value is given to (`_aimed`). `_improved` makes the changes in turn, tidying after each.
"""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, NamedTuple

from valgebra_planning._ranking import _called, _returned, _Shares
from valgebra_planning.contracts import (
    Contract,
    Slot,
    Task,
)
from valgebra_planning.program import (
    Block,
    Branch,
    Call,
    Const,
    For,
    Next,
    Ref,
    Return,
    Stop,
    render,
    renumber,
    sided,
)
from valgebra_planning.verify import Verification, verify

if TYPE_CHECKING:
    from valgebra_planning._search import _Search, _State


def _refs(block: Block) -> set[Ref]:
    """Return every reference a block reads, in its calls, its ending and below."""
    read = {ref for call in block.calls for _, ref in call.bindings if isinstance(ref, Ref)}
    for call in block.calls:
        if call.on_error is not None:
            read |= _refs(call.on_error)
    end = block.end
    if not isinstance(end, Next):
        read.add(end.ref)
    if isinstance(end, Branch):
        read |= _refs(end.then) | _refs(end.otherwise)
    elif isinstance(end, For):
        read |= _refs(end.body) | _refs(end.after)
    return read


def _reads(block: Block) -> set[str]:
    """Return every variable a block reads, in its calls, its ending and below."""
    return {ref.variable for ref in _refs(block)}


def _pair_stops(first: Block, second: Block, stops: dict[int, frozenset[int]]) -> None:
    """Give each stop of ``first`` the uncovered cells of the stop beside it in ``second``."""
    for one, other in zip(first.calls, second.calls, strict=False):
        if one.on_error is not None and other.on_error is not None:
            _pair_stops(one.on_error, other.on_error, stops)
    if isinstance(first.end, Stop) and isinstance(second.end, Stop):
        held = stops.get(id(first.end), frozenset())
        stops[id(first.end)] = held | stops.get(id(second.end), frozenset())
    elif isinstance(first.end, Branch) and isinstance(second.end, Branch):
        _pair_stops(first.end.then, second.end.then, stops)
        _pair_stops(first.end.otherwise, second.end.otherwise, stops)


def _prune(block: Block, stops: dict[int, frozenset[int]], kept: frozenset[str]) -> Block:
    """Drop calls nothing reads, then collapse a branch whose two sides read the same.

    A call can act on the world, so one whose result no later step reads is not made. A
    branch whose sides are one program holds on the union of the two narrowed values, since
    each link held on each side; its test is dropped and its stops cover both sides.
    """
    end = block.end
    if isinstance(end, Branch):
        then, otherwise = _prune(end.then, stops, kept), _prune(end.otherwise, stops, kept)
        if render(then) == render(otherwise):
            _pair_stops(then, otherwise, stops)
            block = Block((*block.calls, *then.calls), then.end)
        else:
            block = Block(block.calls, sided(end, then, otherwise))
    calls = [
        call
        if call.on_error is None
        else Call(
            call.tool, call.bindings, call.result, call.retry, _prune(call.on_error, stops, kept)
        )
        for call in block.calls
    ]
    for at in range(len(calls) - 1, -1, -1):
        later = Block(tuple(calls[at + 1 :]), block.end)
        if calls[at].tool not in kept and calls[at].result not in _reads(later):
            del calls[at]
    return Block(tuple(calls), block.end)


#: What a verification says of a program (`_reading`): its links not proven, and where it stops.
_Read = tuple[Sequence[tuple[str, str]], Sequence[str]]


#: Where a call stands in a program: each step a block index, a branch side, an error block or a
#: loop's body or what follows it.
_Address = tuple[tuple[str, int], ...]


def _unread(block: Block, at: _Address = ()) -> list[_Address]:
    """Return where each call whose result nothing after it reads stands, below ``block``."""
    found: list[_Address] = []
    for index, call in enumerate(block.calls):
        if call.result not in _reads(Block(block.calls[index + 1 :], block.end)):
            found.append((*at, ("call", index)))
        if call.on_error is not None:
            found += _unread(call.on_error, (*at, ("error", index)))
    end = block.end
    if isinstance(end, Branch):
        found += _unread(end.then, (*at, ("then", 0))) + _unread(end.otherwise, (*at, ("else", 0)))
    elif isinstance(end, For):
        found += _unread(end.body, (*at, ("body", 0))) + _unread(end.after, (*at, ("after", 0)))
    return found


def _changed(block: Block, at: _Address, change: Callable[[Block, int], Block]) -> Block:
    """Return ``block`` with ``change`` applied to the block holding the call ``at`` names.

    ``change`` takes that block and the call's index in it; every other part is kept as it is.
    """
    (kind, index), *rest = at
    calls, end = list(block.calls), block.end
    if kind == "call":
        return change(block, index)
    if kind == "error" and (call := calls[index]).on_error is not None:
        kept = _changed(call.on_error, tuple(rest), change)
        calls[index] = Call(call.tool, call.bindings, call.result, call.retry, kept)
    elif isinstance(end, Branch):
        then = _changed(end.then, tuple(rest), change) if kind == "then" else end.then
        otherwise = (
            _changed(end.otherwise, tuple(rest), change) if kind == "else" else end.otherwise
        )
        end = sided(end, then, otherwise)
    elif isinstance(end, For):
        body = _changed(end.body, tuple(rest), change) if kind == "body" else end.body
        after = _changed(end.after, tuple(rest), change) if kind == "after" else end.after
        end = For(end.ref, end.item, body, after)
    return Block(tuple(calls), end)


def _without(block: Block, at: _Address) -> Block:
    """Return ``block`` with the call ``at`` names left out; every other part is kept as it is."""

    def left_out(holder: Block, index: int) -> Block:
        return Block(holder.calls[:index] + holder.calls[index + 1 :], holder.end)

    return _changed(block, at, left_out)


def _spares(block: Block, result: str) -> bool:
    """Return whether some path through ``block`` reads nothing of ``result``."""
    end = block.end
    if result in _reads(Block(block.calls, Next())):
        return False
    if isinstance(end, Branch) and end.ref.variable != result:
        return _spares(end.then, result) or _spares(end.otherwise, result)
    return result not in _reads(Block((), end))


def _sinkable(block: Block, at: _Address = ()) -> list[tuple[_Address, str]]:
    """Return each call before a test that may move into its branches, and which, or ``both``.

    A call may move where neither the test nor a call after it reads its result, into the one
    branch reading it, or, where neither does, as a call a policy keeps, into either. Where both
    branches read it and some path below reads none of it, it may move into both, and on from there.
    """
    found: list[tuple[_Address, str]] = []
    end = block.end
    if isinstance(end, Branch):
        for index, call in enumerate(block.calls):
            if call.result == end.ref.variable or call.result in _reads(
                Block(block.calls[index + 1 :], Next())
            ):
                continue
            read = {
                side: call.result in _reads(branch)
                for side, branch in (("then", end.then), ("else", end.otherwise))
            }
            sides = [side for side, reads in read.items() if reads] or list(read)
            if all(read.values()):
                spares = _spares(end.then, call.result) or _spares(end.otherwise, call.result)
                sides = ["both"] if spares else []
            found += [((*at, ("call", index)), side) for side in sides]
    for index, call in enumerate(block.calls):
        if call.on_error is not None:
            found += _sinkable(call.on_error, (*at, ("error", index)))
    if isinstance(end, Branch):
        found += _sinkable(end.then, (*at, ("then", 0)))
        found += _sinkable(end.otherwise, (*at, ("else", 0)))
    elif isinstance(end, For):
        found += _sinkable(end.body, (*at, ("body", 0))) + _sinkable(end.after, (*at, ("after", 0)))
    return found


def _sunk(side: str) -> Callable[[Block, int], Block]:
    """Return the change moving a block's call into the ``side`` branch of its test, or ``both``."""

    def sink(holder: Block, index: int) -> Block:
        call, end = holder.calls[index], holder.end
        if not isinstance(end, Branch):
            return holder
        then, otherwise = end.then, end.otherwise
        if side != "else":
            then = Block((call, *then.calls), then.end)
        if side != "then":
            otherwise = Block((call, *otherwise.calls), otherwise.end)
        branch = sided(end, then, otherwise)
        return Block(holder.calls[:index] + holder.calls[index + 1 :], branch)

    return sink


def _test_first(program: Block, reading: Callable[[Block], object]) -> Block:
    """Move each call past the tests that stand before every path reading it, if nothing else moves.

    The search makes a call where it first may, so a call whose result some paths alone read
    stands before the test, made on a path that never reads it: a confirmation asked before
    the distance test that decides whether the grasp it confirms is made at all, or a robot's "I
    could not pick it up", which the missed grasp and the person's no return, said before either. A
    call a path below both branches never reads is made in each (`_sinkable`). Observing first
    is the order to prefer, since an action can always be postponed to observing, while
    information may be lost after acting (Bertoli et al. 2006, §6.2). Moving a call may move an
    implicit flow, an obligation or an error block, so the program is verified again and the move
    kept only where every link and every stop read as before.
    """
    while True:
        for at, side in _sinkable(program):
            moved = _changed(program, at, _sunk(side))
            if reading(moved) == reading(program):
                program = moved
                break
        else:
            return program


def _untested(
    program: Block,
    reading: Callable[[Block], _Read],
    left: Callable[[Block], _Shares],
    fits: Callable[[Block], bool],
    *,
    preferring: bool,
) -> Block:
    """Leave out each test one side of which does for both.

    The search tests a result for a key, or a value for an argument, before a call it then finds no
    use for, and a side that reads nothing of the test answers for the other. The test goes where
    that side stands alone with each link not proven as it was, and stops on no larger a share of
    the outcomes (`_left`), so the program reaches the goal wherever it did. Most sides rest on
    their test, and the cells tell so (`_fits`) with no verification. An observation splits a
    belief, and a program good from the whole of it needs none (Bertoli et al. 2006, Def. 3.6).
    Where the task prefers one goal to another, ``preferring``, no side that returns goes: it may
    return in the one preferred.
    """
    while tests := _testing(program):
        share = left(program).left
        for at, then in itertools.product(tests, (True, False)):
            smaller = _changed(program, at, partial(_alone, then=then, preferring=preferring))
            if (
                smaller != program
                and left(smaller).left <= share
                and fits(smaller)
                and reading(smaller)[0] == reading(program)[0]
            ):
                program = smaller
                break
        else:
            break
    return program


def _testing(block: Block, at: _Address = ()) -> list[_Address]:
    """Return where each test below ``block`` stands, an outer one first."""
    found: list[_Address] = []
    for index, call in enumerate(block.calls):
        if call.on_error is not None:
            found += _testing(call.on_error, (*at, ("error", index)))
    end = block.end
    if isinstance(end, Branch):
        found.append((*at, ("call", 0)))
        found += _testing(end.then, (*at, ("then", 0)))
        found += _testing(end.otherwise, (*at, ("else", 0)))
    return found


def _alone(holder: Block, _: int, *, then: bool, preferring: bool) -> Block:
    """Return a block ending as one side of its test does, or the block where that side may not.

    It may not where it stops on the value tested, since the stop names what the test left of it,
    where it gives the value to the argument tested or reads the key tested, which the test proves,
    and where it calls more than the other side, which returns on less.
    """
    end = holder.end
    if not isinstance(end, Branch):
        return holder
    side, other = (end.then, end.otherwise) if then else (end.otherwise, end.then)
    if (
        any(isinstance(ending, Stop) and ending.ref == end.ref for ending in _endings(side))
        or (end.tool, end.argument) in _taking(side, end.ref)
        or (then and end.key and Ref(end.ref.variable, (*end.ref.path, end.key)) in _refs(side))
        or ((preferring or _called(side) > _called(other)) and any(_returned(other)))
    ):
        return holder
    return Block((*holder.calls, *side.calls), side.end)


def _endings(block: Block) -> Iterator[Return | Stop | For | Next]:
    """Yield how each path of ``block`` ends, its error blocks' paths first."""
    for call in block.calls:
        if call.on_error is not None:
            yield from _endings(call.on_error)
    if isinstance(block.end, Branch):
        yield from _endings(block.end.then)
        yield from _endings(block.end.otherwise)
    else:
        yield block.end


def _taking(block: Block, ref: Ref) -> list[tuple[str, str]]:
    """Return each tool and argument ``block`` gives ``ref`` to, in the order it makes the calls."""
    found: list[tuple[str, str]] = []
    for call in block.calls:
        found += [(call.tool, name) for name, given in call.bindings if given == ref]
        if call.on_error is not None:
            found += _taking(call.on_error, ref)
    end = block.end
    if isinstance(end, Branch):
        found += _taking(end.then, ref) + _taking(end.otherwise, ref)
    return found


def _aimed(program: Block, contracts: Mapping[str, Contract]) -> Block:
    """Name each test of an argument for a call its ``then`` side gives the value to.

    The search tests a value for the argument of one tool, and may then give it to another tool
    whose argument takes the same set: where the first call is left out, the test is named for the
    other, the one the program makes.
    """
    for at in _testing(program):
        program = _changed(program, at, partial(_named, contracts=contracts))
    return program


def _named(holder: Block, _: int, *, contracts: Mapping[str, Contract]) -> Block:
    """Return the block with its test naming an argument of the same set its value is given to."""
    end = holder.end
    # A test of a set the library names is of no argument, and keeps the name it is read by.
    if not isinstance(end, Branch) or end.tool not in contracts:
        return holder
    given = _taking(end.then, end.ref)
    if (end.tool, end.argument) in given:
        return holder
    mine = contracts[end.tool].argument(end.argument).values
    for tool, argument in given:
        theirs = contracts[tool].argument(argument).values
        if mine.relation_to(theirs) == theirs.relation_to(mine) == "subset":
            return Block(holder.calls, Branch(end.ref, tool, argument, end.then, end.otherwise))
    return holder


def _once(checked: Callable[[Block], Verification]) -> Callable[[Block], Verification]:
    """Return ``checked`` asking once of each program, told apart by its text.

    A weak program is weighed, tidied and read for its timing. Its text stands for it, since a test
    may list an array, which Python hashes by no value, and Python holds ``True == 1``. The
    program last asked of is told by itself, its text unread.
    """
    kept: dict[str, Verification] = {}
    last: list[Block] = []
    found: list[Verification] = []

    def asked(program: Block) -> Verification:
        if not last or last[0] is not program:
            text = render(program)
            if text not in kept:
                kept[text] = checked(program)
            last[:], found[:] = [program], [kept[text]]
        return found[0]

    return asked


def _reading(checked: Verification) -> _Read:
    """Return what a verification says of a program: its links not proven, and where it stops.

    Each is read once: a walk split into cases at a call a result guard reads meets one stop
    once a case, and a call nothing needs makes more cases, not another stop.
    """
    unproven = sorted(
        {(link.claim, link.verdict) for link in checked.links if link.verdict != "proven"}
    )
    return unproven, sorted({gap.ref for gap in checked.gaps})


def _unpadded(program: Block, reading: Callable[[Block], _Read]) -> Block:
    """Leave out each call nothing reads wherever the program's links read the same without it.

    A call a policy names is kept by the search even where nothing reads its result, since it
    may move the policy, and the search holds no policy state to tell. The verifier does: a
    call the program needs leaves a policy's link refuted, undecided or pending without it, and
    one it does not need leaves every link as it was. Its error block goes with it, so a program
    stops where it did, and no more on an error of a call it does not need.
    """
    while True:
        for at in _unread(program):
            smaller = _without(program, at)
            if reading(smaller)[0] == reading(program)[0]:
                program = smaller
                break
        else:
            return program


class _Known(NamedTuple):
    """What a path of a program knows: what it read, and what each value may still hold."""

    #: The cells each value lies in past the tests on the path.
    held: Mapping[Ref, frozenset[int]]
    #: The result of each read-only call no call that may act came after, by the call.
    read: Mapping[tuple[str, tuple[tuple[str, Ref | Const], ...]], str]
    #: The side taken by each test its value's cells do not tell, as one of a key, by the test.
    told: Mapping[tuple[object, ...], bool]
    #: The result that stands for each read left out.
    same: Mapping[str, str]
    #: What each field that repeats an argument of its call was called with (`Contract.echoes`).
    echoed: Mapping[Ref, Ref | Const]

    def ref(self, given: Ref) -> Ref:
        """Return a reference to a read left out as one to the read it repeats."""
        return Ref(self.same.get(given.variable, given.variable), given.path)

    def asked(
        self, call: Call, bindings: Sequence[tuple[str, Ref | Const]]
    ) -> tuple[str, tuple[tuple[str, Ref | Const], ...]]:
        """Return the question ``call`` asks, a field that repeats an argument read as that one."""
        if not self.echoed:
            return call.tool, tuple(bindings)
        return call.tool, tuple(
            (name, self.echoed.get(given, given) if isinstance(given, Ref) else given)
            for name, given in bindings
        )


def _unrepeated(
    program: Block, reading: Callable[[Block], _Read], search: _Search, start: _State
) -> Block:
    """Leave out each read made again where no call that may act stands between the two.

    The search makes a read again past a call that may act, which may change what it reads (Mansoor
    et al. 2026, §4.1), and where the program then needs no such call (`_unpadded`) the second read
    is the first one's: its result stands for both, and a test the path decided already has one
    side. So a program that looks an order up, finds none and looks it up again stops where it
    found none. A field the library says repeats an argument holds that argument's value, which
    each run checks (`Contract.echoes`), so a read asked with either asks one question. The change
    is kept where each link not proven is as it was.
    """
    once = _read_once(program, _Known(dict(search.held(start)), {}, {}, {}, {}), search)
    if once == program or reading(once)[0] != reading(program)[0]:
        return program
    return once


def _read_once(block: Block, known: _Known, search: _Search) -> Block:
    """Return ``block`` with each read ``known`` holds left out, each stop's cells kept."""
    calls: list[Call] = []
    for call in block.calls:
        bindings = tuple(
            (name, given if isinstance(given, Const) else known.ref(given))
            for name, given in call.bindings
        )
        asked, contract = known.asked(call, bindings), search.contracts[call.tool]
        if asked in known.read:
            known = known._replace(same={**known.same, call.result: known.read[asked]})
            continue
        acts = "readOnlyHint" not in contract.hints
        known = known._replace(read={}) if acts else known
        failed = call.on_error and _read_once(call.on_error, known, search)
        same = bindings == call.bindings and failed is call.on_error
        calls.append(call if same else replace(call, bindings=bindings, on_error=failed))
        fields = {Ref(call.result, path): cells for path, cells in search.given(contract)}
        read = known.read if acts else {**known.read, asked: call.result}
        known = known._replace(held={**known.held, **fields}, read=read)
        if contract.echoes:
            given = dict(asked[1])
            echoed = {
                Ref(call.result, at): given[one] for at, one in contract.echoes if one in given
            }
            known = known._replace(echoed={**known.echoed, **echoed})
    end = block.end
    if not isinstance(end, Branch):
        ended = end if isinstance(end, For | Next) else type(end)(known.ref(end.ref))
        search.stops[id(ended)] = search.stops.get(id(end), frozenset())
        return Block((*calls,), ended)
    sides = [_read_once(side, past, search) for side, past in _sides(end, known, search)]
    if len(sides) == 1:
        return Block((*calls, *sides[0].calls), sides[0].end)
    return Block((*calls,), sided(end, *sides, known.ref(end.ref)))


def _sides(end: Branch, known: _Known, search: _Search) -> list[tuple[Block, _Known]]:
    """Return each side of a test a path may take, with what it knows there."""
    ref = known.ref(end.ref)
    cells = known.held.get(ref)
    if not end.tool or not cells:
        test = ref, end.tool, end.argument, json.dumps(end.values), end.key
        return [
            (side, known._replace(told={**known.told, test: holds}))
            for side, holds in ((end.then, True), (end.otherwise, False))
            if known.told.get(test, holds) == holds
        ]
    taken = search.taken_by(end)
    return [
        (side, known._replace(held={**known.held, ref: left}))
        for side, left in ((end.then, cells & taken), (end.otherwise, cells - taken))
        if left
    ]


def _carry(old: Block, new: Block, stops: dict[int, frozenset[int]]) -> None:
    """Move each stop's uncovered cells to the stop beside it in a renumbered copy."""
    for one, other in zip(old.calls, new.calls, strict=True):
        if one.on_error is not None and other.on_error is not None:
            _carry(one.on_error, other.on_error, stops)
    if isinstance(old.end, Stop) and isinstance(new.end, Stop):
        stops[id(new.end)] = stops.get(id(old.end), frozenset())
    elif isinstance(old.end, Branch) and isinstance(new.end, Branch):
        _carry(old.end.then, new.end.then, stops)
        _carry(old.end.otherwise, new.end.otherwise, stops)


def _numbered(block: Block, stops: dict[int, frozenset[int]], first: int) -> Block:
    numbered = renumber(block, first)
    _carry(block, numbered, stops)
    return numbered


def _tidy(
    block: Block, stops: dict[int, frozenset[int]], kept: frozenset[str], first: int
) -> Block:
    """Prune and renumber from ``first`` until the program no longer changes."""
    block = _numbered(block, stops, first)
    while True:
        tidied = _numbered(_prune(block, stops, kept), stops, first)
        if render(tidied) == render(block):
            return tidied
        block = tidied


def _improved(
    program: Block,
    reading: Callable[[Block], _Read],
    changes: Iterable[Callable[[Block, Callable[[Block], _Read]], Block]],
    tidy: Callable[[Block], Block],
) -> Block:
    """Make each change in turn, tidying the program again after one that changed it."""
    left: dict[object, Block] = {}
    for change in changes:
        # A change that left this very program as it is leaves it so again.
        if left.get(change) is program:
            continue
        changed = change(program, reading)
        if changed is program:
            left[change] = program
        else:
            program = tidy(changed)
    return program


def _preferred(
    program: Block,
    contracts: Mapping[str, Contract],
    task: Task,
    sets: Mapping[str, Slot] | None = None,
) -> tuple[str, ...]:
    """Return where each return the verifier proves inside a task's first goal lies."""
    if not task.preferred:
        return ()
    first = replace(task, goal=task.preferred[0][0], preferred=())
    return tuple(
        link.where
        for link in verify(program, contracts, first, sets=sets).links
        if link.claim.startswith("return ") and link.verdict == "proven"
    )
