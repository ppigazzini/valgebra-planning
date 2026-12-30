"""Name each choice among a task's inputs that no set, rule or constant makes for a program.

Two dates have one set, so a program taking one for the other is proven as the first is, and a
person who asked for a month is answered with a day. A symmetry of a task exchanges what it holds
alike and keeps its goal, so the image of what a program reaches is reached by the program's image
(Messa and Pereira 2026, §5.1): the proof does not say which input was meant, and its author is
told.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import combinations
from typing import TYPE_CHECKING

from valgebra_planning.program import (
    Block,
    Branch,
    Call,
    Const,
    For,
    Ref,
    Return,
    Stop,
    alias,
    slot,
)
from valgebra_planning.verify import Verification, WalkError

if TYPE_CHECKING:
    from valgebra_planning.contracts import Contract, Task
    from valgebra_planning.flows import Flow


#: The inputs an argument takes where a call gives it a field of one.
_NONE: frozenset[str] = frozenset()


def exchangeable(
    program: Block,
    contracts: Mapping[str, Contract],
    task: Task,
    flows: Sequence[Flow],
    holds: Callable[[Block], bool],
) -> list[str]:
    """Return a line for each choice among the inputs of ``task`` that ``program`` leaves unsaid.

    ``holds`` answers whether another program is proven as ``program`` is. An input passed to no
    call is named with the one it fits in place of, as a program is to read each input at least
    once (Feng et al. 2017, §7). Two that calls take are named where the program exchanging
    them is proven too, throughout or, where a rule parts them elsewhere, in one call.
    """
    if len(task.held) < 2:  # noqa: PLR2004 - one input is exchanged with none
        return []
    return _Choices(program, contracts, task, flows, holds).said()


def proven_as(checked: Verification, walked: Callable[[Block], Verification], other: Block) -> bool:
    """Return whether ``other`` is proven as far as the program ``checked`` reads is.

    Every link of it is, it returns where that program does, and it stops nowhere that program
    does not: one whose test no value of the other input meets is proven of no run.
    """
    try:
        found = walked(other)
    except WalkError:
        return False
    stops = {(gap.where, gap.tolerated) for gap in checked.gaps}
    return (
        found.verified
        and found.returns == checked.returns
        and all((gap.where, gap.tolerated) in stops for gap in found.gaps)
    )


class _Choices:
    """What a program passes of a task's inputs, and which others are proven there."""

    def __init__(
        self,
        program: Block,
        contracts: Mapping[str, Contract],
        task: Task,
        flows: Sequence[Flow],
        holds: Callable[[Block], bool],
    ) -> None:
        self.program, self.task, self.flows, self.holds = program, task, flows, holds
        self.calls: list[Call] = []
        #: The variables a test narrows.
        self.tested: set[str] = set()
        bound: set[str] = set()
        _gathered(program, self.calls, self.tested, bound)
        #: For each input a call takes, the places taking it, each with the inputs its argument
        #: takes by their sets, none where it takes a field.
        self.passed: dict[str, dict[str, frozenset[str]]] = {}
        # A name bound anew is the input's no longer past there, so no exchange of names is one
        # of it.
        held = [name for name in task.held if name not in bound]
        for call in self.calls:
            for name, ref in call.bindings:
                if not isinstance(ref, Const) and ref.variable in held:
                    taken = (
                        _NONE
                        if ref.path
                        else task.inside(contracts[call.tool].argument(name).values)
                    )
                    self.passed.setdefault(ref.variable, {})[slot(call.tool, name)] = taken
        #: The inputs passed to no call, and those calls take, in the order the task holds them.
        self.left = [name for name in held if name not in self.passed]
        self.both = [name for name in held if name in self.passed]

    def said(self) -> list[str]:
        """Return a line for each choice, those of the inputs passed to no call first."""
        found = []
        kinds, near = self.task.kinds(), {one: self.near(one) for one in self.passed}
        for one, places in self.passed.items() if self.left else ():
            fits: dict[str, list[str]] = {}
            # A place alone takes each input the task holds alike, where no rule names one.
            only = None if self.flows or len(places) > 1 else next(iter(places))
            for other in self.left:
                if only is not None and kinds[one] == kinds[other]:
                    fits.setdefault(only, []).append(other)
                elif other in near[one] and (where := self.fitting(places, one, other)):
                    fits.setdefault(where, []).append(other)
            for where, others in fits.items():
                are = "is" if len(others) == 1 else "are"
                found.append(
                    f"{_listed(others)}, passed to no call, {are} proven in place of {one} at "
                    f"{where}"
                )
        for one, other in combinations(self.both, 2):
            if other in near[one] and one in near[other]:
                found += self.exchanged(one, other)
        return found

    def near(self, one: str) -> Collection[str]:
        """Return the inputs that some program giving them where a call takes ``one`` may prove.

        Any may past a test, of itself, or of ``one`` where the two are exchanged; else one whose
        set lies in that of ``one`` or of an argument taking it. No other program is walked.
        """
        if one in self.tested:
            return self.task.held
        narrower = self.task.inside(self.task.held[one][0].values)
        return self.tested.union(narrower, *self.passed[one].values())

    def fitting(self, places: Mapping[str, object], one: str, other: str) -> str:
        """Return where ``other`` is proven in place of ``one``, or nothing where it is not.

        Where another call still takes ``one``, a program giving one place ``other`` reads both.
        """
        if len(places) > 1:
            alone = [
                place
                for place in places
                if self.fits(one, other, [place])
                and self.holds(_at(self.program, place, one, other))
            ]
            if alone:
                return " or ".join(alone)
        return " and ".join(places) if self.throughout(one, other) else ""

    def exchanged(self, one: str, other: str) -> list[str]:
        """Return a line where the program exchanging two inputs calls take is proven."""
        if self.throughout(one, other):
            places = _listed([*(self.passed[one] | self.passed[other])])
            return [f"{one} and {other} are proven exchanged, at {places}"]
        found = []
        for call in self.calls:
            mine, theirs = (
                [slot(call.tool, name) for name, ref in call.bindings if _names(ref, each)]
                for each in (one, other)
            )
            if (
                mine
                and theirs
                and self.fits(one, other, mine)
                and self.fits(other, one, theirs)
                and self.holds(_exchanged(self.program, one, other, only=call))
            ):
                found.append(f"{one} and {other} are proven exchanged, in {alias(call.tool)} alone")
        return found

    def fits(self, one: str, other: str, places: Iterable[str]) -> bool:
        """Return whether ``other`` may be proven at ``places``, which take ``one``.

        It may past a test of it, and where its set lies inside (`lies`).
        """
        return other in self.tested or self.lies(one, other, places)

    def lies(self, one: str, other: str, places: Iterable[str]) -> bool:
        """Return whether the set of ``other`` lies in that of ``one``, or of each argument.

        Every link of ``one`` is proven for each value of its set, those of ``other`` among them.
        """
        takes = self.passed[one]
        return other in self.task.inside(self.task.held[one][0].values) or all(
            other in takes[place] for place in places
        )

    def throughout(self, one: str, other: str) -> bool:
        """Return whether the program with two inputs exchanged at every place is proven.

        A structural symmetry permutes what a task holds and keeps its goal, so the image of a
        program proven is proven (Messa and Pereira 2026, §5.1), and no walk is made to ask it:
        the task holds the two alike (`valgebra_planning.contracts.Task.kinds`), and each flow
        rule names both or neither. A policy, a postcondition and a constant name arguments, and
        no input.
        """
        kinds, flows = self.task.kinds(), self.flows
        if kinds[one] == kinds[other] and (
            not flows or all((one in flow.sources) == (other in flow.sources) for flow in flows)
        ):
            return True
        # A test of the one narrows the other once the two are exchanged.
        for each, given in ((one, other), (other, one)):
            taking = each in self.passed and each not in self.tested
            if taking and not self.lies(each, given, self.passed[each]):
                return False
        return self.holds(_exchanged(self.program, one, other))


def _names(ref: Ref | Const, name: str) -> bool:
    """Return whether a call passes the input ``name`` there, or a field of it."""
    return isinstance(ref, Ref) and ref.variable == name


def _gathered(block: Block, calls: list[Call], tested: set[str], bound: set[str]) -> None:
    """Add each call of ``block``, on any path, each variable a test reads, and each name bound."""
    end = block.end
    for call in block.calls:
        calls.append(call)
        bound.add(call.result)
        if call.on_error is not None:
            _gathered(call.on_error, calls, tested, bound)
    if isinstance(end, Branch):
        tested.add(end.ref.variable)
        inner = end.then, end.otherwise
    elif isinstance(end, For):
        bound.add(end.item)
        inner = end.body, end.after
    else:
        return
    for each in inner:
        _gathered(each, calls, tested, bound)


def _exchanged(block: Block, one: str, other: str, *, only: Call | None = None) -> Block:
    """Return ``block`` with two inputs exchanged, in the call ``only`` alone where it is given."""
    names = {one: other, other: one}

    def moved(call: Call, _: str, ref: Ref) -> Ref:
        return _renamed(ref, names) if only is None or call is only else ref

    return _rewritten(block, moved, names if only is None else {})


def _at(block: Block, place: str, one: str, other: str) -> Block:
    """Return ``block`` giving ``other`` where its calls give ``one`` to the argument ``place``."""

    def moved(call: Call, name: str, ref: Ref) -> Ref:
        return _renamed(ref, {one: other}) if slot(call.tool, name) == place else ref

    return _rewritten(block, moved, {})


def _renamed(ref: Ref, names: Mapping[str, str]) -> Ref:
    return Ref(names.get(ref.variable, ref.variable), ref.path)


def _rewritten(
    block: Block, moved: Callable[[Call, str, Ref], Ref], names: Mapping[str, str]
) -> Block:
    """Return ``block`` with each reference a call passes ``moved``, and each other renamed."""

    def again(inner: Block) -> Block:
        return _rewritten(inner, moved, names)

    calls = tuple(
        replace(
            call,
            bindings=tuple(
                (name, ref if isinstance(ref, Const) else moved(call, name, ref))
                for name, ref in call.bindings
            ),
            on_error=None if call.on_error is None else again(call.on_error),
        )
        for call in block.calls
    )
    end = block.end
    if isinstance(end, Return | Stop):
        end = replace(end, ref=_renamed(end.ref, names))
    elif isinstance(end, Branch):
        end = replace(
            end,
            ref=_renamed(end.ref, names),
            then=again(end.then),
            otherwise=again(end.otherwise),
        )
    elif isinstance(end, For):
        end = replace(
            end, ref=_renamed(end.ref, names), body=again(end.body), after=again(end.after)
        )
    return Block(calls, end)


def _listed(names: Sequence[str]) -> str:
    """Return the names as a sentence lists them."""
    return " and ".join([", ".join(names[:-1])] * (len(names) > 1) + [names[-1]])
