"""What a value carries of each flow rule: the sources it was read from, by any number of tools.

A tool's result carries every source its arguments do (Costa et al. 2025, Alg. 5), so a value
untrusted at a source is untrusted past the next tool. The verifier reads it off a program's
references (`valgebra_planning.verify`), a run off the values bound to them
(`valgebra_planning.run`), the planner off its states (`valgebra_planning._search`), and a proxy
off the values alone (`valgebra_planning._provenance`).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import NamedTuple

from valgebra_planning._valgebra import compile_schema
from valgebra_planning.flows import Flow

#: The answers too small to carry an instruction, and the values that are one or may hold one.
ANSWER = compile_schema({"enum": [True, False, None]})
HOLDS_ANSWER = compile_schema({"type": ["boolean", "null", "array", "object"]})


class Carried(NamedTuple):
    """What a value carries of one rule: the sources it was read from, by any number of tools.

    ``answer`` says whether a source may have given it, or a tool it came through, a yes, a no or
    a null, which a tool that repeats what it is given returns as it was.
    """

    sources: frozenset[str] = frozenset()
    answer: bool = False


#: What a value read from no source carries.
CLEAN = Carried()

#: A test a program is under, as an implicit rule reads it: the rule's place among those the
#: program is held to, and where the value tested came from.
Tested = tuple[int, str]


def answers(value: object) -> bool:
    """Return whether a value is a yes, a no or a null."""
    return value is None or isinstance(value, bool)


def parts(value: object) -> Iterator[object]:
    """Yield a value and each part that may be an answer: an array's items, a field's value."""
    yield value
    if isinstance(value, dict):
        for held in value.values():
            yield from parts(held)
    elif isinstance(value, list):
        for item in value:
            yield from parts(item)


def came(tool: str, carried: Carried) -> str:
    """Return where a value came from, as a message names it: its tool, and what that read."""
    read = ", ".join(sorted(carried.sources - {tool}))
    return f"{tool} (read from {read})" if read else tool


def relayed(flow: Flow, tool: str, given: Iterable[Carried]) -> Carried:
    """Return what a result of ``tool`` carries of a rule, ``given`` what each value it took does.

    One of a tool the rule says cleans what it takes carries nothing. A rule with ``only`` reads
    which tool returned a value, and nothing of what that tool took.
    """
    if flow.only or tool in flow.cleaned_by:
        return CLEAN
    if tool in flow.sources:
        return Carried(frozenset({tool}), answer=True)
    held = [each for each in given if each.sources]
    if not held:
        return CLEAN
    sources = held[0].sources.union(*[each.sources for each in held[1:]])
    return Carried(sources, answer=any(each.answer for each in held))


def told(flow: Flow, origin: str | None, carried: Carried) -> bool:
    """Return whether a rule holds a value of ``origin``, None a literal, that carries ``carried``.

    A rule with ``only`` holds what any tool but its sources returned, whatever that tool took.
    """
    return flow.holds(origin) if flow.only else bool(carried.sources)


def lets(flow: Flow, carried: Carried) -> bool:
    """Return whether a rule lets a yes, a no or a null carrying ``carried`` through.

    The source chose one bit of it, too few for an instruction (Costa et al. 2025, §5.2).
    """
    return not flow.implicit and not carried.answer
