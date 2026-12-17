"""The cells: the minterms of every set a plan reads, within each kind of JSON value.

Every slot, input and goal is a predicate on JSON values. Each predicate taken inside or
outside cuts the values into cells, and each predicate is exactly a union of cells, so an
inclusion between two predicates' cells implies the inclusion between the predicates: the
canonical monomials of the predicates as abstract states (Graf and Saidi 1997, §2.2), the
minterms of an effective Boolean algebra (D'Antoni and Veanes 2017, §2.1). The values split
first into seven disjoint kinds, and a predicate cuts only the
cells of the kinds it meets.

A part of a cell is dropped only where valgebra proves it empty. It is inhabited where a
concrete value lies in it, or where valgebra refutes its emptiness. Every other part is
kept as undecided, so it can cost a plan, never admit a wrong one. Most cuts are settled by
relations between two predicates, each read once: a cell inside a predicate disjoint from the
new one lies outside it, a cell inside a predicate below the new one lies inside it, and a cell
outside a predicate above it lies outside it. A candidate member in both refutes that two are
disjoint, and one in the first alone that it lies below the second, so valgebra is asked only
where no candidate tells.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Literal

from valgebra_planning._valgebra import (
    ARRAY,
    BOOLEAN,
    INTEGER,
    NULL,
    NUMBER,
    OBJECT,
    STRING,
    Unsupported,
    Validator,
    complement,
    finite,
    intersection,
    length,
)
from valgebra_planning.contracts import EDGES, Stream, apart, emptiness, listed

__all__ = ["Abstraction", "Cell", "Predicate", "Status", "abstract", "gather"]

#: The seven kinds of JSON value, which partition every value `json.loads` returns that holds
#: no NaN: JSON has none (RFC 8259, §6), and valgebra-jsonschema compiles no set holding one.
KINDS: dict[str, Validator[Any]] = {
    "null": NULL,
    "boolean": BOOLEAN,
    "integer": INTEGER,
    "fraction": intersection(NUMBER, complement(INTEGER)),
    "string": STRING,
    "array": ARRAY,
    "object": OBJECT,
}

#: How many values are drawn from each predicate's schema.
DRAWS = 24

#: How many records of each schema's draws are merged with the other schemas' (`_Relations.built`).
MERGED = 2

Status = Literal["inhabited", "undecided"]


@dataclass(frozen=True, slots=True)
class Predicate:
    """A set a plan reads, with the schema it compiles from and the names standing for it.

    A name is a key the caller gives, read by equality alone: the planner names a slot's set by
    its kind, its tool and its path apart (`valgebra_planning.planner.predicates`).
    """

    names: tuple[Hashable, ...]
    values: Validator[Any]
    schema: object
    root: object


@dataclass(frozen=True, slots=True)
class Cell:
    """One minterm: a kind, the predicates it lies inside, and whether it holds a value.

    The cell lies outside every predicate of its kind not in ``inside``. ``witness`` holds
    a member where one is known; an inhabited cell without one was proven non-empty.
    """

    kind: str
    inside: frozenset[int]
    values: Validator[Any]
    status: Status
    witness: tuple[Any, ...] = ()


@dataclass(slots=True)
class _Split:
    kind: str
    inside: set[int]
    outside: set[int]
    values: Validator[Any]
    #: The candidates lying in the cell, a bit each by its place in the pool.
    witnesses: int
    proven: bool = False


@dataclass(slots=True)
class Abstraction:
    """The predicates of a plan and the cells they cut the JSON values into."""

    predicates: tuple[Predicate, ...]
    cells: tuple[Cell, ...]
    asked: int = 0
    _members: dict[int, frozenset[int]] = field(default_factory=dict)
    _index: dict[Hashable, int] = field(default_factory=dict, repr=False, compare=False)

    def index(self, name: Hashable) -> int:
        """Return the predicate a name stands for, or raise `KeyError`."""
        if not self._index:
            # A name two predicates bear stands for the first; the planner names each set once.
            for i, predicate in reversed(list(enumerate(self.predicates))):
                self._index |= dict.fromkeys(predicate.names, i)
        return self._index[name]

    def cells_of(self, predicate: int) -> frozenset[int]:
        """Return the cells lying inside a predicate."""
        if predicate not in self._members:
            self._members[predicate] = frozenset(
                i for i, cell in enumerate(self.cells) if predicate in cell.inside
            )
        return self._members[predicate]

    def members(self, cell: int) -> tuple[Any, ...]:
        """Return the values a cell holds where a predicate it lies inside lists them all.

        A predicate's spelling lists them all where valgebra proves its set inside what the
        spelling lists: the goal of a task naming fallbacks is the union of its goals, spelled as
        the first. Elsewhere, the member found for the cell, if any.
        """
        held = self.cells[cell]
        for i in sorted(held.inside):
            predicate = self.predicates[i]
            found = finite(predicate.schema, predicate.root)
            if found is not None and predicate.values.relation_to(listed(found)) == "subset":
                return tuple(v for v in found if held.values.is_valid(v))
        return held.witness

    def undecided(self, cells: Iterable[int]) -> int:
        """Return how many of ``cells`` may be empty."""
        return sum(self.cells[i].status == "undecided" for i in cells)


def gather(
    entries: Iterable[tuple[Hashable, Validator[Any], object, object]],
) -> list[Predicate]:
    """Merge named sets valgebra holds equal into one predicate each, keeping order.

    Two schemas differing in a description, a title or a default compile to one set, and a
    predicate per spelling would only ask each relation again; the first spelling stays, to
    draw members from.
    """
    merged: dict[Validator[Any], Predicate] = {}
    for name, values, schema, root in entries:
        if values in merged:
            held = merged[values]
            merged[values] = Predicate((*held.names, name), held.values, held.schema, held.root)
        else:
            merged[values] = Predicate((name,), values, schema, root)
    return list(merged.values())


class _Relations:
    """Relations between two predicates, each read at most once: ``asked`` counts them.

    A candidate member of the pool refutes one, and valgebra is asked where none does.
    ``records`` holds the first records each predicate's schema draws, by its place and by the
    kind holding them: an object is one, and an array holds one at its head.
    """

    def __init__(
        self,
        predicates: Sequence[Predicate],
        pool: Iterable[Any],
        records: Mapping[tuple[int, str], Sequence[dict[str, Any]]] = MappingProxyType({}),
    ) -> None:
        self.predicates = predicates
        self.pool = list(pool)
        self.records = records
        self.below: dict[tuple[int, int], bool] = {}
        self.apart: dict[tuple[int, int], bool] = {}
        self.held: dict[int, int] = {}
        self.asked = 0

    def members(self, i: int) -> int:
        """Return the candidates predicate ``i`` holds, a bit each by its place in the pool."""
        if i not in self.held:
            self.held[i] = _bits(self.predicates[i].values, self.pool)
        return self.held[i]

    def is_below(self, i: int, j: int) -> bool:
        """Return whether predicate ``i`` is proven inside ``j``."""
        if (i, j) not in self.below:
            self.asked += 1
            self.below[i, j] = not self.members(i) & ~self.members(j) and (
                self.predicates[i].values.relation_to(self.predicates[j].values) == "subset"
            )
        return self.below[i, j]

    def are_apart(self, i: int, j: int) -> bool:
        """Return whether the two predicates are proven to share no value."""
        key = (min(i, j), max(i, j))
        if key not in self.apart:
            self.asked += 1
            self.apart[key] = not self.members(i) & self.members(j) and apart(
                self.predicates[i].values, self.predicates[j].values
            )
        return self.apart[key]

    def built(self, kind: str, inside: Iterable[int], values: Validator[Any]) -> int:
        """Return the bit of a member of ``values`` built from what ``inside`` draws, or 0.

        An open record meets another wherever a value carries both their keys, which no draw from
        one schema does, so a value inside each of some predicates is built of a record of each,
        merged: the first draws and then the second, each in the predicates' order and in the
        reverse, since the last record merged gives a key two of them hold. An array is built of
        one such item. Membership alone judges each, and a member joins the candidates.
        """
        held = [found for i in sorted(inside) if (found := self.records.get((i, kind)))]
        for at, order in itertools.product(range(MERGED), (held, held[::-1])):
            merged = {
                key: value for found in order for key, value in found[at % len(found)].items()
            }
            candidate = merged if kind == "object" else [merged]
            if values.is_valid(candidate):
                place = 1 << len(self.pool)
                self.pool.append(candidate)
                for i, members in self.held.items():
                    if self.predicates[i].values.is_valid(candidate):
                        self.held[i] = members | place
                return place
        return 0


def _bits(values: Validator[Any], pool: Sequence[Any]) -> int:
    """Return which of ``pool`` lie in ``values``, a bit each by its place."""
    return sum(1 << place for place, value in enumerate(pool) if values.is_valid(value))


def _pool(
    predicates: Sequence[Predicate], rng: random.Random
) -> tuple[list[Any], dict[tuple[int, str], list[dict[str, Any]]]]:
    """Return candidate members, and the records each schema draws (`_Relations`).

    The candidates are the edges, every listed value, and draws from each schema. A string one
    character past each bound a schema sets on a string's length lies where no draw from that
    schema goes, the strings longer than every bound the predicates name, which a predicate with
    no bound holds. Membership alone judges each candidate.
    """
    pool = list(EDGES)
    records: dict[tuple[int, str], list[dict[str, Any]]] = {}
    # The stream begins where the seed set it, so the draws its path leads to are kept by it.
    stream = Stream(("pool", rng.getstate()), rng)
    for i, predicate in enumerate(predicates):
        listed = finite(predicate.schema, predicate.root)
        if listed:
            pool.extend(listed)
        bound = length(predicate.schema)
        if bound is not None and bound.kind == "string" and bound.most is not None:
            pool.append("a" * (bound.most + 1))
        try:
            found = stream.draw(predicate.root, predicate.schema, DRAWS)
        except (Unsupported, RecursionError):
            continue
        pool.extend(found)
        heads = [value[0] for value in found if isinstance(value, list) and value]
        for kind, drawn in (("object", found), ("array", heads)):
            records[i, kind] = [value for value in drawn if isinstance(value, dict)][:MERGED]
    return pool, records


def _first(witnesses: int, pool: Sequence[Any]) -> tuple[Any, ...]:
    """Return the first candidate of ``pool`` whose bit is set, if any."""
    return (pool[(witnesses & -witnesses).bit_length() - 1],) if witnesses else ()


def _emptiness(values: Validator[Any]) -> Literal["empty", "inhabited", "undecided"]:
    answer = emptiness(values)
    if answer == "subset":
        return "empty"
    return "inhabited" if answer == "not_subset" else "undecided"


def _cut(split: _Split, i: int, predicate: Predicate, relations: _Relations) -> list[_Split]:
    """Cut one cell by one predicate, keeping each part that may hold a value."""
    if any(relations.are_apart(i, j) for j in split.inside) or any(
        relations.is_below(i, j) for j in split.outside
    ):
        split.outside.add(i)
        return [split]
    if any(relations.is_below(j, i) for j in split.inside):
        split.inside.add(i)
        return [split]
    parts = []
    for inside in (True, False):
        held = split.inside | {i} if inside else set(split.inside)
        out = set(split.outside) if inside else split.outside | {i}
        values = intersection(
            split.values, predicate.values if inside else complement(predicate.values)
        )
        members = relations.members(i)
        witnesses = split.witnesses & (members if inside else ~members)
        if not witnesses:
            witnesses = relations.built(split.kind, held, values)
        proven = bool(witnesses)
        if not witnesses:
            emptiness = _emptiness(values)
            if emptiness == "undecided":
                whole = _meet(split.kind, held, out, relations)
                # An equal validator is the question already asked: one set, one answer.
                if whole != values:
                    emptiness = _emptiness(whole)
            if emptiness == "empty":
                continue
            proven = emptiness == "inhabited"
        parts.append(_Split(split.kind, held, out, values, witnesses, proven))
    return parts


def _meet(kind: str, inside: set[int], outside: set[int], relations: _Relations) -> Validator[Any]:
    """Return a part's set spelled whole: its kind, and each predicate it lies inside or outside.

    A part is asked first as the meet its cell holds with the new predicate or its complement,
    and in this spelling where valgebra leaves that one undecided. The two are one set, and
    valgebra decides some meets of arrays holding records only in this one, which leaves out
    the complements below, and some only in the meet built cut by cut, which holds the
    predicates it was cut by alone, never the complement of one the cell lies outside by a
    relation.

    The complement of a predicate sharing no value with one the cell lies inside is left out:
    that one lies inside the complement already, so the set is the same and the question
    smaller.
    """
    predicates = relations.predicates
    kept = [q for q in sorted(outside) if not any(relations.are_apart(q, p) for p in inside)]
    return intersection(
        KINDS[kind],
        *(predicates[p].values for p in sorted(inside)),
        *(complement(predicates[q].values) for q in kept),
    )


def abstract(predicates: Sequence[Predicate], *, seed: int = 0) -> Abstraction:
    """Cut the JSON values into the cells of ``predicates``."""
    rng = random.Random(seed)
    relations = _Relations(predicates, *_pool(predicates, rng))
    cells: list[Cell] = []
    for kind, kind_values in KINDS.items():
        members = _bits(kind_values, relations.pool)
        meets = [
            i
            for i, predicate in enumerate(predicates)
            if members & relations.members(i) or not apart(kind_values, predicate.values)
        ]
        splits = [_Split(kind, set(), set(), kind_values, members, proven=bool(members))]
        for i in meets:
            splits = [part for split in splits for part in _cut(split, i, predicates[i], relations)]
        cells.extend(
            Cell(
                kind=split.kind,
                inside=frozenset(split.inside),
                values=split.values,
                status="inhabited" if split.proven else "undecided",
                witness=_first(split.witnesses, relations.pool),
            )
            for split in splits
        )
    return Abstraction(tuple(predicates), tuple(cells), asked=relations.asked)
