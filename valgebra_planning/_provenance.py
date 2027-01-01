"""What a proxy holds of the values each flow rule's sources returned.

A proxy reads values and no program's references, so an argument equal, as one JSON value, to one
a source returned is taken as that source's. A rule with ``only`` admits what its sources returned.
Any other refuses it, and what another tool returned from it, since a tool's result carries the
sources its arguments do (`valgebra_planning._carried`).

One store is held for each rule and, where its ``scope`` is the principal's, for each principal.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from hashlib import blake2b
from itertools import filterfalse, islice
from typing import Any

from valgebra_planning._carried import answers
from valgebra_planning._valgebra import Validator, compile_schema, json_key
from valgebra_planning.contracts import FINITE, Contract, apart, item_slots
from valgebra_planning.flows import Flow
from valgebra_planning.mining import tells

#: The values one store holds as they are, past which it drops the half returned longest ago.
KEPT = 1 << 16
#: The bits a store marks the values it dropped in, and how many it sets for each.
MARKS, SET = 1 << 24, 8
#: The characters past which a text is held as its digest.
LONG = 64

_ARRAY = compile_schema({"type": "array"})
_NESTED = compile_schema({"type": ["array", "object"]})
_NONE: frozenset[str] = frozenset()


def _key(value: object) -> object:
    """Return a value as a store holds it: one key for two values JSON holds equal."""
    if isinstance(value, str) and len(value) > LONG:
        return blake2b(value.encode("utf-8", "surrogatepass"), digest_size=16).digest()
    return json_key(value)


def _number(value: object) -> bool:
    """Return whether a value is a number, which a boolean is not."""
    return isinstance(value, int | float) and not isinstance(value, bool)


def _parts(value: object, names: frozenset[str]) -> Iterator[object]:
    """Yield a value and each part of it, a key among them unless ``names`` declares it.

    A key a schema declares is the library's word, and any other is the sender's.
    """
    yield value
    if isinstance(value, dict):
        for name, held in value.items():
            if name not in names:
                yield name
            yield from _parts(held, names)
    elif isinstance(value, list):
        for item in value:
            yield from _parts(item, names)


def read_out(content: Iterable[Any]) -> Iterator[object]:
    """Yield what an agent reads in a result's blocks.

    It reads each block's text, and a value written as JSON in one, as an SDK writes each item of
    a list; an embedded resource's text and URI; and a link's URI, name, title and description.
    """
    for block in content:
        for held in (block, getattr(block, "resource", None)):
            for name in ("text", "uri", "name", "title", "description"):
                text = getattr(held, name, None)
                if text is None:
                    continue
                yield str(text)
                try:
                    value = json.loads(str(text))
                except (ValueError, RecursionError):
                    continue
                if FINITE.is_valid(value):
                    yield value


class _Rule:
    """One flow rule as a proxy reads values by it."""

    __slots__ = ("flow", "items", "nested", "takes")

    def __init__(self, flow: Flow, contract: Contract) -> None:
        self.flow = flow
        slot = contract.argument(flow.argument)
        self.takes: Validator[Any] = slot.values
        #: Whether the sink may take an array or an object, whose parts are read too, and the set
        #: an item of an array it takes lies in: none, or None where no schema says.
        self.nested = not apart(slot.values, _NESTED)
        self.items: list[Validator[Any]] | None = []
        if not apart(slot.values, _ARRAY):
            self.items = [item.values for item in item_slots(slot)[:1]] or None

    def keeps(self, value: object) -> bool:
        """Return whether the rule may be asked of ``value``.

        A rule with ``only`` is asked of a value its sink takes, or an item of one. Any other is
        asked of each part of a value its sink takes, and of what another tool is handed.
        """
        if self.takes.is_valid(value):
            return True
        if self.flow.only:
            return self.items is None or any(item.is_valid(value) for item in self.items)
        return tells(value) or (self.nested and _number(value))


class _Store:
    """The values one rule's sources returned, by the value of the rule's key, None for none.

    Each is held with the sources it was read from, none where a tool cleaned it. Past `KEPT`
    values the half returned longest ago is dropped, which a rule with ``only`` then refuses, as
    ones no source returned. For any other rule, ``sources`` its own, a value dropped is marked,
    and one whose bits are all set is taken as read from them: no flood of values makes the store
    forget one. A value no source returned is taken so too with probability
    `(1 - (1 - SET / MARKS) ** n) ** SET` past `n` dropped (Bloom 1970, Eq. 17), about one in
    2,300 past a million.
    """

    __slots__ = ("held", "marks", "size", "sources")

    def __init__(self, sources: frozenset[str]) -> None:
        self.held: dict[object, dict[object, frozenset[str]]] = {}
        self.size = 0
        self.sources = sources
        self.marks = bytearray()

    def add(self, key: object, values: Iterable[object], sources: frozenset[str]) -> None:
        """Hold each of ``values`` at ``key``, read from ``sources``, or cleaned where none is."""
        kept = self.drop(key)
        for value in values:
            named = _key(value)
            # A value returned again is the latest returned, and one cleaned is no source's.
            kept[named] = kept.pop(named, sources) | sources if sources else sources
        if kept:
            self.held[key] = kept
            self.size += len(kept)
            if self.size > KEPT:
                self.halve()

    def drop(self, key: object) -> dict[object, frozenset[str]]:
        """Return the values held at ``key``, holding none there."""
        kept = self.held.pop(key, {})
        self.size -= len(kept)
        return kept

    def halve(self) -> None:
        """Drop the values returned longest ago, until half of `KEPT` stand."""
        while self.size > KEPT // 2:
            key, kept = next(iter(self.held.items()))
            for named in list(islice(kept, self.size - KEPT // 2)):
                self.size -= 1
                if kept.pop(named) and self.sources:
                    self.mark(named)
            if not kept:
                del self.held[key]

    def mark(self, named: object) -> None:
        """Set each bit of a value dropped."""
        self.marks = self.marks or bytearray(MARKS >> 3)
        for bit in _bits(named):
            self.marks[bit >> 3] |= 1 << (bit & 7)

    def of(self, value: object) -> frozenset[str]:
        """Return the sources a value was read from, for a rule with no key.

        Its store holds something at no key: one holding nothing is dropped (`Provenance.keep`).
        """
        named = _key(value)
        found = self.held[None].get(named)
        if found is None:
            marks = self.marks
            marked = marks and all(marks[bit >> 3] >> (bit & 7) & 1 for bit in _bits(named))
            return self.sources if marked else _NONE
        return found


def _bits(named: object) -> Iterator[int]:
    """Yield the bits a value dropped sets: the first and a step, two halves of one hash.

    The hashes of `(named, 0)` to `(named, 7)` set bits that follow each other, and one value in
    six is taken as dropped where the formula gives one in 45.
    """
    step, first = divmod(hash((named, 0)), MARKS)
    for each in range(SET):
        yield (first + each * step) % MARKS


class Provenance:
    """The values each flow rule of a proxy holds, by the rule and the principal."""

    def __init__(self, flows: Sequence[Flow], contracts: Mapping[str, Contract]) -> None:
        self.contracts = contracts
        self.rules = [_Rule(flow, contracts[flow.tool]) for flow in flows]
        self.keyed = [flow for flow in flows if flow.key]
        #: By the rule's name, then by the principal, None for a rule every one shares.
        self.stores: dict[str, dict[object, _Store]] = {}

    def withdraw(self, names: frozenset[str]) -> None:
        """Hold nothing the sources of each rule of ``names`` returned, to any principal."""
        for name in names:
            self.stores.pop(name, None)

    def store(self, flow: Flow, principal: object) -> _Store | None:
        """Return the store of a rule for the principal calling, or None where it holds nothing."""
        whose = principal if flow.scope == "principal" else None
        return self.stores.get(flow.name, {}).get(whose)

    def answer(
        self, flow: Flow, given: Mapping[str, Any], principal: object
    ) -> Mapping[object, frozenset[str]]:
        """Return the values a call taking ``given`` may pass under a rule with ``only``.

        Where the rule has a ``key``, they are those of the latest answer to a call that took the
        value ``given`` takes there; a call that leaves the key out names no answer.
        """
        store = self.store(flow, principal)
        if store is None or (flow.key and flow.key not in given):
            return {}
        return store.held.get(_key(given[flow.key]) if flow.key else None, {})

    def admits(self, flow: Flow, value: Any, given: Mapping[str, Any], principal: object) -> bool:
        """Return whether the sources of a rule with ``only`` returned ``value``, or each item."""
        held = self.answer(flow, given, principal)
        if _key(value) in held:
            return True
        return isinstance(value, list) and bool(value) and all(_key(item) in held for item in value)

    def sources(self, flow: Flow, value: Any, principal: object) -> frozenset[str]:
        """Return the sources of a rule that ``value``, or a part of it, was read from."""
        store = self.store(flow, principal)
        if store is None:
            return _NONE
        found = store.of(value)
        if isinstance(value, dict | list):
            # A yes, a null or an empty text of two values says nothing of where either is from.
            parts = _parts(value, self.contracts[flow.tool].names())
            told = (part for part in parts if part and (isinstance(part, str) or _number(part)))
            found = found.union(*map(store.of, told))
        return found

    def handed(
        self, flow: Flow, tool: str, given: Mapping[str, Any], principal: object
    ) -> frozenset[str]:
        """Return the sources of a rule that what ``given`` hands ``tool`` was read from."""
        store = self.store(flow, principal)
        if store is None:
            return _NONE
        names = self.contracts[tool].names()
        parts = (part for value in given.values() for part in _parts(value, names))
        return _NONE.union(*map(store.of, filter(tells, parts)))

    def hold(
        self,
        tool: str,
        read: Callable[[], Iterable[object]],
        given: Mapping[str, Any],
        principal: object,
        current: Callable[[Flow], bool],
        beside: Container[str] = (),
    ) -> None:
        """Hold what ``tool`` returned to a call that took ``given``, for each rule that reads it.

        ``read`` returns what the agent reads of the result, and ``current`` says whether a rule
        with ``fresh`` may keep it. ``beside`` names each rule with a ``key`` another answer came
        for as the call was out.
        """
        for rule in self.rules:
            flow = rule.flow
            if tool in flow.sources:
                if current(flow):
                    self.keep(
                        rule,
                        tool,
                        read(),
                        given,
                        principal,
                        frozenset({tool}),
                        beside=flow.name in beside,
                    )
            elif tool in flow.cleaned_by:
                self.clean(rule, tool, read(), principal)
            elif not flow.only and (sources := self.handed(flow, tool, given, principal)):
                self.keep(rule, tool, read(), given, principal, sources)

    def keep(
        self,
        rule: _Rule,
        tool: str,
        values: Iterable[object],
        given: Mapping[str, Any],
        principal: object,
        sources: frozenset[str],
        *,
        beside: bool = False,
    ) -> None:
        """Hold each part of ``values``, which ``tool`` returned, that a rule may be asked of.

        A rule with a ``key`` holds the latest answer for each value of it, and none to a call that
        left the key out: which object that answer is of is the server's to choose. Of two calls out
        at once either may have read last, so of an answer that came ``beside`` another the rule
        holds what both returned. A yes, a no or
        a null a tool other than a source answers with passes (`valgebra_planning._carried.lets`).
        A store holding nothing is dropped, as the rule reads none and that one alike: one that
        marked a value holds half of `KEPT` beside it.
        """
        flow = rule.flow
        if flow.key and flow.key not in given:
            return
        kept = self.asked(rule, tool, values)
        if not flow.implicit and tool not in flow.sources:
            kept = filterfalse(answers, kept)
        whose = principal if flow.scope == "principal" else None
        stores = self.stores.setdefault(flow.name, {})
        store = stores.get(whose)
        if store is None:
            store = stores[whose] = _Store(_NONE if flow.only else flow.sources)
        key = _key(given[flow.key]) if flow.key else None
        if flow.key:
            before = store.drop(key)
            if beside:
                kept = (value for value in kept if _key(value) in before)
        store.add(key, kept, sources)
        if not store.held:
            del stores[whose]

    def rereads(
        self, tool: str, given: Mapping[str, Any], other: str, taken: Mapping[str, Any]
    ) -> Iterator[Flow]:
        """Yield each rule whose value for a call to ``other`` taking ``taken`` an answer replaces.

        The answer is ``tool``'s, to a call that took ``given``.
        """
        for flow in self.keyed:
            reads = tool in flow.sources and (other in flow.sources or other == flow.tool)
            named = reads and flow.key in given and flow.key in taken
            if named and _key(given[flow.key]) == _key(taken[flow.key]):
                yield flow

    def clean(self, rule: _Rule, tool: str, values: Iterable[object], principal: object) -> None:
        """Hold each value a source returned, and ``tool`` cleaned, as none's.

        One a source returns after it is that source's again.
        """
        store = self.store(rule.flow, principal)
        if store is not None:
            store.add(
                None, [part for part in self.asked(rule, tool, values) if store.of(part)], _NONE
            )

    def asked(self, rule: _Rule, tool: str, values: Iterable[object]) -> Iterator[object]:
        """Yield each part of ``values``, which ``tool`` returned, a rule may be asked of."""
        names = self.contracts[tool].names()
        return (part for value in values for part in _parts(value, names) if rule.keeps(part))
