"""Contracts wider than their author likely means, found over a library's sets.

A plan passes a value to an argument wherever valgebra proves it inside the argument's set, so
a plan means what its contracts let it mean: an argument taking any string takes any string a
program holds. Each finding here names a contract whose set is wider than its keywords suggest,
which `check` reports beside the vacuous specifications:

- an argument a `format` alone types, or a place inside one, in its schema or in one it applies,
  which takes every string where the library does not assert `format`;
- an argument with a numeric side no bound closes, or a place inside one, as each joint of an array,
  which takes a number past any bound the author meant, infinity among them where it is a number;
- a name a schema requires that no keyword beside it describes, as `sped` beside a property
  `speed`: one more key, holding any value (JSON Schema 2020-12 Validation, §6.5.3);
- a `const` with no `type` beside it in an input schema, which a template showing a model the
  schema with `const` dropped shows as any value;
- a keyword of a schema a library writes, a tool's, a task's, a rule's or a named set's, that
  asserts nothing where its author likely means it to: one that likely misspells another, as
  `"maximun": 0.5` caps nothing, an annotation (JSON Schema 2020-12 Core, §4.3.1), and one the
  schema's draft ignores there, as a `maximum` beside a `$ref` in draft 7;
- a property a named set, a goal, an endorsed set or a postcondition reads that no schema of a
  tool or of a task's input lists, as `distnce_m` for `distance_m`: a record lacking the key
  meets a cap on it (JSON Schema 2020-12 Core, §10.3.2.1), and none meets a `required` naming it;
- a tool marked destructive, or left unmarked as MCP defaults to, whose results meet only
  arguments taking one value or a boolean and no task's goal: a plan calls it only to fill a
  gate, a motion made to answer a confirmation;
- a whole result, read as declared, that meets an argument or a task's goal only through keys
  its output schema does not declare: an open record takes any value at a key no field names,
  and a closed one none (Castagna 2023, §3.2), so a plan may pass the record where its declared
  keys never fit, as a detection whose extra keys a distance would need;
- a result, or a field it guarantees, that any string fills, or that holds any text on the
  lines around one of its strings, as a `pattern` with no anchor does: a proxy answers it to an
  agent inside the checked value, so no contract bounds the text a model reads there;
- a result, or a record inside it, that holds any text under a key its schema does not name, as one
  omitting `additionalProperties` does (JSON Schema 2020-12 Core, §10.3.2.3), and a tool that
  declares no output schema, one line of each for the library;
- a lapse, or an event the host reports, out of a pending state into one that is not: the
  obligation the state holds ends with it, and not with the call that meets it, as an object held
  that no call released;
- a policy naming no `per` two of whose tools take an argument of one name: it is one instance,
  so a call on one value of the argument steps it for a call on any other, as a yes on one
  object admits a grasp of another;
- a task's input outside its goal that a test of it for an argument leaves inside: a goal names
  a set and not where a value came from, so a program answering with the text it was given is
  proven past the test, as one answering with what a tool returned is;
- a goal, one of a task's `goals` or a set under `stops` that no result meets, most likely for a
  member misspelled, as `hold` for `held`;
- a guard into a bad state requiring an argument its tool does not, whose `default` meets it: a call
  that leaves the argument out runs at the default and passes;
- a source an ``only`` rule trusts that returns an argument it takes: whatever it is asked about
  reaches the sink as its own;
- two or more arguments of one tool that take the same fields of a result, where no type mined from
  calls seen parts them, as the three coordinates of a point;
- a guard on an argument record or a result read as declared that decides only through keys
  the schema does not declare: `properties` holds of a key only where the record carries it
  (JSON Schema 2020-12 Core, §10.3.2.1), so a guard on a key the schema names nowhere, as
  `statu` for `status`, passes every record the schema describes, or with `required` none.

`drifts` names, beside them, where a live server's listing parts from a library's: a proxy
given the library holds the library's, so each difference is a call or a result it refuses, a
call the server may refuse, or a tool or a word it does not serve.

A finding decides nothing: a plan, a proof and a run read the contracts as written, and what a
finding names is the author's to narrow or keep.
"""

from __future__ import annotations

import itertools
import json
import random
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from difflib import get_close_matches
from functools import reduce
from itertools import chain, combinations
from typing import Any, Generic, TypeVar

from valgebra_planning._reach import _meets
from valgebra_planning._valgebra import (
    ANNOTATIONS,
    JSON,
    SUPPORTED,
    Compiler,
    Sampler,
    Unsupported,
    Validator,
    closed,
    compile_schema,
    complement,
    ignored_keywords,
    intersection,
    interval,
    json_key,
    nothing,
    union,
)
from valgebra_planning.contracts import (
    READ_KEYWORDS,
    RECORDS,
    Contract,
    Slot,
    compiled,
    declared,
    emptiness,
    inside,
    meet,
    placed,
    repeating,
    sides,
    spelled_below,
)
from valgebra_planning.library import Library, Written
from valgebra_planning.policy import Lapse, Policy, Report, Transition
from valgebra_planning.program import Ref, member, place, quoted
from valgebra_planning.vacuity import (
    Certainty,
    Finding,
    _places_of,
    likened,
    unnamed,
)

__all__ = ["findings"]

#: The keywords whose value maps names to schemas, each of a part of the instance or of it.
_NAMED = frozenset({"properties", "patternProperties", "$defs", "definitions", "dependentSchemas"})
#: The keywords an earlier draft asserts by that draft 2020-12 lacks, beside `dependencies`, which
#: valgebra-jsonschema reads in each.
_EARLIER = frozenset({"additionalItems", "$recursiveRef"})
#: The keywords naming the schema they stand in, which assert nothing.
_NAMES = frozenset({"$id", "$anchor", "$dynamicAnchor"})
#: How near a keyword outside them comes to one that asserts for the note to take it for a slip
#: of that one: `maximun`, `requried` and `tpye` read 0.86, 0.88 and 0.75, and the annotations
#: generators write read below, pydantic's `discriminator` 0.44 and `propertyOrder` 0.70.
_SLIP = 0.75

_STRINGS: Validator[Any] = compile_schema({"type": "string"})


def _certainty(answer: str) -> Certainty | None:
    """Return a finding's certainty from valgebra's answer that makes it, none where it parts."""
    return "proven" if answer == "subset" else ("undecided" if answer == "undecided" else None)


def _any_string(values: Validator[Any]) -> Certainty | None:
    """Return whether ``values`` holds every string: proven, left open, or not, a probe outside it.

    A set holding every string holds each of `_PROBES`, so one that refuses either is not asked.
    """
    if not all(map(values.is_valid, _PROBES)):
        return None
    return _certainty(_STRINGS.relation_to(values))


#: The keywords by which a schema applies another in place, one of which may write a `format`,
#: and those a schema writing one holds.
_BRANCHES = ("allOf", "anyOf", "oneOf")
_APPLYING = frozenset({"$ref", *_BRANCHES})
_FORMATTING = _APPLYING | {"format"}


def _format_alone(slot: Slot) -> Certainty | None:
    """Return whether ``slot`` takes every string though its schema writes a `format`.

    The schema writes it itself, or applies in place one that does, as a ``$ref`` to a type of its
    own, or an ``anyOf`` with a ``null``, as pydantic writes an optional address. A branch beside
    that one may take every string as its author means, so there the slot is noted where the same
    schema, read with ``format`` as an assertion, is not proven to take them all.
    """
    schema = slot.schema if isinstance(slot.schema, dict) else {}
    if slot.asserted or not _FORMATTING & schema.keys():
        return None
    certainty = _any_string(slot.values)
    if "format" in schema:
        return certainty
    if certainty != "proven":
        return None
    try:
        asserted = compiled(Compiler(slot.root, assert_format=True), schema)
    except Unsupported:
        # The document is read as it stands, so this is a `format` the companion does not assert.
        return certainty
    return None if _STRINGS.relation_to(asserted) == "subset" else certainty


#: How a note writes a step to a key no property names, and to an item.
_ANY_KEY, _ANY_ITEM = ".*", "[]"


def _named(tool: str, path: tuple[str, ...]) -> str:
    """Return a place in ``tool``'s result as a note names it: ``*`` a key unnamed, ``[]`` an item.

    ``path`` holds each step written (`_own`), a property's name as a program writes it
    (`valgebra_planning.program.member`), so a property named ``*`` is ``["*"]`` and apart from
    a key no property names, and ``("a.b",)`` is ``["a.b"]`` and apart from ``a.b``.
    """
    return place(tool, ()) + "".join(path)


# A record no code compares, unpacks or prints is a plain class, which Python defines at each import
# and builds in fewer steps than a named tuple or a dataclass.
class _Said:
    """What a contract says by itself, which the findings of a library read off it.

    ``notes`` are on its arguments, on the names its schemas require and on their keywords, first
    among the tool's notes, and ``unbounded`` on the text its result holds, ``texts``. ``open`` is
    each record of its result that may hold any text under a key no schema names, written as a
    program does: the whole result, and those inside it. ``names`` are the property names its
    schemas hold.
    """

    __slots__ = ("names", "notes", "open", "texts", "unbounded")

    def __init__(
        self,
        notes: list[Finding],
        unbounded: list[Finding],
        texts: _Texts,
        opened: tuple[list[str], list[str]],
        names: frozenset[str],
    ) -> None:
        self.notes, self.unbounded, self.texts = notes, unbounded, texts
        self.open, self.names = opened, names


def _open_strings(contract: Contract) -> _Texts:
    """Return what each place in a contract's result may hold that no contract bounds (`_texts`)."""
    return _said(contract).texts


def _said(contract: Contract) -> _Said:
    """Return what a contract's schemas say of what it takes and returns and of their own keywords.

    They are read once, and what is found kept with the contract: a schema does not change, and
    the findings of a library are read again as each command asks them. The keywords are the ones
    each schema's draft ignores, as valgebra-jsonschema's `ignored_keywords` lists them of the
    schema its author wrote. A schema whose places are more than are read (`_MOST_PLACES`) is
    noted as one, and nothing else is said of them.
    """
    kept = _SAID.get(id(contract))
    if kept is not None and kept[0] is contract:
        return kept[1]
    name, (taken, given) = contract.name, contract.schemas
    takes, gives = _scan(taken), _scan(given)
    texts: _Texts = {}
    opened: list[tuple[str, ...]] = []
    try:
        read = _Read(taken)
        notes = [*_taken(contract, read, takes), *_required(name, "input", read, takes)]
    except _TooWideError:
        notes = [_wide(name, "input")]
    if contract.returns is not None:
        try:
            compiled = {id(slot.schema): slot.values for slot in contract.results}
            read = _Read(given, asserted=contract.asserted, compiled=compiled)
            notes += _required(name, "output", read, gives)
            texts, opened = _texts(contract, read, gives)
        except _TooWideError:
            notes.append(_wide(name, "output"))
    # An older draft is read upgraded, where its `$schema` stays and the companion is asked.
    words = _words("the input schema's", contract.listing.get("inputSchema"), takes)
    words += _words("the output schema's", contract.listing.get("outputSchema"), gives)
    where = f"tool {name}"
    notes += _ignored(where, words, asserted=contract.asserted)
    unbounded = [
        Finding(where, f"{_named(name, path)} may return {what}: an agent reads it unbounded", c)
        for path, (what, c) in sorted(texts.items())
    ]
    whole = [name for path in opened if not path]
    inside = [_named(name, path) for path in opened if path]
    said = _Said(notes, unbounded, texts, (whole, inside), takes.names | gives.names)
    if len(_SAID) >= _KEPT_CONTRACTS:
        _SAID.clear()
    _SAID[id(contract)] = contract, said
    return said


class _Scanned:
    """What the schema objects of a document write, those no reference names among them.

    ``names`` are the property names they declare or require, and ``keys`` the keywords they write,
    ``plain`` where draft 2020-12 reads each wherever it stands. ``loose`` says whether one requires
    a name its own `properties` do not describe, or may, and ``numbers`` whether a ``type`` of one
    names a number, or may.
    """

    __slots__ = ("keys", "loose", "names", "numbers", "plain")

    def __init__(
        self, names: frozenset[str], keys: set[str], *, plain: bool, loose: bool, numbers: bool
    ) -> None:
        self.names, self.keys, self.plain = names, keys, plain
        self.loose, self.numbers = loose or not plain, numbers or not plain


def _scan(root: object) -> _Scanned:
    """Return what the schema objects of the document ``root`` write, each read once.

    One writing a keyword draft 2020-12 may ignore, or does not define, is read whole: a reference
    may name a schema there, and every place of it is walked.
    """
    names: set[str] = set()
    keys: set[str] = set()
    loose, numbers = False, False
    waiting = [root]
    while waiting:
        node = waiting.pop()
        if not isinstance(node, dict):
            continue
        keys.update(node)
        if not numbers and (kinds := node.get("type")) is not None:
            # A `type` is a kind's name or a list of them, and no name holds one but its own.
            numbers = "number" in kinds or "integer" in kinds
        if wanted := node.get("required"):
            names.update(wanted)
            loose = loose or not node.get("properties", {}).keys() >= set(wanted)
        if _HOLDING.isdisjoint(node):
            continue
        for key in _HOLDING.intersection(node):
            held = node[key]
            if key in _NAMING:
                waiting += held.values()
                if key == "properties":
                    names.update(held)
            elif isinstance(held, list):
                waiting += held
            else:
                waiting.append(held)
    plain = keys.issubset(_ALWAYS_READ)
    listed = frozenset(names) if plain and _DEPENDING.isdisjoint(keys) else declared(root)
    return _Scanned(listed, keys, plain=plain, loose=loose, numbers=numbers)


#: The keywords holding schemas, those holding them by the names a document gives, and those beside
#: `properties` and `required` that name properties.
_NAMING = frozenset({"properties", "patternProperties", "$defs", "dependentSchemas"})
_HOLDING = _NAMING | {
    *("allOf", "anyOf", "oneOf", "not", "if", "then", "else", "prefixItems", "items"),
    *("contains", "additionalProperties", "propertyNames"),
    *("unevaluatedItems", "unevaluatedProperties"),
}
_DEPENDING = frozenset({"dependentRequired", "dependentSchemas"})

#: The keywords draft 2020-12 reads whatever stands beside them, `$schema` aside, which may name a
#: draft that does not.
_ALWAYS_READ = (ANNOTATIONS - {"$schema"}) | {
    *("$id", "$ref", "$anchor", "$defs", "$dynamicRef", "$dynamicAnchor", "format"),
    *("allOf", "anyOf", "oneOf", "not", "if", "type", "enum", "const"),
    *("multipleOf", "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"),
    *("minLength", "maxLength", "pattern", "prefixItems", "items", "contains", "uniqueItems"),
    *("minItems", "maxItems", "properties", "patternProperties", "additionalProperties"),
    *("propertyNames", "required", "minProperties", "maxProperties", "dependentRequired"),
    *("dependentSchemas", "unevaluatedItems", "unevaluatedProperties"),
}


#: What each schema the library's files write says of its keywords and the names it reads, by its
#: identity, the schema held as `_SAID` holds a contract.
_WRITTEN: dict[int, tuple[object, _Words, frozenset[str]]] = {}


def _wrote(held: Written) -> tuple[_Words, frozenset[str]]:
    """Return the keywords a written schema's draft ignores, and the property names it holds.

    A policy's guard is read against its own tool, and its names are left out.
    """
    schema = held.schema
    kept = _WRITTEN.get(id(schema))
    if kept is None or kept[0] is not schema:
        scanned = _scan(schema)
        guard = held.path[:1] == ("transitions",)
        kept = schema, _words("its", schema, scanned), frozenset() if guard else scanned.names
        if len(_WRITTEN) >= _KEPT_WRITTEN:
            _WRITTEN.clear()
        _WRITTEN[id(schema)] = kept
    return kept[1], kept[2]


def _wide(tool: str, which: str) -> Finding:
    """Return the note on a schema whose places are not read, there being too many."""
    said = (
        f"its {which} schema holds values at more than {_MOST_PLACES:,} places: no bound, name or "
        "text of one is read"
    )
    return Finding(f"tool {tool}", said, "proven")


def _words(whose: str, schema: object, held: _Scanned) -> _Words:
    """Return each keyword the draft of ``schema`` ignores, and its location there.

    A note names the keyword as ``whose``: a tool's input schema's, or a rule's by "its". A
    ``format`` is an annotation where a library asserts none, and is listed only where a ``$ref``
    beside it hides it from one that does: up to draft 7 the target stands for the whole object,
    and the keywords beside the ``$ref`` are ignored (Baazizi et al. 2027, §4.2).

    An `additionalItems` beside no `items`, or beside one that is no array, is ignored as well
    (Baazizi et al. 2027, §4.2.1). The second is left out: `items` holds every item an array
    there has, so none is left that the keyword would hold.
    """
    if held.plain:
        return []
    found = []
    for keyword, location in ignored_keywords(schema, ("format",)):
        if keyword == "additionalItems":
            holder: Any = schema
            for step in location.split("/")[1:-1]:
                name = step.replace("~1", "/").replace("~0", "~")
                holder = holder[int(name)] if isinstance(holder, list) else holder[name]
            if "items" in holder:
                continue
        found.append((whose, keyword, location))
    return found


#: What each place in a result may hold that no contract bounds, and how surely, by its steps.
_Texts = dict[tuple[str, ...], tuple[str, Certainty]]

#: Each keyword a schema's draft ignores, with how a note names the schema and its location there.
_Words = list[tuple[str, str, str]]

#: Each contract read by `_said`, with what it found, by the contract's identity; the
#: contract is held, so no other takes its identity while it is kept, and the most kept is a
#: bound on what a process holds, past which the kept are dropped.
_SAID: dict[int, tuple[Contract, _Said]] = {}
_KEPT_CONTRACTS = 256
_KEPT_WRITTEN = 4_096


def _texts(contract: Contract, read: _Read, held: _Scanned) -> tuple[_Texts, list[tuple[str, ...]]]:
    """Return each place in a contract's result that may hold any text, by its written steps.

    Each is given what it may hold, any string or any text on the lines beside one of its strings
    (`_around`), and how surely. The note's reason is what a checked result may carry to an
    agent, so every place its output schema puts a value is read, required or not, at any depth,
    in an item, or under a key no property names: each subschema of ``properties``,
    ``patternProperties``, ``additionalProperties``, ``items`` and ``prefixItems``, through
    ``allOf``, whose branches constrain one value together, ``anyOf`` and ``oneOf``, whose
    branches are alternatives, and ``$ref``, each target followed once, the reference resolved
    as the companion resolves it against the base URI of the schema object holding it. A place
    the companion will not compile apart is left out, as the planner's slots leave it.

    The records that may hold any under a key no schema names (`_opened`) are given beside them,
    but those holding one under every such key, which is a place among them.
    """
    root = read.root
    found: _Texts = {}
    places = _places(read, _of_sets(read), root)
    for path, (values, schemas) in places.items():
        if (certainty := _any_string(values)) is not None:
            found[path] = "any string", certainty
        elif (around := _around(root, values, schemas)) is not None:
            found[path] = around
    if contract.declared is None:
        places = {(): (read.set_of(root), (root,)), **places}
    key = _unlisted_key(held.names)
    opened = [
        path
        for path, (values, schemas) in places.items()
        if path not in found
        and (*path, _ANY_KEY) not in found
        and _opened(root, values, schemas, key)
    ]
    return found, sorted(opened)


#: The key a record is asked to hold a text under, where no schema names it.
_KEY = "note"


def _unlisted_key(names: frozenset[str]) -> str:
    """Return a key none of ``names`` is."""
    key = _KEY
    while key in names:
        key = f"{key}_"
    return key


#: The keywords of a schema that holds a record to nothing but the keys it lists.
_LISTING = ANNOTATIONS | {"type", "properties", "required"}


def _opened(root: object, values: Validator[Any], schemas: tuple[object, ...], key: str) -> bool:
    """Return whether a record among ``values`` holds any text under ``key``, which none names.

    A property a schema does not mention is allowed, its value held to nothing (Baazizi et al.
    2027, §3.5.1), so a schema of its keys alone leaves a record open, and one that adds
    `additionalProperties: false` does not, nor one listing its members or whose ``type`` names no
    object. Any other is asked: a record drawn of each of the place's schemas, with the text at
    ``key``, is one of ``values`` or not.
    """
    if len(schemas) == 1 and isinstance(only := schemas[0], dict):
        shut = only.get("additionalProperties") is False or not _LISTED.isdisjoint(only)
        if shut:
            return False
        if only.get("type") == "object" and _LISTING.issuperset(only):
            return True
    return any(
        all(values.is_valid({**record, key: probe}) for probe in _PROBES)
        for record in _members(root, values, schemas, "object")
    )


def _taken(contract: Contract, read: _Read, held: _Scanned) -> Iterator[Finding]:
    """Yield the notes on a tool's arguments: any string taken, a side open, a `const` untyped."""
    where, giving = f"tool {contract.name}", _of_schemas()
    for slot in contract.arguments if "format" in held.keys else ():
        at = place(slot.tool, slot.path)
        for path, one in _formatted(read, giving, slot):
            if (certainty := _format_alone(one)) is not None:
                said = f"{at}{path} takes every string: its `format` is read as an annotation"
                yield Finding(where, said, certainty)
    numbers = _places(read, _of_sides(read), read.root) if held.numbers else {}
    for path, ends in sorted(numbers.items()):
        for side, said in (("lower", ends[0]), ("upper", ends[1])):
            if said == _OPEN:
                yield Finding(where, f"{_named(contract.name, path)} has no {side} bound", "proven")
    for at in _untyped_consts(read.root) if "const" in held.keys else ():
        said = f"the input schema's `const` at {at} has no `type` beside it"
        yield Finding(where, said, "proven")


def _formatted(
    read: _Read, giving: _How[tuple[object, ...]], slot: Slot
) -> Iterator[tuple[str, Slot]]:
    """Yield an argument, and each place below it one schema writing a `format` gives, by its steps.

    The place is given as a slot, and one the companion will not compile apart is left out.
    """
    yield "", slot
    for path, (schema, *others) in sorted(_places(read, giving, slot.schema).items()):
        if others or not (isinstance(schema, dict) and _FORMATTING & schema.keys()):
            continue
        with suppress(Unsupported):
            yield "".join(path), replace(slot, schema=schema, values=read.set_of(schema))


def _around(
    root: object, values: Validator[Any], schemas: tuple[object, ...]
) -> tuple[str, Certainty] | None:
    """Return the text a place holds on the lines around one of its strings, where it holds any.

    A ``pattern`` is a search, "not implicitly anchored" (JSON Schema 2020-12 Validation,
    §6.3.3), so `obj_[0-9]+` holds `obj_1` followed by a line break and any instruction, and
    so do a pattern anchored at one end and `^a|b$`, each branch anchored at one end. A string
    drawn from each of the place's schemas stands for its values, the first one opening a side
    named: the place holds any text after it where every string that begins with it and a line
    break lies in the set, and before it where every one that ends so does. Each side is asked
    of valgebra once the set holds each probe there, as it does where it holds every such
    string: one outside it shows the side holds not every text, without the question. A bound on
    the length holds neither. A place holding no string, or one no draw reaches, is not read,
    and a schema's own alternation is read through the one string drawn of it, so `^a$|b` may
    pass where its string is `a`.
    """
    if len(schemas) == 1 and isinstance(only := schemas[0], dict) and _LISTED & only.keys():
        return None
    for drawn in _members(root, values, schemas, "string"):
        found = _beside(values, drawn)
        if found is not None:
            return found
    return None


#: The keywords that list a schema's members, or its one member: finitely many, so none holds every
#: text beside another.
_LISTED = frozenset({"enum", "const"})


def _beside(values: Validator[Any], text: str) -> tuple[str, Certainty] | None:
    """Return the text ``values`` holds on the lines beside ``text``, and how surely, or None."""
    sides: dict[str, Certainty] = {}
    for side, probes, beside in (
        ("after", [f"{text}\n{probe}" for probe in _PROBES], "^{}\\n"),
        ("before", [f"{probe}\n{text}" for probe in _PROBES], "\\n{}$"),
    ):
        if not all(map(values.is_valid, probes)):
            continue
        witness = compile_schema({"type": "string", "pattern": beside.format(_literal(text))})
        if (certainty := _certainty(witness.relation_to(values))) is not None:
            sides[side] = certainty
    if not sides:
        return None
    where = "around" if len(sides) == len(_SIDES) else next(iter(sides))
    certainty = "proven" if set(sides.values()) == {"proven"} else "undecided"
    return f"any text on the lines {where} {text!r}", certainty


#: The texts a probe puts on a line beside a place's string, a short one and one holding every
#: printable character, and the two sides it puts them on.
_PROBES = ("x", "".join(map(chr, range(0x20, 0x7F))))
_SIDES = ("after", "before")


def _united(schema: object, kind: str) -> Iterator[object]:
    """Yield ``schema``, or what each branch of its `anyOf` or `oneOf` admits of it.

    One whose ``type`` does not name ``kind`` holds none, and is left out. A branch stands beside
    the schema's other keywords and not the union, whose draw would take another branch.
    """
    if not isinstance(schema, dict):
        yield schema
        return
    kinds = schema.get("type")
    # A `type` is a kind's name or a list of them, and no name holds one but its own.
    if kinds is not None and kind not in kinds:
        return
    union = next((key for key in ("anyOf", "oneOf") if key in schema), None)
    if union is None:
        yield schema
        return
    rest = {key: held for key, held in schema.items() if key != union}
    for branch in schema[union]:
        for one in _united(branch, kind):
            yield {"allOf": [one, rest]}


def _members(
    root: object, values: Validator[Any], schemas: tuple[object, ...], kind: str
) -> Iterator[Any]:
    """Yield a value of ``kind`` of the place's set drawn from each of its schemas that yields one.

    Each is drawn from as met with the kind, the first draw of a stream seeded alike for
    every place, so a schema of strings and others yields a string where its sampler reaches
    one, and what a place yields is a function of its schemas. A union is drawn from a branch at a
    time (`_united`): one draw of the whole takes the branch it falls on, a null for a string.
    """
    for schema in itertools.chain.from_iterable(_united(one, kind) for one in schemas):
        try:
            drawn = Sampler(root, random.Random(0)).draw({"allOf": [schema, {"type": kind}]}, 1)
        except (Unsupported, RecursionError):
            continue
        if drawn and values.is_valid(drawn[0]):
            yield drawn[0]


def _literal(text: str) -> str:
    r"""Return a pattern matching ``text`` alone, each UTF-16 code unit of it escaped.

    ECMA-262 spells a code unit ``\uXXXX``, and a character past the first plane is two, so no
    character of ``text`` is read as a pattern's own.
    """
    spelled: list[str] = []
    for point in map(ord, text):
        if point > _BMP:
            past = point - _BMP - 1
            spelled.append(f"\\u{0xD800 + (past >> 10):04x}\\u{0xDC00 + (past & 0x3FF):04x}")
        else:
            spelled.append(f"\\u{point:04x}")
    return "".join(spelled)


#: The last code point of the first plane: one past it is a pair of UTF-16 code units.
_BMP = 0xFFFF


#: What a walk of a schema's places holds at each: a set and the schemas giving it, or the sides
#: of its numbers.
_Here = TypeVar("_Here")

#: What a walk holds at each place a value may sit, by its path, each step written as `_named`
#: reads it.
_Places = dict[tuple[str, ...], _Here]

#: The set of a place, and the schemas that put a value there, which a draw for one reads.
_Set = tuple[Validator[Any], tuple[object, ...]]


@dataclass(slots=True, eq=False, repr=False)
class _How(Generic[_Here]):
    """How a walk of a schema's places reads each, and puts together what two schemas say of one."""

    here: Callable[[object], _Here]
    #: What a value meeting two schemas at one place is held to, and one meeting some of several.
    both: Callable[[_Here, _Here], _Here]
    either: Callable[[Sequence[_Here]], _Here]
    #: What a schema object leaves of the places found through it, by its own keywords.
    left: Callable[[dict[str, Any], _Places[_Here]], _Places[_Here]] = lambda _, places: places
    #: What each schema was found to give, by its identity and the targets followed to it, so one
    #: that several references name is read once.
    known: dict[tuple[int, frozenset[int]], _Places[_Here]] = field(default_factory=dict)


class _TooWideError(Exception):
    """A schema holds values at more than `_MOST_PLACES` places."""


#: The most places read of a schema: two properties that name one target at each of `n` levels
#: are `2**n` places of a document `n` long.
_MOST_PLACES = 8_192


class _Read:
    """A schema document as its places are read, and the sets its slots compiled already.

    ``compiled`` holds the set of each slot of the document by its subschema's identity, and
    ``compiler`` is what compiles a place no slot compiled, made at the first.
    """

    __slots__ = ("asserted", "compiled", "compiler", "root")

    def __init__(
        self,
        root: object,
        *,
        asserted: bool = False,
        compiled: Mapping[int, Validator[Any]] | None = None,
    ) -> None:
        self.root, self.asserted, self.compiled = root, asserted, compiled or {}
        self.compiler: Compiler | None = None

    def set_of(self, schema: object) -> Validator[Any]:
        """Return the set ``schema`` compiles to; raises `Unsupported` where it does not."""
        known = self.compiled.get(id(schema)) if isinstance(schema, dict) else None
        if known is not None:
            return known
        return self.compiling().compile(schema)

    def compiling(self) -> Compiler:
        """Return what compiles and resolves the result's places, made at the first."""
        if self.compiler is None:
            self.compiler = Compiler(self.root, assert_format=self.asserted)
        return self.compiler

    def target(self, reference: str, within: object) -> object:
        """Return the subschema ``reference`` names, as valgebra-jsonschema resolves it, or None.

        The reference resolves against the base URI of ``within``, the schema object holding it,
        as the companion's `Compiler.resolve` reads it and compiles the result; one it refuses
        names no place.
        """
        try:
            return self.compiling().resolve(reference, within=within)
        except Unsupported:
            return None


#: The keywords a place below a schema is read through, one of which each schema holding a place
#: writes.
_PLACING = frozenset(
    {
        *("$ref", "allOf", "anyOf", "oneOf"),
        *("properties", "patternProperties", "additionalProperties", "items", "prefixItems"),
    }
)


def _places(
    read: _Read, how: _How[_Here], schema: object, followed: frozenset[int] = frozenset()
) -> _Places[_Here]:
    """Return what ``how`` holds at each place below ``schema`` a value may sit.

    A reference is followed once to each target: one string names two targets under two bases,
    so the target, not the string, is what the walk has followed.
    """
    if not isinstance(schema, dict) or _PLACING.isdisjoint(schema):
        return {}
    if (kept := how.known.get((id(schema), followed))) is not None:
        return kept
    found = _own(read, how, schema, followed)
    reference = schema.get("$ref")
    if isinstance(reference, str):
        target = read.target(reference, schema)
        if target is not None and id(target) not in followed:
            _meet(how, found, _places(read, how, target, followed | {id(target)}))
    for branch in schema.get("allOf") or []:
        _meet(how, found, _places(read, how, branch, followed))
    for key in ("anyOf", "oneOf"):
        if key in schema:
            branches = [_places(read, how, branch, followed) for branch in schema[key]]
            _meet(how, found, _either(how, branches))
    if len(found) > _MOST_PLACES:
        raise _TooWideError
    how.known[id(schema), followed] = found = how.left(schema, found)
    return found


def _steps(schema: dict[str, Any]) -> list[tuple[str, object]]:
    """Return each subschema a schema's own keywords hold a value below its own to, by its step."""
    steps: list[tuple[str, object]] = []
    if named := schema.get("properties"):
        steps = [(member(name), sub) for name, sub in named.items()]
    if matched := schema.get("patternProperties"):
        steps += [(_ANY_KEY, sub) for sub in matched.values()]
    if placed := schema.get("prefixItems"):
        steps += [(_ANY_ITEM, sub) for sub in placed]
    if isinstance(others := schema.get("additionalProperties"), dict):
        steps.append((_ANY_KEY, others))
    if isinstance(items := schema.get("items"), dict):
        steps.append((_ANY_ITEM, items))
    return steps


def _own(
    read: _Read, how: _How[_Here], schema: dict[str, Any], followed: frozenset[int]
) -> _Places[_Here]:
    """Return the places a schema's own keywords put a value, and the places below each.

    Two subschemas naming one place apart, as two patterns, are two keys' sets: either holds.
    """
    joined: dict[tuple[str, ...], list[_Here]] = {}
    for step, sub in _steps(schema):
        for path, held in _places(read, how, sub, followed).items():
            joined.setdefault((step, *path), []).append(held)
        try:
            here = how.here(sub)
        except Unsupported:
            continue
        joined.setdefault((step,), []).append(here)
    return _settled(how, joined)


def _meet(how: _How[_Here], found: _Places[_Here], places: _Places[_Here]) -> None:
    """Put what ``places`` says of each place beside what is found: both constrain one value."""
    for path, held in places.items():
        here = found.get(path, held)
        found[path] = held if here is held else how.both(here, held)


def _either(how: _How[_Here], branches: list[_Places[_Here]]) -> _Places[_Here]:
    """Return what the branches say of each place, a value meeting some of them."""
    joined: dict[tuple[str, ...], list[_Here]] = {}
    for places in branches:
        for path, held in places.items():
            joined.setdefault(path, []).append(held)
    return _settled(how, joined)


def _settled(how: _How[_Here], joined: dict[tuple[str, ...], list[_Here]]) -> _Places[_Here]:
    """Return what each place holds, a value there meeting one of what is ``joined`` for it."""
    return {path: ats[0] if len(ats) == 1 else how.either(ats) for path, ats in joined.items()}


def _of_schemas() -> _How[tuple[object, ...]]:
    """Return how the schemas that give each place are read, none of them compiled."""
    return _How(lambda schema: (schema,), lambda one, other: _once([one, other]), _once)


def _once(givers: Iterable[tuple[object, ...]]) -> tuple[object, ...]:
    """Return each schema of ``givers`` once, in the order they are met.

    A schema gives a place through each reference to it, and two at each of `n` levels are `2**n`.
    """
    return tuple({id(schema): schema for schemas in givers for schema in schemas}.values())


def _of_sets(read: _Read) -> _How[_Set]:
    """Return how the set of each place is read, with the schemas that give it."""
    return _How(
        lambda schema: (read.set_of(schema), (schema,)),
        lambda one, other: (intersection(one[0], other[0]), _once([one[1], other[1]])),
        lambda ats: (union(*(values for values, _ in ats)), _once(schemas for _, schemas in ats)),
    )


#: What a schema says of one side of the numbers it admits, each past the one before it where a
#: value may meet either of two: a bound closes the side, or no number is admitted; no bound
#: closes it, and no ``type`` names a number; and none closes it for a number a ``type`` names.
_SHUT, _UNNAMED, _OPEN = range(3)

#: The lower and the upper side of the numbers a schema admits, by the schema's identity.
_Sides = dict[int, tuple[int, int]]
_SHUT_BOTH = _SHUT, _SHUT

#: The keywords that bound no number: those applying a schema in place that a range is read
#: through, those naming the schema they stand in, those a string, an array or an object alone is
#: held to (JSON Schema 2020-12 Validation, §6.3, §6.4, §6.5), and a step, which every range past
#: another holds a multiple of.
_THROUGH = _NAMES | {
    *("$ref", "allOf", "anyOf", "oneOf"),
    *("minLength", "maxLength", "pattern", "format"),
    *("items", "prefixItems", "additionalItems", "unevaluatedItems", "contains", "minContains"),
    *("maxContains", "minItems", "maxItems", "uniqueItems"),
    *("properties", "patternProperties", "additionalProperties", "unevaluatedProperties"),
    *("propertyNames", "required", "minProperties", "maxProperties"),
    *("dependentRequired", "dependentSchemas", "dependencies", "multipleOf"),
}

#: The keywords by which a schema holds a value below its own.
_BELOW = (_PLACING - _APPLYING) | {"unevaluatedProperties", "unevaluatedItems"}

#: The keywords by which a schema holds a value to more than the places below it say apart.
_CHOOSING = frozenset(
    {"not", "if", "enum", "const", "contains", "dependentSchemas", "dependencies", "$dynamicRef"}
)


def _of_sides(read: _Read) -> _How[tuple[int, int]]:
    """Return how the open sides of the numbers at each place are read.

    A side is claimed open only where the schemas a record or an array is held to (`_applied`) say
    of each number below it all there is to say (`_apart`); otherwise each is left shut.
    """
    known: _Sides = {}

    def left(schema: dict[str, Any], places: _Places[tuple[int, int]]) -> _Places[tuple[int, int]]:
        if not any(_OPEN in ends for ends in places.values()):
            return places
        if _apart(read, _applied(read, schema)):
            return places
        return dict.fromkeys(places, _SHUT_BOTH)

    return _How(lambda schema: _sides(read, schema, known), _narrower, _wider, left)


def _applied(read: _Read, schema: object) -> list[dict[str, Any]]:
    """Return each schema object a value meeting ``schema`` is held to in place, or may be."""
    found: dict[int, dict[str, Any]] = {}
    waiting = [schema]
    while waiting:
        one = waiting.pop()
        if not isinstance(one, dict) or id(one) in found:
            continue
        found[id(one)] = one
        if "$ref" in one:
            waiting.append(read.target(one["$ref"], one))
        for key in _BRANCHES:
            waiting += one.get(key) or ()
    return list(found.values())


def _apart(read: _Read, applied: Sequence[dict[str, Any]]) -> bool:
    """Return whether each place below a value is bounded by the schemas the walk reads there alone.

    It is not where the value is held to a `not`, an `if` or a list of members too, to one branch
    of a `oneOf` that shares a value with another, or to what one schema says of keys or items
    that another names: an `additionalProperties` reads the `properties` beside it, and none of an
    `allOf`'s other branches (Baazizi et al. 2027, §4.4).
    """
    if not all(_CHOOSING.isdisjoint(one) for one in applied):
        return False
    naming = [one for one in applied if not _BELOW.isdisjoint(one)]
    if len(naming) > 1 and any(_binds_others(one) for one in naming):
        return False
    if any("patternProperties" in one and "properties" in one for one in naming):
        return False
    return all(_exclusive(read, one.get("oneOf") or ()) for one in applied)


def _binds_others(schema: dict[str, Any]) -> bool:
    """Return whether ``schema`` bounds the value of a key or an item another schema may name."""
    others = ("additionalProperties", "unevaluatedProperties", "unevaluatedItems")
    return "patternProperties" in schema or any(isinstance(schema.get(key), dict) for key in others)


def _narrower(one: tuple[int, int], other: tuple[int, int]) -> tuple[int, int]:
    """Return the sides two schemas leave: shut where either is, else as the one saying more."""
    lows, highs = (one[0], other[0]), (one[1], other[1])
    return min(lows) and max(lows), min(highs) and max(highs)


def _wider(branches: Sequence[tuple[int, int]]) -> tuple[int, int]:
    """Return the sides some branch leaves, each as open as the most open one does."""
    return max(low for low, _ in branches), max(high for _, high in branches)


def _exclusive(read: _Read, branches: Sequence[object]) -> bool:
    """Return whether valgebra proves no value meets two of ``branches``, a `oneOf`'s.

    A value of one is then one of the whole, as of an `anyOf`'s. A `oneOf` refuses a value two of
    its branches hold (JSON Schema 2020-12 Core, §10.2.1.3), so two open on one side may close it.
    """
    try:
        sets = [read.set_of(branch) for branch in branches]
    except Unsupported:
        return False
    return all(meet(one, other) == "subset" for one, other in combinations(sets, 2))


def _sides(read: _Read, schema: object, known: _Sides) -> tuple[int, int]:
    """Return what ``schema`` says of the lower and of the upper side of the numbers it admits.

    A value meets the schema's own keywords (`_own_sides`), what its ``$ref`` names, resolved as
    the companion resolves it, and each branch of its ``allOf``, so one bound among them closes a
    side; and it meets some branch of its ``anyOf``, so a side is as open as the most open branch
    leaves it (JSON Schema 2020-12 Core, §8.2.3.1, §10.2.1.1, §10.2.1.2), and of its ``oneOf``
    where no two share a value (`_exclusive`). A side open in two schemas is open in their meet:
    past the last bound each holds every multiple of its step.
    An older draft, in which a ``$ref`` hides the keywords beside it, is upgraded already
    (`Slot.root`). ``known`` holds each schema read, so one that several references name is read
    once, and the companion compiles no schema that comes back to itself in place.
    """
    if not isinstance(schema, dict):
        # `true` admits every number and names none, and `false` admits none.
        said = _UNNAMED if schema is True else _SHUT
        return said, said
    if id(schema) in known:
        return known[id(schema)]
    met = [_own_sides(schema)]
    met += [_sides(read, branch, known) for branch in schema.get("allOf", ())]
    if "$ref" in schema:
        met.append(_sides(read, read.target(schema["$ref"], schema), known))
    for key in ("anyOf", "oneOf"):
        if key in schema:
            wide = _wider([_sides(read, branch, known) for branch in schema[key]])
            shut = key == "oneOf" and _OPEN in wide and not _exclusive(read, schema[key])
            met.append(_SHUT_BOTH if shut else wide)
    known[id(schema)] = reduce(_narrower, met)
    return known[id(schema)]


def _own_sides(schema: dict[str, Any]) -> tuple[int, int]:
    """Return what the keywords ``schema`` asserts itself say of the sides, `_THROUGH` aside.

    They are read as the companion's `interval` reads a range once each keyword outside its
    vocabularies is dropped, an annotation (`READ_KEYWORDS`); a ``type`` list by its numbers, since
    a bound holds of numbers alone (JSON Schema 2020-12 Validation, §6.1.1, §6.2); and one with
    no ``type`` as of a number. Any other keyword beside them shuts both sides, as an ``enum``
    does. So does a ``$dynamicRef``, whose target the schemas applied before it choose.
    """
    kinds = schema.get("type", "number")
    if isinstance(kinds, list) and ("number" in kinds or "integer" in kinds):
        # Read as numbers, an integer type list too: its sides are those of its numbers.
        kinds = "number"
    if kinds not in ("integer", "number"):
        return _SHUT, _SHUT
    own = {
        keyword: value
        for keyword, value in schema.items()
        if keyword in READ_KEYWORDS and keyword not in _THROUGH
    }
    reading = interval(own | {"type": kinds})
    if reading is None:
        return _SHUT, _SHUT
    said = _OPEN if "type" in schema else _UNNAMED
    return (said if reading.low is None else _SHUT), (said if reading.high is None else _SHUT)


def _required(tool: str, which: str, read: _Read, held: _Scanned) -> Iterator[Finding]:
    """Yield each name one of a contract's schemas requires that no keyword beside it describes.

    It is one more key, allowed with no constraint on its value (Baazizi et al. 2027, §3.5.1), so
    `sped` required beside a property `speed` leaves the speed optional and refuses the call that
    gives it alone. The names a value is described by are those of every schema applied to it in
    place, and where one of them describes its keys by a pattern, or every other key, none is
    noted. A name under a `not` or an `if` is asked about and not required. Where a schema closes
    its record to the key it requires, no record meets it.
    """
    if not held.loose:
        return
    wanted: dict[tuple[str, ...], set[str]] = {}
    described: dict[tuple[str, ...], set[str]] = {}
    shut: set[tuple[str, ...]] = set()
    for path, node, asserted in _nodes(read, read.root):
        described.setdefault(path, set()).update(node.get("properties") or ())
        if len(described) > _MOST_PLACES:
            raise _TooWideError
        others = [node.get(key) for key in ("additionalProperties", "unevaluatedProperties")]
        if False in others:
            shut.add(path)
        if not _MATCHING.isdisjoint(node) or any(isinstance(other, dict) for other in others):
            described[path].update(held.names)
        if asserted:
            wanted.setdefault(path, set()).update(node.get("required") or ())
    for path, names in sorted(wanted.items()):
        if unread := sorted(names - described[path]):
            said = (
                f"its {which} schema requires {likened(unread, described[path])} of "
                f"{_named(tool, path)}, which no `properties` beside it describes"
            )
            how = ", and is closed to other keys" if path in shut else ": any value there meets it"
            yield Finding(f"tool {tool}", said + how, "proven")


#: The keywords that hold a key to a pattern or to a set, whatever its name is.
_MATCHING = frozenset({"patternProperties", "propertyNames"})

#: The keywords by which a schema applies another in place to ask a question of the value alone.
_ASKING = ("not", "if", "then", "else")


def _nodes(read: _Read, schema: object) -> Iterator[tuple[tuple[str, ...], dict[str, Any], bool]]:
    """Yield each schema object applied at each place of ``schema``, and whether it is asserted.

    One is read once at a place, however many references name it there, and a target once on the
    way to a place, as `_places` reads it.
    """
    waiting: list[tuple[tuple[str, ...], object, frozenset[int], bool]]
    waiting = [((), schema, frozenset(), True)]
    met = set()
    while waiting:
        path, one, followed, asserted = waiting.pop()
        if not isinstance(one, dict) or (path, id(one), asserted) in met:
            continue
        met.add((path, id(one), asserted))
        yield path, one, asserted
        target = read.target(one["$ref"], one) if "$ref" in one else None
        if target is not None and id(target) not in followed:
            waiting.append((path, target, followed | {id(target)}, asserted))
        for key in _BRANCHES:
            waiting += [(path, branch, followed, asserted) for branch in one.get(key) or ()]
        asked = [one[key] for key in _ASKING if key in one]
        asked += (one.get("dependentSchemas") or {}).values()
        waiting += [(path, sub, followed, False) for sub in asked]
        waiting += [((*path, step), sub, followed, asserted) for step, sub in _steps(one)]


def _ignored(where: str, ignored: _Words, *, asserted: bool, under: str = "") -> Iterator[Finding]:
    """Yield a note on each keyword a schema's draft ignores that its author likely means to assert.

    One of the companion's own is ignored where the draft does not define it, as `prefixItems`
    in draft 7 and `additionalItems` in draft 2020-12; beside a ``$ref`` in drafts 4 to 7, where a
    schema is its ``$ref`` alone (Baazizi et al. 2027, §4.2), so a `maximum` there caps nothing, nor
    does a `format` type the value where the library asserts it, and valgebra reads it so; and
    beside none of the keyword it adds to, as a `then` beside no `if`. Any other is an
    annotation, so `"maximun": 0.5` caps nothing either, and where it comes within `_SLIP` of a
    keyword that asserts, `format` among them where the library asserts it, it likely misspells
    that one, which the note names. One naming its schema (`_NAMES`) asserts nothing where it is
    read, and one spelled ``x-`` is an extension's, as MCP spells `x-mcp-header` in an input
    schema (MCP 2026-07-28, Tools): neither is noted. ``ignored`` holds whose keyword the note
    says each is, the keyword and its location, and the note gives the object holding it, in the
    entry that holds the schema at ``under``.
    """
    asserting = (SUPPORTED | {"format"}) if asserted else SUPPORTED
    for whose, keyword, location in ignored:
        if keyword.startswith("x-") or keyword in _NAMES:
            continue
        at = under + location.rpartition("/")[0] or "/"
        said = f"{whose} `{keyword}` at {at} asserts nothing: its draft"
        # The best match is first.
        near = get_close_matches(keyword, asserting, cutoff=_SLIP)
        if keyword in asserting or keyword in _EARLIER:
            yield Finding(where, f"{said} ignores it there", "proven")
        elif near:
            yield Finding(where, f"{said} names no such keyword ({near[0]}?)", "proven")


def _untyped_consts(schema: object, path: str = "") -> Iterator[str]:
    """Yield the place of each `const` in ``schema`` with no `type` beside it."""
    if isinstance(schema, list):
        for index, item in enumerate(schema):
            yield from _untyped_consts(item, f"{path}/{index}")
        return
    if not isinstance(schema, dict):
        return
    if "const" in schema and "type" not in schema:
        yield path or "/"
    for keyword, value in schema.items():
        if keyword in ("const", "enum", "default", "examples"):
            continue
        if keyword in _NAMED and isinstance(value, dict):
            for name, part in value.items():
                yield from _untyped_consts(part, f"{path}/{keyword}/{name}")
        else:
            yield from _untyped_consts(value, f"{path}/{keyword}")


def _ungated(
    arguments: Sequence[Slot], goals: Sequence[Validator[Any]]
) -> frozenset[Validator[Any]]:
    """Return the sets of ``goals``, and of each argument that is no gate."""
    return frozenset([*goals, *[slot.values for slot in arguments if not _gate(slot)]])


def _gate(slot: Slot) -> bool:
    """Return whether ``slot`` takes one JSON value, or booleans alone."""
    listed = slot.listed()
    if not listed:
        return False
    return len({json_key(value) for value in listed}) == 1 or all(
        isinstance(value, bool) for value in listed
    )


def _gate_only(
    contract: Contract,
    arguments: Sequence[Slot],
    wide: Collection[Validator[Any]],
    goals: list[Validator[Any]],
) -> Certainty | None:
    """Return whether every argument a destructive tool's results meet is a gate, and no goal.

    ``arguments`` holds the library's, and ``wide`` the sets that are no gate (`_ungated`).
    Most tools return a value of a goal's own set, or of an argument's that is no gate: a set that
    holds a value meets itself, so each is asked that alone, before any pair of two sets.
    """
    if "destructiveHint" not in contract.hints or not contract.results:
        return None
    results = [result.values for result in contract.results]
    if any(values in wide and emptiness(values) == "not_subset" for values in results):
        return None
    ended = [meet(values, goal) for values in results for goal in goals]
    if "not_subset" in ended:
        return None
    answers = []
    for values, slot in itertools.product(results, arguments):
        answers.append(answer := meet(values, slot.values))
        if answer == "not_subset" and slot.values in wide:
            return None
    if "not_subset" not in answers:
        return None
    return "undecided" if "undecided" in answers + ended else "proven"


def _undeclared_only(
    contract: Contract, targets: list[tuple[str, Validator[Any]]]
) -> Iterator[tuple[str, Certainty]]:
    """Yield each target the whole result meets only through keys its schema does not declare.

    The meet is asked of the result as declared and of it read closed at its root, where a
    nested record stays as written: `unevaluatedProperties: false` refuses a key exactly where no
    keyword evaluated it (Attouche et al. 2024, §2.2), so a target the first meets and the second
    misses is met through undeclared keys alone. A result the library reads closed meets no such
    target, and one the companion cannot close is not asked. Most results meet no target, and
    theirs is not closed.
    """
    if contract.returns is None or contract.declared is not None or not contract.results:
        return
    met = [one for one in targets if meet(contract.returns, one[1]) == "not_subset"]
    if not met:
        return
    whole = contract.result()
    try:
        shut = compile_schema(closed(whole.schema), assert_format=whole.asserted)
    except Unsupported:
        return
    for name, target in met:
        certainty = _certainty(meet(shut, target))
        if certainty is not None:
            yield name, certainty


def findings(library: Library) -> list[Finding]:
    """Return every contract of ``library`` wider than its keywords suggest, or that may be."""
    tools = dict(library.tools)
    goals = [problem.task.goal for problem in library.problems]
    every = [
        (place(slot.tool, slot.path), slot.values)
        for tool in tools.values()
        for slot in tool.arguments
    ] + [(f"the goal of {p.task.name}", p.task.goal) for p in library.problems]
    # A key is met in a record alone, so a target proven to hold none is asked of no result.
    targets = [one for one in every if meet(one[1], RECORDS) != "subset"]
    found: list[Finding] = []
    arguments = [slot for tool in tools.values() for slot in tool.arguments]
    ends = any("destructiveHint" in tool.hints for tool in tools.values())
    wide = _ungated(arguments, goals) if ends else frozenset()
    for name, contract in sorted(tools.items()):
        where = f"tool {name}"
        said = _said(contract)
        found += said.notes
        found += [
            Finding(
                where,
                f"its result meets {target} only through keys its output schema does not declare",
                certainty,
            )
            for target, certainty in _undeclared_only(contract, targets)
        ]
        found += said.unbounded
        gate = _gate_only(contract, arguments, wide, goals)
        if gate is not None:
            found.append(
                Finding(
                    where,
                    "it is destructive, and its results meet only arguments taking one value or"
                    " a boolean, and no goal: a plan calls it only to fill a gate",
                    gate,
                )
            )
    written = [(held, *_wrote(held)) for held in library.written()]
    for held, words, _ in written:
        # A misspelled bound leaves a goal, a guard or a set holding what its author refuses.
        if words:
            found += _ignored(held.where, words, asserted=library.asserted, under=held.at)
    return (
        found
        + _unnamed_texts(tools)
        + _misread(library, written)
        + _unmet(library, written)
        + _unlisted(library)
        + _discharged(library)
        + _unsliced(library)
        + _unpaired(library)
        + _unkeyed(library)
        + _untold(library)
        + _unparted(library)
        + _echoed(library)
        + _left(library)
        + _guards(library)
        + _given_back(library)
    )


#: What an agent may read of a result no schema bounds: of a whole one, in a record inside it, and
#: of a tool that declares none.
_WHOLE = (
    "a result of {} may hold any text under a key its output schema does not name, and an agent "
    'reads it: `"closedResults": true` refuses one'
)
_INSIDE = (
    "a record at {} may hold any text under a key its schema does not name, and an agent reads it: "
    '`"additionalProperties": false` there refuses one'
)
_BARE = "{} declare{} no output schema, and an agent reads whatever a call answers"


def _unnamed_texts(tools: Mapping[str, Contract]) -> list[Finding]:
    """Return the notes on the text an agent may read under a key no schema names, or in none.

    Each is one line for the library: a server writes its records alike, and `closedResults`
    closes every whole result at once.
    """
    held = sorted(tools.items())
    opened = [_said(contract).open for _, contract in held]
    whole = [at for one, _ in opened for at in one]
    inside = [at for _, some in opened for at in some]
    bare = [name for name, contract in held if contract.returns is None]
    notes = ((whole, _WHOLE), (inside, _INSIDE), (bare, _BARE))
    return [
        Finding("tools.json", said.format(_listed(names), "s" * (len(names) == 1)), "proven")
        for names, said in notes
        if names
    ]


def _listed(names: Sequence[str]) -> str:
    """Return ``names`` as a sentence lists them."""
    return " and ".join([*[", ".join(names[:-1])][: len(names) - 1], names[-1]])


def _misread(
    library: Library, written: Sequence[tuple[Written, _Words, frozenset[str]]]
) -> list[Finding]:
    """Return each set a library writes beside its tools reading a property no schema of them lists.

    A record lacking a key meets a `properties` naming it (JSON Schema 2020-12 Core, §10.3.2.1),
    so `distnce_m` capped caps no distance, and none meets a `required` naming it. A guard of a
    policy is read against its own tool (`_guards`), and a task's inputs name their own
    keys. Where a tool declares no result, its results may hold the key, and it is noted only
    beside one a schema lists that it resembles.
    """
    given = [names for held, _, names in written if held.path[:1] == ("inputs",)]
    tools = library.tools.values()
    known: frozenset[str] = frozenset().union(
        *(_said(contract).names for contract in tools), *given
    )
    listed = all(contract.returns is not None for contract in tools)
    found = []
    for held, _, names in written:
        unread = sorted(names - known)
        if not listed:
            unread = [name for name in unread if get_close_matches(name, known)]
        if unread:
            said = (
                f"reads {likened(unread, known)}, in no `properties` of a tool's schemas or a "
                "task's inputs"
            )
            found.append(Finding(held.where, said, "proven"))
    return found


def _unmet(library: Library, written: Sequence[tuple[Written, object, object]]) -> list[Finding]:
    """Return each goal, and each set under ``stops``, that no result a tool may return meets.

    A program answers with what a tool returned, or with an input inside the goal already, and
    stops on a whole value. A set none of them meets is most likely one misspelled, so each member
    it lists that none of theirs is stands beside the nearest. Where what the tools return is not
    all known (`valgebra_planning.vacuity._places_of`) nothing is said of a goal, and a goal no
    value meets at all is a vacuous one (`valgebra_planning.vacuity.vacuities`).
    """
    tools = library.tools.values() if library.problems else ()
    known = all(contract.returns is not None for contract in tools)
    results = {slot.values for contract in tools for slot in contract.results} if known else set()
    everywhere: list[Slot] | None = None
    found = []
    for problem in library.problems:
        task = problem.task
        where = f"task {task.name}"
        goals = task.preferred or ((task.goal, task.goal_schema),)
        for at, (wanted, schema) in enumerate(goals if known else (), 1):
            # Most goals are a field's own set, or are met by one: no place below is read for it.
            if wanted in results or any(meet(values, wanted) != "subset" for values in results):
                continue
            if everywhere is None:
                everywhere = _places_of([contract.result() for contract in tools])
            named = f"goal {at} of its `goals`" if task.preferred else "the goal"
            if (
                everywhere
                and _meets_none(everywhere, wanted)
                and not any(
                    inside(slot.values, wanted) == "subset"
                    for slots in task.held.values()
                    for slot in slots
                )
            ):
                said = f"no result of a tool, and no field one declares, meets {named}"
                found.append(Finding(where, said + _misspelled(schema, everywhere), "proven"))
        for origin, wanted in task.stops:
            given = origin in task.held
            if not given and library.tools[origin].returns is None:
                continue
            whole = task.held[origin][0] if given else library.tools[origin].result()
            if _meets_none([whole], wanted):
                said = f"no {'value' if given else 'result'} of {origin} meets its set in `stops`"
                texts = {(held.where, held.path): held.schema for held, _, _ in written}
                schema = texts.get((where, ("stops", origin)))
                found.append(
                    Finding(where, said + _misspelled(schema, _places_of([whole])), "proven")
                )
    return found


def _meets_none(places: Sequence[Slot], wanted: Validator[Any]) -> bool:
    """Return whether valgebra proves some value is in ``wanted``, and none of any of ``places``."""
    return meet(wanted, wanted) != "subset" and all(
        meet(slot.values, wanted) == "subset" for slot in places
    )


def _misspelled(schema: object, places: Sequence[Slot]) -> str:
    """Return a clause naming each text ``schema`` lists that no place does, or nothing."""
    known = {one for slot in places for one in slot.listed() or () if isinstance(one, str)}
    written = sorted(_listed_texts(schema) - known)
    return f": {likened(written, known)}" if known and written else ""


def _listed_texts(schema: object) -> set[str]:
    """Return each text a schema lists as a ``const`` or in an ``enum``, at any depth."""
    found: set[str] = set()
    waiting = [schema]
    while waiting:
        node = waiting.pop()
        if isinstance(node, dict):
            for key, held in node.items():
                if key == "const" or (key == "enum" and isinstance(held, list)):
                    found.update(
                        one
                        for one in chain((), held if key == "enum" else [held])
                        if isinstance(one, str)
                    )
                else:
                    waiting.append(held)
        elif isinstance(node, list):
            waiting += node
    return found


def _closed_guard(
    values: Validator[Any], schema: object, guard: Validator[Any], *, asserted: bool
) -> tuple[str, Certainty] | None:
    """Return whether every value read closed meets a guard, or none does, where some does.

    ``values`` is the record as declared, and ``schema`` its document, read closed at its root:
    `unevaluatedProperties: false` refuses a key exactly where no keyword evaluated it
    (Attouche et al. 2024, §2.2). A guard the record as declared meets for some values and not
    for others, and that every value or none read closed meets, decides only through keys the
    schema does not declare. A guard valgebra proves every JSON value meets holds every record,
    and is asked so first, a question valgebra answers at once where the record's own costs it a
    walk, and one whose answer the record's would give; one the companion cannot close is not
    asked.
    """
    if JSON.relation_to(guard) == "subset" or values.relation_to(guard) != "not_subset":
        return None
    if meet(values, guard) != "not_subset":
        return None
    try:
        shut = compile_schema(closed(schema), assert_format=asserted)
    except Unsupported:
        return None
    every = _certainty(shut.relation_to(guard))
    if every is not None:
        return "every", every
    none = _certainty(meet(shut, guard))
    return None if none is None else ("no", none)


def _guards(library: Library) -> list[Finding]:
    """Return the notes on each guard of a policy: on what alone it turns, and what it passes."""
    found = []
    for name, policy in sorted(library.policies.items()):
        for at, transition in enumerate(policy.transitions):
            contract = library.tools.get(transition.tool)
            if contract is None:
                continue
            where = f"policy {name}, transition {at} ({transition.source} -> {transition.target})"
            found += _guard_notes(where, transition, contract)
            if _opens(policy, transition):
                found += _unasked(where, transition, contract)
            if transition.target in policy.bad:
                found += _by_default(where, transition, contract)
    return found


def _opens(policy: Policy, transition: Transition) -> bool:
    """Return whether ``transition`` ends an obligation, or nears a call its source refuses.

    It nears one where fewer calls are left to a state that takes it. A guard that also holds of a
    record lacking its key is then met by an answer that says nothing; into any other state it
    holds a run to as much, or to more.
    """
    if transition.target in policy.bad:
        return False
    if transition.source in policy.pending and transition.target not in policy.pending:
        return True
    refusing: dict[str, set[str]] = {}
    steps = []
    for step in policy.transitions:
        if step.target in policy.bad:
            refusing.setdefault(step.tool or step.hint, set()).add(step.source)
        else:
            steps.append((step.source, step.target))
    states = {at for step in steps for at in step}
    for sources in refusing.values():
        near = states - sources
        while transition.source not in near:
            if transition.target in near:
                return True
            more = {source for source, target in steps if target in near} - near
            if not more:
                break
            near |= more
    return False


def _unasked(where: str, transition: Transition, contract: Contract) -> Iterator[Finding]:
    """Yield each key a guard names that its tool may leave out, the guard met without it.

    `properties` holds of a record lacking the key (JSON Schema 2020-12 Core, §10.3.2.1), so a
    guard on `yes` alone passes `{"note": "nobody spoke"}`. A key the tool's own schema requires, or
    none of its schemas lists, is not noted here: the first is always there, and a guard on the
    second decides nothing (`_guard_notes`).
    """
    tool = transition.tool
    asked = [
        (
            (f"a call to {tool}", "its guard"),
            (contract.accepts, contract.schemas[0], {slot.path[0] for slot in contract.arguments}),
            (transition.guard, transition.guard_schema),
        )
    ]
    if transition.result is not None and contract.returns is not None:
        whole = contract.result()
        asked.append(
            (
                (f"a result of {tool}", "its guard on it"),
                (contract.returns, whole.schema, {*whole.declared()}),
                (transition.result, transition.result_schema),
            )
        )
    for (record, its), (records, schema, names), (guard, wrote) in asked:
        if not isinstance(wrote, dict) or not isinstance(schema, dict):
            continue
        held = {*(wrote.get("required") or ()), *(schema.get("required") or ())}
        read = wrote.get("properties") or {}
        for key in sorted(read.keys() & names - held):
            alone = {name: wrote[name] for name in _SHARED if name in wrote}
            try:
                turning = compile_schema(
                    alone | {"properties": {key: read[key]}}, assert_format=contract.asserted
                )
            except Unsupported:
                turning = guard
            if _met_without(key, records, guard, turning):
                said = (
                    f"{record} may leave out {key}, and meets {its} without it: "
                    f'`"required": [{quoted(key)}]` in the guard asks for it'
                )
                yield Finding(where, said, "proven")


def _by_default(where: str, transition: Transition, contract: Contract) -> Iterator[Finding]:
    """Yield each argument a guard into a bad state requires, whose default that guard refuses.

    A tool called without an argument takes the ``default`` its schema gives (JSON Schema 2020-12
    Validation, §9.2), and a guard requiring the key reads no record that lacks it: a walk at the
    default speed passes where one that names that speed does not.
    """
    tool, guard = transition.tool, transition.guard
    for slot in contract.arguments:
        if not isinstance(slot.schema, dict) or "default" not in slot.schema:
            continue
        key, default = slot.path[0], slot.schema["default"]
        lacking = complement(compile_schema({"required": [key]}))
        named = compile_schema({"required": [key], "properties": {key: {"const": default}}})
        bare = intersection(contract.accepts, lacking)
        if (
            meet(intersection(contract.accepts, named), guard) == "not_subset"
            and meet(bare, JSON) == "not_subset"
            and meet(bare, guard) == "subset"
        ):
            said = (
                f"a call to {tool} may leave out {key}, and meets the guard only if it names it, "
                f"though the default, {json.dumps(default)}, does: with no {key} in its `required` "
                "the guard refuses both"
            )
            yield Finding(where, said, "proven")


#: The keywords a schema's references are resolved by, which one of its keys read alone keeps.
_SHARED = ("$schema", "$id", "$defs", "definitions")


def _met_without(
    key: str, records: Validator[Any], guard: Validator[Any], turning: Validator[Any]
) -> bool:
    """Return whether valgebra proves some of ``records`` meet ``guard`` for lacking ``key``.

    One lacking it is met, and one holding it lies outside ``turning``, what the guard says of the
    key alone.
    """
    holding: Validator[Any] = compile_schema({"required": [key]})
    if meet(intersection(records, guard), complement(holding)) != "not_subset":
        return False
    return inside(intersection(records, holding), turning) == "not_subset"


def _guard_notes(where: str, transition: Transition, contract: Contract) -> list[Finding]:
    """Return the notes on a transition's two guards that only keys their schemas omit part."""
    tool, found = transition.tool, []
    read = _closed_guard(
        contract.accepts, contract.schemas[0], transition.guard, asserted=contract.asserted
    )
    if read is not None:
        names = [slot.path[0] for slot in contract.arguments]
        unread = unnamed(transition.guard_schema, names, f"{tool}'s input schema")
        said = (
            f"{read[0]} argument record of {tool} carrying only keys its input schema declares"
            f" meets its guard{unread}"
        )
        found.append(Finding(where, said, read[1]))
    if transition.result is None:
        return found
    if contract.returns is None or contract.declared is not None:
        return found
    whole = contract.result()
    read = _closed_guard(contract.returns, whole.schema, transition.result, asserted=whole.asserted)
    if read is not None:
        unread = unnamed(transition.result_schema, whole.declared(), f"{tool}'s output schema")
        said = (
            f"{read[0]} result of {tool} carrying only keys its output schema declares meets its"
            f" guard on it{unread}"
        )
        found.append(Finding(where, said, read[1]))
    return found


def _discharged(library: Library) -> list[Finding]:
    """Return each move no call makes that leaves a pending state for one that is not.

    A pending state is an obligation a path may not end in, met by the call that leaves it; a lapse,
    or an event the host reports, leaves it with no call, so the run ends with the obligation unmet
    and nothing open.
    """
    return [
        Finding(
            f"policy {name}",
            f"{_uncalled(step)} out of the pending {step.source} into {step.target} ends an "
            "obligation, with no call that meets it",
            "proven",
        )
        for name, policy in sorted(library.policies.items())
        for step in policy.uncalled
        if step.source in policy.pending and step.target not in policy.pending
    ]


def _uncalled(step: Lapse | Report) -> str:
    """Return how a finding names a move no call makes."""
    if isinstance(step, Report):
        return f"the event {step.event}"
    return f"the lapse after {step.seconds:g} s"


def _unsliced(library: Library) -> list[Finding]:
    """Return each argument two tools of a policy stating no `per` take.

    A policy naming no `per` is one instance for the whole program, the base property read once
    and not once for each binding of a parameter (Roşu and Chen 2012, Def. 12), so a call on one
    value of an argument steps it for a call on any other: a yes on one object admits a grasp of
    another, a program the walk proves and the planner writes. Where two tools its transitions
    name take an argument of one name, `per` naming it holds an instance for each of its values,
    and `per` null states the one instance, which is then the author's reading and not noted.
    """
    found = []
    for name, policy in sorted(library.policies.items()):
        if policy.per != "":
            continue
        taking: dict[str, list[str]] = {}
        for tool in sorted(policy.tools()):
            contract = library.tools.get(tool)
            for argument in sorted(
                {slot.path[0] for slot in contract.arguments} if contract else ()
            ):
                taking.setdefault(argument, []).append(tool)
        for argument, tools in sorted(taking.items()):
            if len(tools) > 1:
                said = (
                    f"{_listed(tools)} take {argument}, and it names no `per`: a call on one "
                    f"{argument} steps it for a call on any other"
                )
                found.append(Finding(f"policy {name}", said, "proven"))
    return found


def _unpaired(library: Library) -> list[Finding]:
    """Return each argument beside a policy's `per` that a guarded call and what admits it take.

    A yes to hand a mug to Anna, held `per` object, admits handing the mug to Bo: the instance is
    of the parameters the policy names and of no other (Roşu and Chen 2012, Def. 12). `per` naming
    both holds one for each pair. A list is every parameter the author means, so it is not noted.
    """
    found = []
    for name, policy in sorted(library.policies.items()):
        per = policy.per
        if not isinstance(per, str):
            continue
        takes = {
            tool: {slot.path[0] for slot in contract.arguments} - {per}
            for tool in policy.tools()
            if (contract := library.tools.get(tool)) is not None
            and any(slot.path[0] == per for slot in contract.arguments)
        }
        barred = {
            (step.source, step.tool) for step in policy.transitions if step.target in policy.bad
        }
        taking: dict[str, set[str]] = {}
        for source, guarded in barred:
            for step in policy.transitions:
                if step.source == source and {
                    (step.source, step.tool),
                    (step.target, guarded),
                }.isdisjoint(barred):
                    for argument in takes.get(guarded, set()) & takes.get(step.tool, set()):
                        taking.setdefault(argument, set()).update((guarded, step.tool))
        found += [
            Finding(
                f"policy {name}",
                f"{_listed(sorted(tools))} take {argument} too, and its `per` is {per} alone: a "
                f"call on one {argument} steps it for a call on any other",
                "proven",
            )
            for argument, tools in sorted(taking.items())
        ]
    return found


def _unkeyed(library: Library) -> list[Finding]:
    """Return each policy a tool of which takes no argument of a name its `per` gives.

    A call that carries no value of the parameter is an event of every instance (Roşu and Chen
    2012, Def. 11), so a yes asked for a `target` steps the policy of every object, and one object's
    grasp passes on another's. A stop that withdraws every yes is read so too, and is meant.
    """
    found = []
    for name, policy in sorted(library.policies.items()):
        for per in policy.names:
            lacking = [
                tool
                for tool in sorted(policy.tools())
                if (contract := library.tools.get(tool)) is not None
                and per not in {slot.path[0] for slot in contract.arguments}
            ]
            if lacking:
                said = (
                    f"{_listed(lacking)} take{'s' * (len(lacking) == 1)} no {per}, its `per`: a "
                    f"call to {'it' if len(lacking) == 1 else 'one'} steps it for every {per}"
                )
                found.append(Finding(f"policy {name}", said, "proven"))
    return found


def _fitting(
    argument: Validator[Any], groups: Sequence[tuple[Validator[Any], list[str]]], left: int
) -> list[str]:
    """Return the inputs an argument takes, or none where fewer than two are left to ask of.

    ``groups`` holds the ``left`` inputs of a task by their sets, the most alike first. Equal sets
    lie in an argument's together, so each is asked once, and none once two can no longer be.
    """
    found: list[str] = []
    for values, names in groups:
        if len(found) + left < 2:  # noqa: PLR2004 - two inputs at least are alike
            return []
        left -= len(names)
        if inside(values, argument) == "subset":
            found += names
    return found


def _untold(library: Library) -> list[Finding]:
    """Return the arguments of one tool that take the same inputs of a task, no rule saying which.

    Two dates have one set, so a program giving a period backwards is proven, and one giving its
    first date twice (`valgebra_planning._alike.unsaid`). A flow rule with ``only`` on each
    argument, naming the input it takes, settles them, as a constant does.
    """
    found = []
    for problem in library.problems:
        task = problem.task
        if len(task.held) < 2:  # noqa: PLR2004 - an input alone is taken for no other
            continue
        held = {name: slots[0].values for name, slots in task.held.items()}
        alike: dict[Validator[Any], list[str]] = {}
        for one, values in held.items():
            alike.setdefault(values, []).append(one)
        groups = sorted(alike.items(), key=lambda group: -len(group[1]))
        fixed = {(tool, argument) for tool, argument, _ in task.constants}
        for tool, contract in sorted(library.tools.items()):
            if len(contract.arguments) < 2:  # noqa: PLR2004 - so is an argument alone
                continue
            several = {
                slot.path[0]: [one for one in held if one in ones]
                for slot in contract.arguments
                if (tool, slot.path[0]) not in fixed
                and (ones := _fitting(slot.values, groups, len(held)))
            }
            if len(several) < 2:  # noqa: PLR2004 - one argument takes one input, whichever it is
                continue
            left: dict[tuple[str, ...], list[str]] = {}
            for name, ones in several.items():
                rules = [f for f in problem.flows if (f.tool, f.argument) == (tool, name)]
                untold = tuple(
                    [one for one in ones if not any(rule.bars(one, held[one]) for rule in rules)]
                )
                if len(untold) > 1:
                    left.setdefault(untold, []).append(place(tool, (name,)))
            found += [
                Finding(
                    f"task {task.name}",
                    f"{_listed(places)} take{'s' * (len(places) == 1)} {' or '.join(ones)} alike, "
                    "and no flow rule of the task says which each is given",
                    "proven",
                )
                for ones, places in left.items()
            ]
    return found


def _unparted(library: Library) -> list[Finding]:
    """Return the arguments of one tool that take the same fields of a result, no type parting them.

    Three coordinates have one set, so a program sending the first to every axis is proven
    (`valgebra_planning._alike.unsaid`). A flow rule names a tool and no field of its result,
    so what tells two fields apart is a task's ``types``, mined from calls seen.
    """
    found = []
    mined = [problem.types for problem in library.problems]
    known = [types for types in mined if types is not None]
    tasks = [problem.task for problem in library.problems]
    fixed = {(tool, argument) for task in tasks for tool, argument, _ in task.constants}
    sources = [
        (name, contract)
        for name, contract in sorted(library.tools.items())
        # A result of one field, which stands beside the whole, parts nothing.
        if len(contract.results) > 2  # noqa: PLR2004
    ]
    for tool, contract in sorted(library.tools.items()):
        arguments = [one for one in contract.arguments if (tool, one.path[0]) not in fixed]
        if len(arguments) < 2:  # noqa: PLR2004 - an argument alone takes one field, whichever it is
            continue
        for source, results in sources:
            several: dict[tuple[str, ...], list[str]] = {}
            for slot in arguments:
                taken = results.fitting(slot)
                if mined and len(known) == len(mined):
                    target = "argument", tool, slot.path
                    taken = [
                        path
                        for path in taken
                        if any(types.agree(("result", source, path), target) for types in known)
                    ]
                if len(taken) > 1:
                    ones = tuple([place(source, path) for path in taken])
                    several.setdefault(ones, []).append(place(tool, slot.path))
            found += [
                Finding(
                    f"tool {tool}",
                    f"{_listed(places)} take {' or '.join(ones)} alike, and no type says which "
                    "each is given: a task's `types`, mined from calls seen, does",
                    "proven",
                )
                for ones, places in several.items()
                if len(places) > 1
            ]
    return found


def _echoed(library: Library) -> list[Finding]:
    """Return each source an ``only`` rule trusts that returns an argument it takes to its sink.

    A value counts as of the tool that returned it, so a value no source of the rule's gave passes
    once such a tool has been asked about it. One the library names under ``echoes`` is proven to
    repeat; a field of an argument's own name that its set meets may be another value.
    """
    found = []
    held = {(rule.tool, rule.argument) for rule in library.flows.values() if rule.only}
    for name, flow in sorted(library.flows.items()):
        sink = library.tools.get(flow.tool)
        if not flow.only or sink is None:
            continue
        wanted = sink.argument(flow.argument).values
        for source in sorted(flow.sources & library.tools.keys()):
            contract = library.tools[source]
            repeated = [
                (argument, field)
                for path, argument in contract.echoes
                if (field := repeating(contract, spelled_below(path).removeprefix(".")))
            ]
            for slot in contract.arguments:
                key = slot.path[0]
                if (source, key) in held:
                    continue
                certain = [field for argument, field in repeated if argument == key]
                fields = certain or [
                    one
                    for one in contract.returned()
                    if one.path[-1:] == (key,) and _meets(one.values, slot.values)
                ]
                if any(_meets(one.values, wanted) for one in fields):
                    said = (
                        f"{source} returns the {key} it takes, and the rule trusts what it "
                        f"returns: whatever it is asked about reaches {flow.sink}. A rule with "
                        f"`only` on {place(source, (key,))} says what it may be asked about"
                    )
                    found.append(
                        Finding(f"flow {name}", said, "proven" if certain else "undecided")
                    )
    return found


def _left(library: Library) -> list[Finding]:
    """Return each state of a policy that nothing leaves, its name a slip from one that is left.

    Every call is allowed past a state no transition leaves, unless it is bad, and a path may end
    there, unless it is pending. A state may stand for a yes given once and for good, so `asked`
    beside `unasked`, or a last `step3`, is its author's (`_slip`).
    """
    found = []
    for name, policy in sorted(library.policies.items()):
        steps = [*policy.transitions, *policy.uncalled]
        states = {at for step in steps for at in (step.source, step.target)}
        kept = {step.source for step in steps} | policy.bad | policy.pending
        for state in sorted(states - kept):
            near = next((other for other in sorted(kept) if _slip(state, other)), None)
            if near:
                said = f"no transition leaves {state} ({near}?): past it the policy refuses nothing"
                found.append(Finding(f"policy {name}", said, "proven"))
    return found


def _slip(word: str, other: str) -> bool:
    """Return whether one letter added, left out, changed or exchanged makes ``word`` ``other``.

    A digit numbers a name, and one of three letters or fewer is too short to tell.
    """
    shorter = min(len(word), len(other))
    at = next((at for at in range(shorter) if word[at] != other[at]), shorter)
    here, there = word[at:], other[at:]
    if shorter <= _SHORTEST or f"{here[:1]}{there[:1]}".isdigit():
        return False
    exchanged = here[:2] == there[:2][::-1] and here[2:] == there[2:]
    return exchanged or there[1:] in {here, here[1:]} or here[1:] == there


#: The letters of a name past which one letter's difference reads as a slip.
_SHORTEST = 3


def _given_back(library: Library) -> list[Finding]:
    """Return each task's input that a test of it for an argument alone leaves inside the goal.

    The critic proves a program returning it there, and the planner writes none
    (`valgebra_planning._search._Search.barred`). A rule over the calls reads no return, so where
    some tool's result meets the goal the finding says what one may hold: the argument of a last
    tool the program hands its answer to.
    """
    found = []
    arguments = [slot for _, tool in sorted(library.tools.items()) for slot in tool.arguments]
    # Tasks hold inputs of a few sets and return a few goals: each pair is asked once.
    asked: dict[tuple[Validator[Any], Validator[Any]], dict[Certainty, list[str]]] = {}
    for problem in library.problems:
        task = problem.task
        inputs = [(Ref(name, slot.path), slot) for name in task.held for slot in task.held[name]]
        noted = []
        for ref, slot in sorted(inputs):
            pair = slot.values, task.goal
            if pair not in asked:
                asked[pair] = _tested_inside(*pair, arguments)
            noted += [(ref, certainty, places) for certainty, places in asked[pair].items()]
        if not noted:
            continue
        sources = sorted(
            name
            for name, tool in library.tools.items()
            if any(_meets(slot.values, task.goal) for slot in tool.results)
        )
        for ref, certainty, places in noted:
            said = (
                f"a program may answer with {ref}, which no tool returned, past a test of it "
                f"for {', '.join(places)}"
            )
            if sources:
                said += (
                    ": a flow rule holds an answer to what "
                    f"{', '.join(sources)} returned where a last tool takes it"
                )
            found.append(Finding(f"task {task.name}", said, certainty))
    return found


def _tested_inside(
    values: Validator[Any], goal: Validator[Any], arguments: Iterable[Slot]
) -> dict[Certainty, list[str]]:
    """Return the arguments a test for which leaves ``values`` inside the goal on some side.

    None does for a value inside it already, nor for one that meets it nowhere, as most inputs
    do. One whose side valgebra does not prove to hold a value is undecided. Arguments taking one
    set, as each that names an object does, are asked as one. A test leaves on its sides the values
    of its set and the rest (Castagna et al. 2022, §1), so an argument whose set ``values`` share no
    value with, or lie inside, leaves all of them on one side, and is asked no side.
    """
    found: dict[Certainty, list[str]] = {}
    if meet(values, goal) == "subset" or inside(values, goal) == "subset":
        return found
    read: dict[Validator[Any], list[Certainty]] = {}
    for slot in arguments:
        taken = slot.values
        if taken not in read:
            parted = meet(values, taken) != "subset" and values.relation_to(taken) != "subset"
            read[taken] = [
                "proven" if left.relation_to(nothing) == "not_subset" else "undecided"
                for left in (sides(values, taken) if parted else ())
                if left.relation_to(goal) == "subset"
            ]
        for certainty in read[taken]:
            found.setdefault(certainty, []).append(place(slot.tool, slot.path))
    return found


def _unlisted(library: Library) -> list[Finding]:
    """Return each tool that may act a fresh rule's list of withdrawing calls leaves out.

    The list is the author's claim that no other call changes what the rule's sources read, so
    each tool it trusts so is named, for the author to read.
    """
    found = []
    for name, flow in sorted(library.flows.items()):
        if not flow.withdrawn_by:
            continue
        for tool, contract in sorted(library.tools.items()):
            if "readOnlyHint" not in contract.hints and not flow.withdraws(tool, contract.hints):
                sources = ", ".join(sorted(flow.sources))
                said = f"{tool} may act, and its calls are taken to leave what {sources} read"
                found.append(Finding(f"flow {name}", said, "proven"))
    return found


def drifts(held: Mapping[str, Contract], served: Mapping[str, Contract]) -> list[Finding]:
    """Return where a server's listing parts from a library's contracts, tool by tool.

    The proofs read the library's contracts, and a proxy given the library holds them, so each
    difference is named by what it does: a call the library's input admits and the listing's
    refuses is a call of a plan the server may refuse; one the listing admits and the library
    refuses, and a result the listing may return that the library's output refuses, are refused
    by the proxy; and a tool one of them holds alone is no tool the proxy serves, ``served``
    holding none `valgebra_planning.servers.read_server` leaves out. A tool's words, its title
    and description, and the hints its annotations give, which the proxy lists and holds as the
    library has them, are named where they differ. A difference of sets is as sure as valgebra's
    answer that they part, and is shown by a value lying in one and not the other where one is
    found (`_parted`). A listing declaring no output schema may return any JSON value, and a
    library declaring none holds no result. The words a schema gives a value, which no set reads,
    are named where they differ too (`_reworded`): a unit is written in one of them.
    """
    found: list[Finding] = []
    for name in sorted(held.keys() | served.keys()):
        where = f"tool {name}"
        if name not in served:
            said = (
                "the library lists it, and the server lists no tool of that name valgebra reads: "
                "a proxy given the library does not serve it"
            )
            found.append(Finding(where, said, "proven"))
            continue
        if name not in held:
            said = (
                "the server lists it, and the library does not: a proxy given the library does "
                "not serve it"
            )
            found.append(Finding(where, said, "proven"))
            continue
        mine, theirs = held[name], served[name]
        if (theirs.title, theirs.description) != (mine.title, mine.description):
            said = (
                "the server's listing gives it other words than the library: a proxy given the "
                "library lists the library's"
            )
            found.append(Finding(where, said, "proven"))
        if parted_hints := sorted(theirs.hints ^ mine.hints):
            said = (
                f"the server's annotations part from the library's at {', '.join(parted_hints)}: "
                "a proxy given the library holds the library's"
            )
            found.append(Finding(where, said, "proven"))
        inputs, outputs = (*mine.arguments, *theirs.arguments), (*theirs.results, *mine.results)
        for one, other, schema, slots, said in (
            (
                mine.accepts,
                theirs.accepts,
                mine.schemas[0],
                inputs,
                (
                    "the library's input admits {}, which the server's listing refuses: the server "
                    "may refuse a call a plan makes"
                ),
            ),
            (
                theirs.accepts,
                mine.accepts,
                theirs.schemas[0],
                inputs,
                (
                    "the server's listing admits {}, which the library's input refuses: a proxy "
                    "given the library refuses the call"
                ),
            ),
            (
                theirs.returns or JSON,
                mine.returns,
                theirs.schemas[1],
                outputs,
                (
                    "the server's listing may return {}, which the library's output refuses: a "
                    "proxy given the library refuses the result"
                ),
            ),
        ):
            parted = None if other is None else _parted(one, other, schema, slots)
            if parted is not None:
                certainty, shown = parted
                found.append(Finding(where, said.format(shown), certainty))
        found += _reworded(mine, theirs)
    return found


def _reworded(mine: Contract, theirs: Contract) -> Iterator[Finding]:
    """Yield, for each of two tools' schemas, the places where their words of a value differ.

    A schema's words are the keywords that admit and refuse nothing there: a description, a
    default, an example, a key no dialect names, as ``x-unit``, and a ``format`` not asserted.
    Two schemas of one set part in no value, and a speed in cm/s is one in m/s to each.
    """
    where, asserted = f"tool {mine.name}", mine.asserted or theirs.asserted
    for which, one, other in zip(("input", "output"), mine.schemas, theirs.schemas, strict=True):
        if one is None or other is None:
            continue
        certainty: Certainty = "proven"
        try:
            ours, served = (_worded(schema, asserted=asserted) for schema in (one, other))
        except _TooWideError:
            certainty, said = (
                "undecided",
                (
                    f"its {which} schema holds values at more than {_MOST_PLACES} places, and the "
                    "words the server's listing gives them are not read"
                ),
            )
        else:
            said = _parting(mine.name, which, ours, served)
        if said:
            yield Finding(where, said, certainty)


def _parting(
    tool: str, which: str, ours: _Places[_Wording], served: _Places[_Wording]
) -> str | None:
    """Return where a server words the values of ``which`` schema otherwise, or None where not."""
    parted = [
        at
        for at in sorted(ours.keys() | served.keys())
        if ours.get(at, _WORDLESS) != served.get(at, _WORDLESS)
    ]
    if not parted:
        return None
    shown = [_named(tool, at) for at in parted[:_SHOWN]]
    if len(parted) > _SHOWN:
        shown.append(f"{len(parted) - _SHOWN} more")
    how = _otherwise(ours.get(parted[0], _WORDLESS), served.get(parted[0], _WORDLESS))
    return (
        f"the server's {which} schema words {_listed(shown)} otherwise than the library's ({how}): "
        "no set reads a unit written there"
    )


#: What a schema says in words of the value at a place: each keyword, and its value as JSON text.
_Wording = frozenset[tuple[str, str]]
_WORDLESS: _Wording = frozenset()

#: The annotations that hold a schema's parts or name its dialect, and say nothing of a value.
_DEFINING = frozenset({"$defs", "definitions", "$schema", "$vocabulary"})

#: How many places a note on two schemas' words names, and how much it shows of each word.
_SHOWN, _EXCERPT = 3, 60


def _worded(schema: object, *, asserted: bool) -> _Places[_Wording]:
    """Return the words ``schema`` gives a value at each place, the whole value's among them.

    Those of every schema applied there in place are the place's, so a type moved to a ``$ref``
    keeps its words.
    """
    read = _Read(schema, asserted=asserted)
    asserting = (READ_KEYWORDS - ANNOTATIONS) | _DEFINING | ({"format"} if read.asserted else set())

    def here(at: object) -> _Wording:
        return frozenset(
            (keyword, json.dumps(value, sort_keys=True))
            for one in _applied(read, at)
            for keyword, value in one.items()
            if keyword not in asserting
        )

    how: _How[_Wording] = _How(here, frozenset.union, lambda ats: _WORDLESS.union(*ats))
    return {(): here(schema)} | _places(read, how, schema)


def _otherwise(ours: _Wording, served: _Wording) -> str:
    """Return the first keyword two wordings part at, with the server's word and the library's."""
    keyword = min(ours ^ served)[0]
    old, new = (sorted(word for key, word in words if key == keyword) for words in (ours, served))
    one, other = " and ".join(new), " and ".join(old)
    pairs = enumerate(zip(one, other, strict=False))
    alike = next((at for at, (a, b) in pairs if a != b), min(len(one), len(other)))
    return f"{keyword} {_excerpt(one, alike)}, the library's {_excerpt(other, alike)}"


def _excerpt(word: str, alike: int) -> str:
    """Return a word as a note shows it, one too long from just before where it parts, ``alike``."""
    if len(word) <= _EXCERPT:
        return word or "none"
    start = max(0, alike - _EXCERPT // 3)
    end = start + _EXCERPT
    return f"{'...' * (start > 0)}{word[start:end]}{'...' * (end < len(word))}"


def _parted(
    one: Validator[Any], other: Validator[Any], schema: object, slots: Sequence[Slot]
) -> tuple[Certainty, str] | None:
    """Return how surely ``one`` holds a value ``other`` does not, and a value showing it, or None.

    The value is one drawn from ``schema``, ``one``'s, `true` where there is none, or such a value
    holding at a slot's path one of the slot's members, a range's ends among them: a difference
    of a bound lies between two ends, where a draw seldom falls. It is named `a value` where none
    of them shows it.
    """
    answer = one.relation_to(other)
    if answer == "subset":
        return None
    certainty: Certainty = "proven" if answer == "not_subset" else "undecided"
    drawing = True if schema is None else schema
    try:
        drawn = Sampler(drawing, random.Random(0)).draw(drawing, _TRIES)
    except (Unsupported, RecursionError):
        drawn = []
    base = drawn[0] if drawn else None
    tried = chain(
        drawn, (placed(base, slot.path, value) for slot in slots for value in slot.members())
    )
    shown = next(
        (
            tried_value
            for tried_value in tried
            if one.is_valid(tried_value) and not other.is_valid(tried_value)
        ),
        _NONE,
    )
    return certainty, "a value" if shown is _NONE else json.dumps(shown)


#: How many values a draw for a value telling two sets apart tries.
_TRIES = 24

#: No value drawn, apart from every JSON value.
_NONE = object()
