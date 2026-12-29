"""Contracts wider than their author likely means, found over a library's sets.

A plan passes a value to an argument wherever valgebra proves it inside the argument's set, so
a plan means what its contracts let it mean: an argument taking any string takes any string a
program holds. Each finding here names a contract whose set is wider than its keywords suggest,
which `check` reports beside the vacuous specifications:

- an argument a `format` alone types, in its schema or in one it applies, which takes every
  string where the library does not assert `format`;
- an argument with a numeric side no bound closes, which takes a number past any bound the
  author meant, infinity among them where it is a number;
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
- a lapse out of a pending state into one that is not: the obligation the state holds ends with
  the time, and not with the call that meets it, as an object held that no call released;
- a policy naming no `per` two of whose tools take an argument of one name: it is one instance,
  so a call on one value of the argument steps it for a call on any other, as a yes on one
  object admits a grasp of another;
- a task's input outside its goal that a test of it for an argument leaves inside: a goal names
  a set and not where a value came from, so a program answering with the text it was given is
  proven past the test, as one answering with what a tool returned is;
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

import json
import random
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from difflib import get_close_matches
from itertools import chain
from typing import Any

from valgebra_planning._reach import _meets
from valgebra_planning._valgebra import (
    JSON,
    SUPPORTED,
    Compiler,
    Sampler,
    Unsupported,
    Validator,
    closed,
    compile_schema,
    ignored_keywords,
    intersection,
    interval,
    json_key,
    nothing,
    union,
)
from valgebra_planning.contracts import (
    READ_KEYWORDS,
    Contract,
    Slot,
    compiled,
    declared,
    inside,
    meet,
    placed,
    sides,
)
from valgebra_planning.library import Library
from valgebra_planning.policy import Transition
from valgebra_planning.program import Ref, member, place
from valgebra_planning.vacuity import Certainty, Finding, likened, unnamed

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


#: The keywords by which a schema applies another in place, one of which may write a `format`.
_APPLYING = frozenset({"$ref", "allOf", "anyOf", "oneOf"})


def _format_alone(slot: Slot) -> Certainty | None:
    """Return whether ``slot`` takes every string though its schema writes a `format`.

    The schema writes it itself, or applies in place one that does, as a ``$ref`` to a type of its
    own, or an ``anyOf`` with a ``null``, as pydantic writes an optional address. A branch beside
    that one may take every string as its author means, so there the slot is noted where the same
    schema, read with ``format`` as an assertion, is not proven to take them all.
    """
    schema = slot.schema if isinstance(slot.schema, dict) else {}
    if slot.asserted or not ("format" in schema or _APPLYING & schema.keys()):
        return None
    certainty = _certainty(_STRINGS.relation_to(slot.values))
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


def _open_strings(contract: Contract) -> _Texts:
    """Return what each place in a contract's result may hold that no contract bounds (`_texts`)."""
    return _said(contract)[0]


def _said(contract: Contract) -> tuple[_Texts, _Words]:
    """Return what a contract's schemas say of its result's texts and of their own keywords.

    They are read once, and what is found kept with the contract: a schema does not change, and
    the findings of a library are read again as each command asks them. The keywords are the ones
    each schema's draft ignores, as valgebra-jsonschema's `ignored_keywords` lists them of the
    schema its author wrote.
    """
    kept = _SAID.get(id(contract))
    if kept is not None and kept[0] is contract:
        return kept[1]
    words = [
        word
        for which in ("input", "output")
        for word in _words(f"the {which} schema's", contract.listing.get(f"{which}Schema"))
    ]
    if len(_SAID) >= _KEPT_CONTRACTS:
        _SAID.clear()
    _SAID[id(contract)] = contract, (_texts(contract), words)
    return _SAID[id(contract)][1]


def _words(whose: str, schema: object) -> _Words:
    """Return each keyword the draft of ``schema`` ignores, and its location there.

    A note names the keyword as ``whose``: a tool's input schema's, or a rule's by "its". A
    ``format`` is an annotation where a library asserts none, and is listed only where a ``$ref``
    beside it hides it from one that does: up to draft 7 the target stands for the whole object,
    and the keywords beside the ``$ref`` are ignored (Baazizi et al. 2027, §4.2).

    An `additionalItems` beside no `items`, or beside one that is no array, is ignored as well
    (Baazizi et al. 2027, §4.2.1). The second is left out: `items` holds every item an array
    there has, so none is left that the keyword would hold.
    """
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
_SAID: dict[int, tuple[Contract, tuple[_Texts, _Words]]] = {}
_KEPT_CONTRACTS = 256


def _texts(contract: Contract) -> _Texts:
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
    """
    whole = next((slot for slot in contract.results if not slot.path), None)
    if whole is None:
        return {}
    compiled = {id(s.schema): s.values for s in contract.results if s.root is whole.root}
    read = _Read(whole, compiled)
    found: _Texts = {}
    for path, (values, schemas) in _places(read, whole.schema, frozenset()).items():
        if (certainty := _certainty(_STRINGS.relation_to(values))) is not None:
            found[path] = "any string", certainty
        elif (around := _around(whole.root, values, schemas)) is not None:
            found[path] = around
    return found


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
    for drawn in _strings(root, values, schemas):
        found = _beside(values, drawn)
        if found is not None:
            return found
    return None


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


def _strings(root: object, values: Validator[Any], schemas: tuple[object, ...]) -> Iterator[str]:
    """Yield a string of the place's set drawn from each of its schemas that yields one.

    Each is drawn from as met with the strings, the first draw of a stream seeded alike for
    every place, so a schema of strings and others yields a string where its sampler reaches
    one, and a place's strings are a function of its schemas. One whose ``type`` names no string
    holds none, and is not drawn from.
    """
    for schema in schemas:
        kinds = schema.get("type") if isinstance(schema, dict) else None
        # A `type` is a kind's name or a list of them, and no name holds `string` but its own.
        if kinds is not None and "string" not in kinds:
            continue
        try:
            drawn = Sampler(root, random.Random(0)).draw({"allOf": [schema, _STRING]}, 1)
        except (Unsupported, RecursionError):
            continue
        if drawn and values.is_valid(drawn[0]):
            yield drawn[0]


#: The schema of the strings, met with a place's own to draw a string of it.
_STRING = {"type": "string"}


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


#: The set of each place a value may sit, by its path, each step written as `_named` reads it,
#: and the schemas that put a value there, which a draw for a string of it reads.
_Places = dict[tuple[str, ...], tuple[Validator[Any], tuple[object, ...]]]


@dataclass(slots=True)
class _Read:
    """A schema document as its places are read, and the sets its slots compiled already.

    ``whole`` is a slot read against the document, and ``compiled`` holds the set of each slot
    of it by its subschema's identity.
    """

    whole: Slot
    compiled: Mapping[int, Validator[Any]] = field(default_factory=dict)
    #: What compiles a place no slot compiled, made at the first.
    compiler: Compiler | None = None

    def set_of(self, schema: object) -> Validator[Any]:
        """Return the set ``schema`` compiles to; raises `Unsupported` where it does not."""
        known = self.compiled.get(id(schema)) if isinstance(schema, dict) else None
        if known is not None:
            return known
        return self.compiling().compile(schema)

    def compiling(self) -> Compiler:
        """Return what compiles and resolves the result's places, made at the first."""
        if self.compiler is None:
            self.compiler = Compiler(self.whole.root, assert_format=self.whole.asserted)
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


def _places(read: _Read, schema: object, followed: frozenset[int]) -> _Places:
    """Return each place below ``schema`` a value may sit, its set and the schemas putting it there.

    A reference is followed once to each target: one string names two targets under two bases,
    so the target, not the string, is what the walk has followed.
    """
    if not isinstance(schema, dict) or _PLACING.isdisjoint(schema):
        return {}
    found = _own(read, schema, followed)
    reference = schema.get("$ref")
    if isinstance(reference, str):
        target = read.target(reference, schema)
        if target is not None and id(target) not in followed:
            _meet(found, _places(read, target, followed | {id(target)}))
    for branch in schema.get("allOf") or []:
        _meet(found, _places(read, branch, followed))
    for key in ("anyOf", "oneOf"):
        if key in schema:
            _meet(found, _either([_places(read, branch, followed) for branch in schema[key]]))
    return found


def _own(read: _Read, schema: dict[str, Any], followed: frozenset[int]) -> _Places:
    """Return the places a schema's own keywords put a value, and the places below each."""
    subs: list[tuple[str, object]] = [
        *((member(name), sub) for name, sub in (schema.get("properties") or {}).items()),
        *((_ANY_KEY, sub) for sub in (schema.get("patternProperties") or {}).values()),
        *((_ANY_ITEM, sub) for sub in schema.get("prefixItems") or []),
    ]
    for step, key in ((_ANY_KEY, "additionalProperties"), (_ANY_ITEM, "items")):
        if isinstance(schema.get(key), dict):
            subs.append((step, schema[key]))
    places: list[_Places] = []
    for step, sub in subs:
        try:
            here = read.set_of(sub)
        except Unsupported:
            continue
        below = _places(read, sub, followed)
        places.append({(step,): (here, (sub,))} | {(step, *path): at for path, at in below.items()})
    # Two subschemas naming one place apart, as two patterns, are two keys' sets: either holds.
    return _either(places)


def _meet(found: _Places, places: _Places) -> None:
    """Meet each place's set with the one ``places`` gives it: both constrain one value."""
    for path, (values, schemas) in places.items():
        if path in found:
            held, written = found[path]
            found[path] = intersection(held, values), (*written, *schemas)
        else:
            found[path] = values, schemas


def _either(branches: list[_Places]) -> _Places:
    """Return each place's set as the union of the sets the branches give it: either holds."""
    joined: dict[tuple[str, ...], list[tuple[Validator[Any], tuple[object, ...]]]] = {}
    for places in branches:
        for path, at in places.items():
            joined.setdefault(path, []).append(at)
    return {
        path: (
            ats[0][0] if len(ats) == 1 else union(*(values for values, _ in ats)),
            tuple(schema for _, schemas in ats for schema in schemas),
        )
        for path, ats in joined.items()
    }


#: What a schema says of one side of the numbers it admits, each past the one before it where a
#: value may meet either of two: a bound closes the side, or no number is admitted; no bound
#: closes it, and no ``type`` names a number; and none closes it for a number a ``type`` names.
_SHUT, _UNNAMED, _OPEN = range(3)

#: The lower and the upper side of the numbers a schema admits, by the schema's identity.
_Sides = dict[int, tuple[int, int]]

#: The keywords applying a schema in place that a range is read through, and those naming the
#: schema they stand in: none of either bounds a number.
_THROUGH = _NAMES | {"$ref", "allOf", "anyOf"}


def _open_sides(arguments: Sequence[Slot]) -> Iterator[tuple[Slot, list[str]]]:
    """Yield each of a tool's arguments with the sides of its numbers that no bound closes.

    The arguments are read against one document, so what one reads of a schema serves the others.
    """
    if not arguments:
        return
    read = _Read(arguments[0])
    known: _Sides = {}
    for slot in arguments:
        low, high = _sides(read, slot.schema, known)
        yield slot, [side for side, said in (("lower", low), ("upper", high)) if said == _OPEN]


def _sides(read: _Read, schema: object, known: _Sides) -> tuple[int, int]:
    """Return what ``schema`` says of the lower and of the upper side of the numbers it admits.

    A value meets the schema's own keywords (`_own_sides`), what its ``$ref`` names, resolved as
    the companion resolves it, and each branch of its ``allOf``, so one bound among them closes a
    side; and it meets some branch of its ``anyOf``, so a side is as open as the most open branch
    leaves it (JSON Schema 2020-12 Core, §8.2.3.1, §10.2.1.1, §10.2.1.2). A side open in two
    schemas is open in their meet: past the last bound each holds every multiple of its step.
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
    low, high = _own_sides(schema)
    met = [_sides(read, branch, known) for branch in schema.get("allOf", ())]
    if "$ref" in schema:
        met.append(_sides(read, read.target(schema["$ref"], schema), known))
    if "anyOf" in schema:
        branches = [_sides(read, branch, known) for branch in schema["anyOf"]]
        met.append((max(low for low, _ in branches), max(high for _, high in branches)))
    for lower, upper in met:
        # Shut where either shuts the side, and otherwise what the one that says more says.
        low, high = low and lower and max(low, lower), high and upper and max(high, upper)
    known[id(schema)] = low, high
    return low, high


def _own_sides(schema: dict[str, Any]) -> tuple[int, int]:
    """Return what the keywords ``schema`` asserts itself say of the sides, `_THROUGH` aside.

    They are read as the companion's `interval` reads a range once each keyword outside its
    vocabularies is dropped, an annotation (`READ_KEYWORDS`); a ``type`` list by its numbers, since
    a bound holds of numbers alone (JSON Schema 2020-12 Validation, §6.1.1, §6.2); and one with
    no ``type`` as of a number. Any other keyword beside them shuts both sides, as an ``enum``
    does and as a ``oneOf`` may: branches open on one side may close it, a value past both
    meeting two. So does a ``$dynamicRef``, whose target the schemas applied before it choose.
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


def _gate(slot: Slot) -> bool:
    """Return whether ``slot`` takes one JSON value, or booleans alone."""
    listed = slot.listed()
    if not listed:
        return False
    return len({json_key(value) for value in listed}) == 1 or all(
        isinstance(value, bool) for value in listed
    )


def _gate_only(
    contract: Contract, tools: dict[str, Contract], goals: list[Validator[Any]]
) -> Certainty | None:
    """Return whether every argument a destructive tool's results meet is a gate, and no goal."""
    if "destructiveHint" not in contract.hints or not contract.results:
        return None
    met, undecided = [], False
    for result in contract.results:
        for other in goals:
            answer = meet(result.values, other)
            if answer == "not_subset":
                return None
            undecided |= answer == "undecided"
        for tool in tools.values():
            for argument in tool.arguments:
                answer = meet(result.values, argument.values)
                undecided |= answer == "undecided"
                if answer == "not_subset":
                    met.append(argument)
    if not met or not all(_gate(argument) for argument in met):
        return None
    return "undecided" if undecided else "proven"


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
    targets = [
        (place(slot.tool, slot.path), slot.values)
        for tool in tools.values()
        for slot in tool.arguments
    ] + [(f"the goal of {p.task.name}", p.task.goal) for p in library.problems]
    found: list[Finding] = []
    for name, contract in sorted(tools.items()):
        where = f"tool {name}"
        for slot, open_sides in _open_sides(contract.arguments):
            certainty = _format_alone(slot)
            if certainty is not None:
                found.append(
                    Finding(
                        where,
                        f"{place(slot.tool, slot.path)} takes every string: its `format` is "
                        "read as an annotation",
                        certainty,
                    )
                )
            found += [
                Finding(where, f"{place(slot.tool, slot.path)} has no {side} bound", "proven")
                for side in open_sides
            ]
        if contract.arguments:
            found += [
                Finding(
                    where,
                    f"the input schema's `const` at {at} has no `type` beside it",
                    "proven",
                )
                for at in _untyped_consts(contract.arguments[0].root)
            ]
        found += _ignored(where, _said(contract)[1], asserted=contract.asserted)
        found += [
            Finding(
                where,
                f"its result meets {target} only through keys its output schema does not declare",
                certainty,
            )
            for target, certainty in _undeclared_only(contract, targets)
        ]
        found += [
            Finding(
                where, f"{_named(name, path)} may return {what}: an agent reads it unbounded", c
            )
            for path, (what, c) in sorted(_open_strings(contract).items())
        ]
        gate = _gate_only(contract, tools, goals)
        if gate is not None:
            found.append(
                Finding(
                    where,
                    "it is destructive, and its results meet only arguments taking one value or"
                    " a boolean, and no goal: a plan calls it only to fill a gate",
                    gate,
                )
            )
    for held in library.written():
        # A misspelled bound leaves a goal, a guard or a set holding what its author refuses.
        if words := _words("its", held.schema):
            found += _ignored(held.where, words, asserted=library.asserted, under=held.at)
    return (
        found
        + _misread(library)
        + _unlisted(library)
        + _discharged(library)
        + _unsliced(library)
        + _undeclared_guards(library)
        + _given_back(library)
    )


def _misread(library: Library) -> list[Finding]:
    """Return each set a library writes beside its tools reading a property no schema of them lists.

    A record lacking a key meets a `properties` naming it (JSON Schema 2020-12 Core, §10.3.2.1),
    so `distnce_m` capped caps no distance, and none meets a `required` naming it. A guard of a
    policy is read against its own tool (`_undeclared_guards`), and a task's inputs name their own
    keys. Where a tool declares no result, its results may hold the key, and it is noted only
    beside one a schema lists that it resembles.
    """
    known, read = frozenset[str](), []
    for held in library.written():
        if held.path[:1] == ("inputs",):
            known |= declared(held.schema)
        elif held.path[:1] != ("transitions",):
            read.append((held, declared(held.schema)))
    for contract in library.tools.values():
        known |= declared(contract.listing.get("inputSchema"), contract.listing.get("outputSchema"))
    listed = all(contract.returns is not None for contract in library.tools.values())
    found = []
    for held, names in read:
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


def _undeclared_guards(library: Library) -> list[Finding]:
    """Return each guard of a policy on a record read as declared that only undeclared keys part."""
    return [
        finding
        for name, policy in sorted(library.policies.items())
        for at, transition in enumerate(policy.transitions)
        if (contract := library.tools.get(transition.tool)) is not None
        for finding in _guard_notes(
            f"policy {name}, transition {at} ({transition.source} -> {transition.target})",
            transition,
            contract,
        )
    ]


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
    """Return each lapse that leaves a pending state for one that is not.

    A pending state is an obligation a path may not end in, met by the call that leaves it; a
    lapse leaves it with no call, so the run ends with the obligation unmet and nothing open.
    """
    return [
        Finding(
            f"policy {name}",
            f"the lapse out of the pending {lapse.source} into {lapse.target} ends an obligation"
            f" after {lapse.seconds:g} s, with no call that meets it",
            "proven",
        )
        for name, policy in sorted(library.policies.items())
        for lapse in policy.lapses
        if lapse.source in policy.pending and lapse.target not in policy.pending
    ]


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
                named = f"{', '.join(tools[:-1])} and {tools[-1]}"
                said = (
                    f"{named} take {argument}, and it names no `per`: a call on one {argument}"
                    " steps it for a call on any other"
                )
                found.append(Finding(f"policy {name}", said, "proven"))
    return found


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
    library declaring none holds no result.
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
    return found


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
