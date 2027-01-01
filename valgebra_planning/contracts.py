"""A tool's contract read as slots, and a task read as inputs and a goal.

An agent fills each argument of a call from a value it holds, so a tool is read as its argument
slots, one per name its input schema lists, and its result slots, one per field its output
schema guarantees. Each slot is a set valgebra decides over, compiled by valgebra-jsonschema
against the tool's own schema as root. To list the slots, the walk here reads six keywords
itself: ``properties``, ``required``, ``items`` and ``prefixItems`` of every object holding of
every value, which are the schema and what its ``allOf`` and its ``$ref`` apply in place, each
reference resolved against the base URI of the object holding it. What a keyword means is the
companion's, so a slot a reading yields is kept only where valgebra proves the whole schema's
set inside it.
"""

from __future__ import annotations

import functools
import json
import keyword
import math
import random
import sys
import unicodedata
from collections import deque
from collections.abc import (
    Collection,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, NamedTuple, TypeAlias

from annotated_types import Ge, Le

from valgebra_planning._valgebra import (
    ANNOTATIONS,
    JSON,
    OBJECT,
    REFUSED,
    SUPPORTED,
    Compiler,
    Sampler,
    Tool,
    Unsupported,
    ValidationError,
    Validator,
    anything,
    closed,
    compile_schema,
    compile_with_fallbacks,
    complement,
    finite,
    intersection,
    interval,
    json_key,
    nothing,
    older,
    read_tool,
    recursive,
    union,
    upgrade,
)
from valgebra_planning.program import LANGUAGE, SETS, alias, member, place, spelled

__all__ = [
    "Contract",
    "Failure",
    "Opening",
    "Postcondition",
    "Slot",
    "Task",
    "failed",
    "failures",
    "read_contract",
    "read_postcondition",
    "read_sets",
    "read_task",
]

#: How deep a result field is read for the fields it guarantees in turn. A value three
#: objects down is still one an agent can pass on by its path.
RESULT_DEPTH = 3

#: Values at the edges of common bounds, tried in a set before any draw.
EDGES: tuple[Any, ...] = (
    None,
    True,
    False,
    0,
    1,
    -1,
    2,
    100,
    1000,
    0.5,
    -0.5,
    1.5,
    float("inf"),
    "",
    "a",
    "0",
    [],
    [None],
    {},
)

#: How many ends a closed range has.
_ENDS = 2

#: Tests of a result as `Contract.carries` keeps them: each path, with its members' JSON text.
_Kept = tuple[tuple[tuple[str, ...], str], ...]

#: No value is known.
_UNKNOWN: Any = object()

#: How many pairs of sets keep whether they share a value (`meet`) or one lies in the other
#: (`inside`), how many sets whether they hold one (`emptiness`), and how many tests keep the sets
#: they leave (`sides`), each entry holding its own.
_PAIRS = 1024
_TESTS = 256

#: Root keywords an input schema may carry and still constrain each argument on its own,
#: so that every argument proven inside its slot makes the whole record a member.
_PLAIN = frozenset({"type", "properties", "required", "additionalProperties"}) | ANNOTATIONS

#: Keywords that name or hold subschemas without asserting anything about the instance.
_HOLDERS = frozenset({"$defs", "definitions", "$id", "$anchor"})

#: Every keyword the companion reads, by a handler or as asserting nothing. Any other is outside
#: its vocabularies, an annotation where no `Keyword` registers it (JSON Schema 2020-12 Core,
#: §4.3.1, §6.5), and a library registers none.
READ_KEYWORDS = SUPPORTED | ANNOTATIONS | REFUSED


@dataclass(frozen=True, slots=True)
class Slot:
    """One value a tool takes or returns, or a set a library names: its place, and its set.

    ``path`` is the argument's name for an argument, and the field names leading to it for a
    result, the empty path being the whole result. The pair of ``tool`` and ``path`` names the
    slot, and no text joined from them does: MCP allows a tool's name a dot, so the argument
    ``c`` of ``a.b`` and the argument ``b.c`` of ``a`` are two slots one dotted text would spell
    alike. A message writes the pair as a program does (`valgebra_planning.program.place`).
    ``schema`` is a subschema as written whose set holds ``values``, which a sampler draws
    members from against ``root``, the document it sits in. ``values`` is the set the schema
    compiles to, or, for an argument or an input a root names through more than the plain
    keywords, the set valgebra-jsonschema's `Compiler.properties` reads at the name, which may
    be narrower (`_names`).
    """

    tool: str
    path: tuple[str, ...]
    schema: object
    values: Validator[Any]
    required: bool
    root: object
    #: Whether ``format`` in the schema is read as an assertion, as the library asks: every set
    #: read from the slot's schema later is read alike, so a proof and a run hold one set.
    asserted: bool = False
    #: The slot of each declared field read below this one, kept from its first reading, as a
    #: slot never changes: the schema's properties bound how many (`Slot.below`).
    _below: Mapping[str, Slot] = field(default_factory=dict, init=False, repr=False, compare=False)
    #: The slots of an item of the array the slot holds, kept from their first reading in a
    #: tuple of one (`Slot.elements`).
    _elements: tuple[tuple[Slot, ...], ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    #: What `listed`, `members`, `alternatives`, `counted` and `declared` found, each in a tuple of
    #: one, kept from its first call.
    _listed: tuple[Sequence[Any] | None, ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    _members: tuple[Sequence[Any], ...] = field(default=(), init=False, repr=False, compare=False)
    _alternatives: tuple[tuple[Sequence[Any], bool], ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    _counted: tuple[Sequence[Any] | None, ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    _declared: tuple[Sequence[str], ...] = field(default=(), init=False, repr=False, compare=False)
    #: The seed and the count `stream` last drew with, the values, and the stream's state after.
    _stream: tuple[Any, ...] = field(default=(), init=False, repr=False, compare=False)

    def listed(self) -> Sequence[Any] | None:
        """Return every JSON value the slot's schema lists that its set holds, None for no list.

        The schema's set may hold more than ``values``, so a value it lists is kept only where
        the set holds it.
        """
        if not self._listed:
            found = finite(self.schema, self.root)
            kept = found if found is None else tuple(filter(self.values.is_valid, found))
            object.__setattr__(self, "_listed", (kept,))
        return self._listed[0]

    def alternatives(self) -> tuple[Sequence[Any], bool]:
        """Return the members the slot's schema lists, and whether it admits no other value.

        They are read where `listed` reads none too: through a `$ref`, as the schema of a class of
        members is written, and in each alternative that lists some, as an identifier beside a
        ``null`` does. A value is kept only where the slot's set holds it.
        """
        if not self._alternatives:
            found, every = _alternatives(Compiler(self.root), self.schema)
            # Two branches may list one value, kept once by its JSON text, which tells 1 from true.
            kept = {json.dumps(value): value for value in filter(self.values.is_valid, found)}
            object.__setattr__(self, "_alternatives", ((tuple(kept.values()), every),))
        return self._alternatives[0]

    def counted(self) -> Sequence[Any] | None:
        """Return every JSON value of the slot where its schema bounds its integers (`counted`)."""
        if not self._counted:
            object.__setattr__(self, "_counted", (counted(self.schema, self.root),))
        return self._counted[0]

    def members(self) -> Sequence[Any]:
        """Return some of the slot's values, the ones its schema names before one drawn from it.

        What to try is read off the schema's spelling alone: a value stands for nothing until the
        set holds it.
        """
        if not self._members:
            found = tuple(filter(self.values.is_valid, _tries(self.schema)))
            if not found:
                found = tuple(filter(self.values.is_valid, self._drawn()))
            object.__setattr__(self, "_members", (found,))
        return self._members[0]

    def stream(self, seed: int, tries: int) -> tuple[Sequence[Any], Any]:
        """Return the values drawn first from a seed's stream, and the stream's state after them.

        Each verification of a contract draws them, so a slot keeps those of one seed, and a slot
        a walk builds afresh for a field reads them kept by its schema (`drawn`). A caller reads
        the values and changes none.
        """
        kept = self._stream
        if kept[:2] != (seed, tries):
            try:
                found, state = seeded(self.root, self.schema, seed, tries)
            except (Unsupported, RecursionError):
                rng = random.Random(seed)
                found, state = [], rng.getstate()
            kept = (seed, tries, tuple(found), state)
            object.__setattr__(self, "_stream", kept)
        return kept[2], kept[3]

    def _drawn(self) -> Sequence[Any]:
        try:
            return first_drawn(self.root, self.schema, 0, 1)
        except (Unsupported, RecursionError):
            return ()

    def declared(self) -> Sequence[str]:
        """Return the keys the slot's schema declares, as `below` reads them."""
        if not self._declared:
            compiler = Compiler(self.root, assert_format=self.asserted)
            found = tuple(sorted(_fields(_objects(compiler, self.schema))[0]))
            object.__setattr__(self, "_declared", (found,))
        return self._declared[0]

    def below(self, key: str) -> Slot:
        """Return the slot of the field ``key``, as `field_slot` reads it, a declared one kept."""
        if (kept := self._below.get(key)) is not None:
            return kept
        compiler = Compiler(self.root, assert_format=self.asserted)
        declared, _ = _fields(_objects(compiler, self.schema))
        schema = declared.get(key, True)
        slot = Slot(
            self.tool,
            (*self.path, key),
            schema,
            compiled(compiler, schema),
            required=True,
            root=self.root,
            asserted=self.asserted,
        )
        if key in declared:
            object.__setattr__(self, "_below", {**self._below, key: slot})
        return slot

    def elements(self) -> tuple[Slot, ...]:
        """Return the slots of an item of the array the slot holds, as `item_slots` reads them.

        They are kept from their first reading, as a slot never changes, so a schema met from
        several declarations is one object on every reading, as a draw kept by it needs.
        """
        if not self._elements:
            compiler = Compiler(self.root, assert_format=self.asserted)
            nodes = _objects(compiler, self.schema)
            items = [node["items"] for node in nodes if isinstance(node.get("items"), (dict, bool))]
            found: tuple[Slot, ...] = ()
            if items and not any("prefixItems" in node for node in nodes):
                found = tuple(_result_slots(self.tool, compiler, _meet(items), (*self.path, ITEM)))
            object.__setattr__(self, "_elements", (found,))
        return self._elements[0]


class Opening(NamedTuple):
    """A test of a value a tool's result holds, and the fields the side it is met on opens.

    A key test asks whether the object ``record`` carries a key, and opens the key's field first.
    A test of ``members`` asks whether the value ``record`` holds is one of them, the values its
    schema lists that are no object: valgebra proves every other value of it an object, so past
    the test the value lies in ``narrowed``, and the test opens each field every such value
    carries.
    """

    record: Slot
    opened: tuple[Slot, ...]
    members: tuple[Any, ...] = ()
    narrowed: Slot | None = None

    @property
    def path(self) -> tuple[str, ...]:
        """Return the path the test reads: the key's field, or the value tested on members."""
        return self.record.path if self.members else self.opened[0].path


#: The step of a path that stands for each item of an array.
ITEM = "[]"
_ARRAY = compile_schema({"type": "array"})
#: Every JSON object: a key is met in a record alone.
RECORDS: Validator[Any] = compile_schema({"type": "object"})

#: Every value a result may be where its contract declares no output set.
ANY_JSON = Validator(JSON)


@dataclass(frozen=True, slots=True)
class Contract:
    """A tool's slots, with its whole input set and whether its arguments are independent.

    ``plain`` holds when the input schema constrains each argument on its own: each one
    proven inside its slot, with the required ones present, makes the record a member.
    Otherwise a call is accepted only once the record itself is proven inside ``accepts``.
    """

    name: str
    arguments: tuple[Slot, ...]
    results: tuple[Slot, ...]
    accepts: Validator[Any]
    returns: Validator[Any] | None
    plain: bool
    #: Whether calling twice acts as calling once: the tool's annotations say it is
    #: read-only or idempotent. A hint the server gives; a retry trusts it.
    idempotent: bool = False
    #: Every annotation hint the tool gives, MCP's defaults where it sets none: a tool setting
    #: none is destructive and open-world.
    hints: frozenset[str] = frozenset()
    #: Whether the server's annotations are trusted, waiving the assumption a retry makes.
    trusted: bool = False
    #: Whether the output schema was shaped from observed results, the server declaring none:
    #: an assumption every link and binding resting on it names.
    inferred: bool = False
    #: The output set the server declares, where the whole result is read closed: ``returns``
    #: then holds the narrower set, an assumption every link and binding resting on a result
    #: names. None where the result is read as declared.
    declared: Validator[Any] | None = None
    #: Whether the tool refuses some arguments its contract admits, as a library names it under
    #: ``"refuses"``: an outcome the schemas do not state, so an error of it is read as one
    #: whatever ``errors`` says, and it is never retried, the same arguments refused again.
    refuses: bool = False
    #: The input schema ``accepts`` is compiled from and the output schema ``returns`` is, as
    #: read, an older draft upgraded and a result read closed closed, None where there is no
    #: output schema: the documents a refusal reads the keyword a failure breaks from.
    schemas: tuple[object, object] = (True, None)
    #: Whether ``format`` is read as an assertion in both.
    asserted: bool = False
    #: What the tool's listing says of it in words: its ``description``, and its ``title`` or
    #: its annotations' title, empty where it gives none. No set reads them; a stub shows them.
    description: str = ""
    title: str = ""
    #: The entry of a server's tool list the contract is read from, its schemas as their author
    #: wrote them: an older draft's holds each keyword that draft ignores, which ``schemas`` lost.
    listing: Mapping[str, Any] = field(default_factory=dict)
    #: The fields of the result the tool mints, as a library names them under ``"mints"``: no two
    #: calls return one value there, a handle's identity no schema states. An assumption each
    #: link resting on it names (`minting`), and a run refuses a value returned twice.
    mints: tuple[tuple[str, ...], ...] = ()
    #: The argument naming the operation a call asks for, as a library names it under
    #: ``"idempotencyKeys"``: the server acts once for each value of it, whatever number of times
    #: the call is sent. Empty where none is named. An assumption each retry of the tool names.
    idempotency_key: str = ""
    #: Each field of the result that repeats an argument of the call, its path and the argument, as
    #: a library names them under ``"echoes"`` (`echoing`): a run refuses a result about another.
    #: A step `ITEM` of a path stands for each item of an array.
    echoes: tuple[tuple[tuple[str, ...], str], ...] = ()
    #: What `shown`, `optional` and `returned` found, each in a tuple of one, kept from its first
    #: call: a contract never changes.
    _shown: tuple[Any, ...] = field(default=(), init=False, repr=False, compare=False)
    _optional: tuple[Sequence[Opening], ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    _returned: tuple[Sequence[Slot], ...] = field(default=(), init=False, repr=False, compare=False)
    #: What `empty` found, in a tuple of one, kept from its first call.
    _empty: tuple[bool, ...] = field(default=(), init=False, repr=False, compare=False)
    #: What `names` found, in a tuple of one, kept from its first call.
    _names: tuple[frozenset[str], ...] = field(default=(), init=False, repr=False, compare=False)
    #: The argument slots by name, in a tuple of one, kept from the first `argument` asks for.
    _arguments: tuple[Mapping[str, Slot], ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    #: The fields of the result that lie in each set `fitting` was asked of.
    _fitting: dict[Validator[Any], tuple[tuple[str, ...], ...]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: What `defaults` found, in a tuple of one, kept from its first call.
    _defaults: tuple[Mapping[str, str], ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    #: What `formats` found, in a tuple of one, kept from its first call.
    _formats: tuple[Mapping[str, Validator[Any]], ...] = field(
        default=(), init=False, repr=False, compare=False
    )
    #: What a verification found of the result, by all it read of it (`valgebra_planning.verify`):
    #: the programs written over a library ask the same of a tool's result.
    kept: dict[Hashable, Any] = field(default_factory=dict, init=False, repr=False, compare=False)
    #: The compilers of the input schema, and of the output schema, that no refusal is asking.
    _locators: tuple[list[_Locator], list[_Locator]] = field(
        default_factory=lambda: ([], []), init=False, repr=False, compare=False
    )
    #: Whether a value may pass every test at some paths and fail others (`carries`), by the tests
    #: passed and the tests failed.
    _carries: dict[tuple[_Kept, _Kept], bool] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: Whether the absence of keys shows a field (`absence`), by the record's path, the keys and
    #: the field's path.
    _absence: dict[tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]], bool] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def formats(self) -> Mapping[str, Validator[Any]]:
        """Return the set with every ``format`` asserted of each argument one narrows, by its name.

        There is none where the contract reads its formats so already, or writes none.
        """
        if not self._formats:
            found = {
                slot.path[0]: values
                for slot in self.arguments
                if (values := formatted(slot)) is not None
                and inside(slot.values, values) != "subset"
            }
            object.__setattr__(self, "_formats", (found,))
        return self._formats[0]

    def argument(self, name: str) -> Slot:
        """Return the argument slot called ``name``, or raise `KeyError`."""
        if not self._arguments:
            named = {slot.path[0]: slot for slot in self.arguments}
            object.__setattr__(self, "_arguments", (named,))
        return self._arguments[0][name]

    def result(self, *path: str) -> Slot:
        """Return the result slot at ``path``, or raise `KeyError`."""
        for slot in self.results:
            if slot.path == path:
                return slot
        raise KeyError(".".join(path))

    def returned_again(
        self, value: object, met: set[tuple[str, tuple[str, ...], object]]
    ) -> str | None:
        """Return where the tool mints a field and ``value`` holds one it returned before, or None.

        ``met`` holds the JSON text of each value a call returned at such a field, by its tool and
        path, and takes what ``value`` holds there: two calls minting one value show the library's
        claim false (`minting`), as a test does a contract its client is proven on (Uppar et al.
        2026, §1).
        """
        again = None
        for path in self.mints:
            held = _held(value, path)
            if held is _UNKNOWN:
                continue
            one = (self.name, path, json_key(held))
            if one in met and again is None:
                again = (
                    f"{self.name} returned again a value it returned at {place(self.name, path)}"
                )
            met.add(one)
        return again

    def about_another(self, value: object, arguments: Mapping[str, object]) -> str | None:
        """Return where ``value`` repeats another value than the call's own argument, or None.

        The field's set is the argument's one value (Jhala and Vazou 2020, §3.3.2): the two are one
        where they are one JSON value, 3 and 3.0 among them. A field of an array's items is the
        argument in each of them, as an element's type may name the arguments (Jhala and Vazou 2020,
        §7.1.1). Where the argument is an array, the items hold its members between them, one set
        (Jhala and Vazou 2020, §7.1.3). An argument the call leaves out is compared with nothing,
        nor is a field a result outside its set lacks. The text names no value.
        """
        for path, argument in self.echoes:
            held = _held(value, path)
            if argument not in arguments:
                continue
            if held is not _UNKNOWN:
                asked = arguments[argument]
                # A string is no other JSON value, so its text is not written to compare it.
                if type(held) is str:
                    if held == asked:
                        continue
                elif json_key(held) == json_key(asked):
                    continue
                said = _ANOTHER
            else:
                said = _unrepeated(_each(value, path), arguments[argument])
                if said is None:
                    continue
            other, which = said
            return (
                f"{self.name} answered about {other} {argument}: {alias(self.name)}"
                f"{spelled_below(path)} {which} it was called with"
            )
        return None

    def fitting(self, argument: Slot) -> tuple[tuple[str, ...], ...]:
        """Return the path of each field of the result that ``argument`` takes, asked once of each.

        A library's arguments are few sets, and a critique asks the same of them at each program.
        A field of one JSON type lies in an argument of another only where it holds no value, and
        is then none to pass. A member of a field that the argument refuses tells that it does not
        lie there either, and a verification drew the members of most already (`Slot.members`):
        valgebra, which builds the automata of two patterns to refute one in the other, is asked of
        the rest.
        """
        found = self._fitting.get(argument.values)
        if found is None:
            wanted, kind = argument.values, _kind(argument)
            found = self._fitting[wanted] = tuple(
                [
                    slot.path
                    for slot in self.results
                    if slot.path
                    and (kind is None or _kind(slot) in (None, kind))
                    and all(map(wanted.is_valid, slot.members()))
                    and inside(slot.values, wanted) == "subset"
                ]
            )
        return found

    def defaults(self) -> Mapping[str, str]:
        """Return the ``default`` the schema of each argument that has one gives, as JSON text."""
        if not self._defaults:
            kept = {
                slot.path[0]: json.dumps(slot.schema["default"])
                for slot in self.arguments
                if isinstance(slot.schema, dict) and "default" in slot.schema
            }
            object.__setattr__(self, "_defaults", (kept,))
        return self._defaults[0]

    def names(self) -> frozenset[str]:
        """Return the property names the input and output schemas declare."""
        if not self._names:
            roots = {id(slot.root): slot.root for slot in (*self.arguments, *self.results)}
            object.__setattr__(self, "_names", (declared(*roots.values()),))
        return self._names[0]

    def refused(self, value: object, *, result: bool = False) -> str:
        """Return where ``value`` lies outside the tool's arguments, or its ``result``'s set.

        It is written as `failures` writes it, a tool with no output schema returning any JSON
        value. The compiler naming the keywords a refusal breaks is kept for the next, each part
        of the schema compiled at the first refusal reading it. A compiler answers one thread at
        a time, so a refusal takes one out, or makes one where none is free, and puts it back.
        """
        returns = ANY_JSON if self.returns is None else self.returns
        values, schema = returns if result else self.accepts, self.schemas[result]
        free = self._locators[result]
        try:
            locator = free.pop()
        except IndexError:
            locator = _locator(schema, _reading(schema, asserted=self.asserted))
        written = _written(_failed(values, value, self.names(), locator))
        free.append(locator)
        return written

    def empty(self) -> bool:
        """Return whether valgebra proves that no value is a result of the tool.

        An action is executable in a state where some state follows it (Cimatti et al. 2003,
        Def. 2.1), and a call of the tool is followed by none but an error. A tool with no output
        schema returns any value.
        """
        if not self._empty:
            found = self.returns is not None and emptiness(self.returns) == "subset"
            object.__setattr__(self, "_empty", (found,))
        return self._empty[0]

    def shown(self) -> Iterator[Any]:
        """Yield a few values the result may hold, of its fields' known members.

        The record of the guaranteed fields comes first, and then it with each other key the
        result declares, so a test on a key is met by one and missed by another. Where some
        guaranteed field has no member known, none is.
        """
        if not self._shown:
            found = _built(self.results)
            object.__setattr__(self, "_shown", (found,))
        (found,) = self._shown
        if found is _UNKNOWN:
            return
        yield found
        if isinstance(found, dict):
            whole = self.results[0]
            for key in whole.declared():
                if key not in found and (known := _members_of(whole, key)):
                    yield {**found, key: known[0]}

    def returned(self) -> Sequence[Slot]:
        """Return each field of the result a program may read: those it guarantees come first.

        The others are those a test of the result opens (`optional`).
        """
        if not self._returned:
            opened = (slot for opening in self.optional() for slot in opening.opened)
            object.__setattr__(self, "_returned", ((*self.results, *opened),))
        return self._returned[0]

    def optional(self) -> Sequence[Opening]:
        """Return each test of a value of the result that opens fields, the outer first.

        A test of a key a record declares and may lack narrows the record to the values carrying
        it (Bertoli et al. 2006, Def. 3.4), and a program may select there the key's field, which
        comes first, and each field below it valgebra proves that one carries (Castagna 2023,
        §3.2.2). A value that may be no object is tested on the members its schema lists that are
        none, where valgebra proves every other value of it one (`_unlisted`): past the test the
        value is an object (Castagna et al. 2022, §1), and the test opens the fields it carries.
        The records of the result come first, then those among what each test opens, as deep as
        a result is read (`RESULT_DEPTH`). A key is read of a value valgebra proves an object
        (`is_record`), and the result's own keys through every branch of its schema
        (`branch_slots`).
        """
        if not self._optional:
            found: list[Opening] = []
            pending = deque([self.results])
            while pending:
                records = pending.popleft()
                carried = {slot.path for slot in records}
                for record in records:
                    if len(record.path) >= RESULT_DEPTH:
                        continue
                    lacked = [k for k in record.declared() if (*record.path, k) not in carried]
                    branches = [_below_branch(one) for one in branch_slots(record)]
                    if (lacked or branches) and is_record(record):
                        opened = [*(_opened(record, key) for key in lacked), *branches]
                        found += [Opening(record, one) for one in opened if one]
                        pending += opened
                    elif (tested := _unlisted(record)) is not None and tested.narrowed is not None:
                        found.append(tested)
                        pending.append((tested.narrowed, *tested.opened))
            object.__setattr__(self, "_optional", (tuple(found),))
        return self._optional[0]

    def carries(
        self,
        tests: tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...],
        failed: tuple[tuple[tuple[str, ...], tuple[Any, ...]], ...] = (),
    ) -> bool:
        """Return whether valgebra leaves open that a result passes each of ``tests`` one way.

        A test is a path with the members a value there is tested on, none for a key test: a
        value passing it carries the key at the path, or a value outside the members there, and
        a value failing each of ``failed`` lies outside what passes it. Each answer is kept, so a
        library's plans ask it once.
        """
        # A member may be an array, kept by its JSON text, which tells 1 from true.
        kept = (
            tuple((path, json.dumps(members)) for path, members in tests),
            tuple((path, json.dumps(members)) for path, members in failed),
        )
        if kept not in self._carries:
            keys = [_passing(*one) for one in tests]
            keys += [complement(_passing(*one)) for one in failed]
            empty = emptiness(intersection(self.result().values, *keys))
            self._carries[kept] = empty != "subset"
        return self._carries[kept]

    def absence(self, record: Slot, keys: Sequence[str], heads: Sequence[Slot]) -> tuple[Slot, ...]:
        """Return each of ``heads``, fields of ``record``, every value lacking ``keys`` carries.

        A test that does not show a key narrows the record to the values lacking it (Bertoli et
        al. 2006, Def. 3.4), and an invariant of the schema, as an `anyOf` requiring one key or
        another, makes some other key known there (Muise et al. 2014, Def. 2): a field is shown
        where valgebra proves every value lacking each of ``keys`` carries it inside its set, as
        the absence of two keys shows the third of a `oneOf` requiring one of three. A record
        whose schema relates no two keys, its keywords those of a plain object alone, is asked
        nothing, and each answer is kept.
        """
        if not relates(record):
            return ()
        lacking = intersection(record.values, *(complement(having(key)) for key in keys))
        at = len(record.path)
        found = []
        for head in heads:
            kept = (record.path, tuple(keys), head.path)
            if kept not in self._absence:
                carried = selecting(head.path[at:], head.values)
                self._absence[kept] = inside(lacking, carried) == "subset"
            if self._absence[kept]:
                found.append(head)
        return tuple(found)

    def carrying(self, path: tuple[str, ...]) -> Any:
        """Return a value the result may hold with a field at ``path``, or None where none is known.

        It is built of known members: of each field guaranteed, and of each a test of a key on the
        way to ``path`` opens.
        """
        ways = [
            (*([] if one.narrowed is None else [one.narrowed]), *one.opened)
            for one in self.optional()
            if path[: len(one.path)] == one.path
        ]
        found = _built([*self.results, *(slot for shown in ways for slot in shown)])
        return None if found is _UNKNOWN else found


#: How many times a retried call is made before the run gives up on it.
ATTEMPTS = 8


def retry_assumptions(contract: Contract) -> tuple[str, ...]:
    """Return what a retry of a tool rests on: its errors transient, its annotations unless trusted.

    A retry is a strong cyclic solution (Daniele et al. 2000, Def. 7), ending under fairness
    after finitely many failures, with no bound on how many (Cimatti et al. 2003, §2.3); the
    runner makes the call at most `ATTEMPTS` times, so a retry rests on the tool's errors
    being transient within that many attempts. The annotations saying the tool is read-only
    or idempotent are a hint the server gives, untrusted unless the server is.
    """
    return (
        *replayed(contract),
        f"an error of {contract.name} is transient within {ATTEMPTS} attempts",
    )


def replayed(contract: Contract) -> tuple[str, ...]:
    """Return what calling a tool again rests on: its annotations, and the key its library names."""
    key = contract.idempotency_key
    return (*annotated(contract), *((f"{contract.name} acts once for each {key}",) if key else ()))


def _held(value: Any, path: tuple[str, ...]) -> Any:
    """Return what ``value`` holds at ``path``, `_UNKNOWN` where it holds nothing there."""
    for key in path:
        value = value.get(key, _UNKNOWN) if isinstance(value, dict) else _UNKNOWN
    return value


#: How a message names a value that repeats no argument of the call, before it and after.
_ANOTHER = ("another", "is not the one")


def _each(value: Any, path: tuple[str, ...]) -> list[Any] | None:
    """Return what each item of the arrays ``path`` opens holds there, None where one holds none.

    A step `ITEM` opens an array.
    """
    held = [value]
    for key in path:
        if key == ITEM and all(isinstance(one, list) for one in held):
            held = [item for one in held for item in one]
        elif key != ITEM and all(isinstance(one, dict) and key in one for one in held):
            held = [one[key] for one in held]
        else:
            return None
    return held


def _unrepeated(each: list[Any] | None, asked: object) -> tuple[str, str] | None:
    """Return how a message names what items hold in place of ``asked``, or None where they do not.

    The items hold the members of an array between them, and each holds any other argument.
    """
    if each is None:
        return None
    held = set(map(json_key, each))
    if isinstance(asked, list):
        return None if held == set(map(json_key, asked)) else ("other", "are not the ones")
    return None if held <= {json_key(asked)} else _ANOTHER


def spelled_below(path: tuple[str, ...]) -> str:
    """Return how a library and a message write ``path`` below a result: `.trips[].van`."""
    return "".join(key if key == ITEM else member(key) for key in path)


def minting(contract: Contract, fields: Iterable[str]) -> tuple[tuple[str, ...], ...]:
    """Return the paths of the result fields ``fields`` names, each one the tool mints.

    A tool creating a state across calls returns a handle for it, an ordinary string whose
    identity the protocol does not state (MCP 2026-07-28, server/tools, Stateful Tools), so that
    each is new is its library's to say. A field is named as a program reads it off a result. Raises
    `ValueError` for a field the output schema does not guarantee, which some result lacks, and
    for a tool whose annotations say calling it again acts as calling it once: it creates nothing
    then, and may return the handle of what it created before.
    """
    paths = named_fields(contract)
    named = tuple(dict.fromkeys(fields))
    if unknown := [name for name in named if name not in paths]:
        msg = f"no result of {contract.name} is shown to hold {', '.join(map(repr, unknown))}"
        raise ValueError(msg)
    if named and contract.idempotent:
        msg = (
            f"the annotations of {contract.name} say calling it again acts as calling it once, so "
            "it may return one value twice"
        )
        raise ValueError(msg)
    return tuple(paths[name] for name in named)


def keying(contract: Contract, argument: str) -> str:
    """Return ``argument``, the one naming the operation a call to the tool asks for.

    A server may promise that a call sent again with the key of an earlier one adds no effect, for
    the same operation and payload (Liu et al. 2026, §3.2). No schema states it, so it is the
    library's to say. Raises `ValueError` for an argument the input schema does not require, which
    a call may leave out and be protected by nothing, and for a tool whose annotations do not say
    calling it again acts as calling it once.
    """
    if all(slot.path != (argument,) or not slot.required for slot in contract.arguments):
        msg = f"{contract.name} requires no argument {argument!r}"
        raise ValueError(msg)
    if not contract.idempotent:
        msg = (
            f"the annotations of {contract.name} do not say calling it again acts as calling it "
            "once"
        )
        raise ValueError(msg)
    return argument


def echoing(
    contract: Contract, fields: Mapping[str, str]
) -> tuple[tuple[tuple[str, ...], str], ...]:
    """Return the path of each result field ``fields`` names, with the argument it repeats.

    A result's set may turn on the call's argument (Jhala and Vazou 2020, §3.3.2), as the days of
    the van asked for do, and a schema of the result alone cannot say so. A field is named as a
    program reads it off a result, and one of an array's items past `ITEM`: `trips[].van`. Raises
    `ValueError` for a field the output schema does not guarantee, for an argument the tool does not
    take, and where no value is both.
    """
    taken = {slot.path[0]: slot for slot in contract.arguments}
    found = []
    for name, argument in fields.items():
        field = repeating(contract, name)
        if field is None:
            msg = f"no result of {contract.name} is shown to hold {name!r}"
            raise ValueError(msg)
        if argument not in taken:
            msg = f"{contract.name} takes no argument {argument!r}"
            raise ValueError(msg)
        if not _repeats(field, taken[argument]):
            msg = f"no value is both {name!r} of a result of {contract.name} and its {argument!r}"
            raise ValueError(msg)
        found.append((field.path, argument))
    return tuple(found)


def _repeats(field: Slot, asked: Slot) -> bool:
    """Return whether ``field`` may hold what a call asks at ``asked``, as `about_another` reads it.

    A field of an array's items holds a member of an argument that is an array, and any other
    argument whole.
    """
    if ITEM not in field.path:
        return not apart(field.values, asked.values)
    if inside(intersection(field.values, asked.values), _ARRAY) != "subset":
        return True
    items = () if apart(asked.values, _ARRAY) else (item_slots(asked) or (None,))
    return any(item is None or not apart(field.values, item.values) for item in items[:1])


def repeating(contract: Contract, name: str) -> Slot | None:
    """Return the slot of the field ``name`` writes off a result, as `echoing` reads it, or None.

    The field is one each result carries, or, past an `ITEM`, one each item of an array does.
    """
    name = name if name.startswith("[") else f".{name}"
    slots: Sequence[Slot] = contract.results
    while slots:
        top, opened = len(slots[0].path), ()
        for slot in slots:
            written = "".join(map(member, slot.path[top:]))
            if written == name:
                return slot
            if name.startswith(written + ITEM):
                opened, name = item_slots(slot), name[len(written) + len(ITEM) :]
                break
        slots = opened
    return None


def named_fields(contract: Contract) -> dict[str, tuple[str, ...]]:
    """Return the path of each result field the output schema guarantees, by its name.

    A field is named as a program reads it off a result, and as `minting` takes it.
    """
    own = alias(contract.name)
    return {
        place(contract.name, slot.path).removeprefix(own).removeprefix("."): slot.path
        for slot in contract.results
        if slot.path
    }


def minted(tool: str, path: tuple[str, ...]) -> str:
    """Return the assumption that a tool mints the field of its result at ``path``."""
    return f"a new {place(tool, path)} at each call"


def annotated(contract: Contract) -> tuple[str, ...]:
    """Return the assumption that a tool's annotations hold, unless its server is trusted."""
    return (
        ()
        if contract.trusted
        else (f"the annotations of {contract.name}, a hint its server gives",)
    )


def _members_of(record: Slot, key: str) -> Sequence[Any]:
    """Return the members a record's field lists, none where the companion cannot read it.

    A field the companion refuses compiled apart from the document, as one object the document
    holds under two bases, which has no one base of its own, is read by the walk as any value
    (`valgebra_planning.verify._Walk.field`): no member is known.
    """
    try:
        return record.below(key).members()
    except Unsupported:
        return ()


@dataclass(frozen=True, slots=True)
class Task:
    """What an agent holds and what it must return.

    ``held`` maps each variable the agent starts with to its slots, read as a result's are:
    the whole value and each field it guarantees. ``goal`` is the set the returned value must
    lie in, and ``goal_schema`` the schema it compiles from. ``stops`` names, for a tool or an
    input, the set its whole value may lie in where a path stops on it: an outcome the task
    accepts as an end, as an object not found. ``preferred`` holds the goals a task names in
    the order it prefers them, each set with its schema, where it names more than one: ``goal``
    is then their union, the set every return is verified in, and ``goal_schema`` the first's.
    ``constants`` holds, for an argument of a tool, the JSON value the task's intent fixes it to,
    as ``(tool, argument, value)``: the planner writes it there, and the verifier holds every
    call to the tool to it. ``fresh`` holds the arguments, as ``(tool, argument)``, whose value
    is read after the last call before it that may act, as a distance a walk changes.
    """

    name: str
    held: Mapping[str, tuple[Slot, ...]]
    goal: Validator[Any]
    goal_schema: object
    stops: tuple[tuple[str, Validator[Any]], ...] = ()
    preferred: tuple[tuple[Validator[Any], object], ...] = ()
    constants: tuple[tuple[str, str, Any], ...] = ()
    fresh: tuple[tuple[str, str], ...] = ()
    #: The inputs a program must read before it returns: a value meeting the goal's set and
    #: read from none of them is not the one the task asks.
    reads: frozenset[str] = frozenset()
    #: Whether ``format`` is read as an assertion in the goal and the inputs' sets.
    asserted: bool = False
    #: The inputs an object schema of the task's inputs declares and does not require: a value
    #: the agent may not hold, so no program reads it, and no slot holds it.
    optional: frozenset[str] = frozenset()
    #: What `inside` found, by the set asked of: the arguments its library's calls give.
    _inside: dict[Validator[Any], frozenset[str]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: What `kinds` found, kept from its first call.
    _kinds: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)
    #: What `formatted` found, in a tuple of one, kept from its first call.
    _formatted: tuple[Validator[Any] | None, ...] = field(
        default=(), init=False, repr=False, compare=False
    )

    def inside(self, values: Validator[Any]) -> frozenset[str]:
        """Return the inputs whose sets lie inside ``values``, kept for each set asked of."""
        found = self._inside.get(values)
        if found is None:
            found = self._inside[values] = frozenset(
                [
                    name
                    for name, slots in self.held.items()
                    if inside(slots[0].values, values) == "subset"
                ]
            )
        return found

    def kinds(self) -> dict[str, int]:
        """Return a number for each input, the same for two the task holds alike.

        It holds two alike where their schemas and sets are one, it requires both read or
        neither, and tolerates a stop on both or neither: exchanging them is a symmetry of it,
        which permutes what it holds and keeps its goal (Messa and Pereira 2026, §5.1).
        """
        if not self._kinds:
            stops, found = dict(self.stops), {}
            kept: list[tuple[object, ...]] = []
            for name, slots in self.held.items():
                whole = [(slot.path, slot.schema, slot.values) for slot in slots]
                kind = (whole, name in self.reads, stops.get(name))
                if kind not in kept:
                    kept.append(kind)
                found[name] = kept.index(kind)
            object.__setattr__(self, "_kinds", found)
        return self._kinds

    def formatted(self) -> Validator[Any] | None:
        """Return the goal's set with each ``format`` asserted, None as `formatted` is."""
        if not self._formatted:
            goals = self.preferred or ((self.goal, self.goal_schema),)
            read = [
                (values, _formatted(root, root, asserted=self.asserted)) for values, root in goals
            ]
            found = None
            if any(formal is not None for _, formal in read):
                found = union(*(values if formal is None else formal for values, formal in read))
            object.__setattr__(self, "_formatted", (found,))
        return self._formatted[0]


#: How many schemas are kept read with each `format` asserted, for the process.
_FORMATS = 256
#: How many draws are kept, and how many paths remembered as met once, for the process: past
#: the bound a table is emptied.
_KEPT_DRAWS = 256
#: Each draw kept by the path that led to it: the values, as a tuple of scalars or as their JSON
#: text, the state the stream was left in, and the objects the path names, held so that no
#: identity on it is another object's while it is kept.
_KEPT: dict[tuple[Any, ...], tuple[tuple[Any, ...] | str, tuple[Any, ...], tuple[object, ...]]] = {}
_MET: set[tuple[Any, ...]] = set()
#: The values a draw holds that no caller can write, which a kept draw is copied without.
_SCALARS = (str, int, float, bool, type(None))


class Stream:
    """A seeded stream of draws, named by where it began and by each draw made from it.

    A stream's state is a function of its seed or its first state and of the draws made from it
    since, when nothing else draws from it, so the draw a path leads to is kept by the path
    (`Stream.draw`), and the stream's state is read only to keep one. Read again, a kept draw
    leaves the stream at the state its draw did, set before the stream is next drawn from.
    ``keep_first`` keeps a draw the first time its path is met, not the second.
    """

    def __init__(
        self, origin: tuple[Any, ...], rng: random.Random, *, keep_first: bool = False
    ) -> None:
        self.keep_first = keep_first
        self.path: tuple[Any, ...] = origin
        self.named: tuple[object, ...] = ()
        self._rng = rng
        self._state: tuple[Any, ...] | None = None

    @property
    def rng(self) -> random.Random:
        """Return the stream as `random` reads it, at the state its last draw left."""
        if self._state is not None:
            self._rng.setstate(self._state)
            self._state = None
        return self._rng

    def draw(self, root: object, schema: object, count: int) -> list[Any]:
        """Return ``count`` values drawn from ``schema``, as `Sampler` draws them here.

        The path met a second time is kept, or the first time on a stream that keeps its first,
        so a process asking a draw once keeps nothing and reads no state, and the values a kept
        draw holds are copied, since a caller may write one. `Unsupported` and `RecursionError`
        pass as `Sampler` raises them, and the path is then no longer named, nothing drawn after
        it kept.
        """
        key = (self.path, id(root), id(schema), count)
        named = (*self.named, root, schema)
        found = _KEPT.get(key)
        if found is not None and all(a is b for a, b in zip(found[2], named, strict=True)):
            self.path, self.named, self._state = key, named, found[1]
            return _copied(found[0])
        try:
            values = Sampler(root, self.rng).draw(schema, count)
        except (Unsupported, RecursionError):
            self.path, self.named = ("broken", object()), ()
            raise
        if self.keep_first or key in _MET:
            _keep(key, values, self._rng.getstate(), named)
        else:
            if len(_MET) >= _KEPT_DRAWS:
                _MET.clear()
            _MET.add(key)
        self.path, self.named = key, named
        return values


def seeded(
    root: object, schema: object, seed: int, count: int
) -> tuple[list[Any], tuple[Any, ...]]:
    """Return ``count`` values drawn from ``schema`` on a stream made from ``seed``, and its state.

    Each verification of a contract draws a slot's first values so, and the walk's later draws
    go on from the state; the draw is a stream's first, kept as `Stream.draw` keeps one.
    """
    stream = Stream(("seed", seed), random.Random(seed))
    values = stream.draw(root, schema, count)
    return values, stream.rng.getstate()


def first_drawn(root: object, schema: object, seed: int, count: int) -> list[Any]:
    """Return what `seeded` draws, where no draw goes on from the stream's state after it."""
    return Stream(("seed", seed), random.Random(seed)).draw(root, schema, count)


def _keep(
    key: tuple[Any, ...], values: list[Any], state: tuple[Any, ...], named: tuple[object, ...]
) -> None:
    """Keep a draw, one of scalars as it is and any other as its JSON text, past the bound none.

    A caller may write a value it was given, so what is kept is no value a caller holds: a draw
    is of JSON values, which their text gives back exactly, an integer and a float apart.
    """
    if len(_KEPT) >= _KEPT_DRAWS:
        _KEPT.clear()
    scalars = all(isinstance(value, _SCALARS) for value in values)
    _KEPT[key] = (tuple(values) if scalars else json.dumps(values), state, named)


def _copied(kept: tuple[Any, ...] | str) -> list[Any]:
    """Return a kept draw as a list a caller may write: scalars as they are, else read again."""
    return list(kept) if isinstance(kept, tuple) else json.loads(kept)


def _root(schema: object) -> object:
    """Return ``schema`` as draft 2020-12 writes it, the one the companion's readers of a part take.

    `Compiler`, `finite` and `Sampler`, which read a document a part at a time, refuse an older
    draft, the one a resource inside a draft 2020-12 document declares among them (JSON Schema
    2020-12 Core, §9.3.2). A document naming none is returned itself, as its parts are known by
    their objects.
    """
    return upgrade(schema, older(schema))


def refused_at(refused: Unsupported, where: str) -> None:
    """Name ``where``, the part of a library or a listing read, in why its schema is refused."""
    refused.args = (f"{where}: {refused}",)


def _reader(schema: object, *, asserted: bool) -> Compiler:
    """Return a compiler of ``schema`` as `_root` reads it, the document it reads its ``root``."""
    return _reading(_root(schema), asserted=asserted)


def _reading(root: object, *, asserted: bool) -> Compiler:
    """Return a compiler of a document `_root` returned, None one of the schema any value meets."""
    compiler = Compiler(True if root is None else root, assert_format=asserted)
    # Told that `upgrade` walked the document, a compiler does not walk it for a draft again.
    compiler.nesting_read = True
    return compiler


def _document(schema: object, *, asserted: bool) -> tuple[Validator[Any], object]:
    """Return the set a whole document admits, and the document as `_root` reads it.

    The set is `compile_schema`'s, which upgrades the document itself: here one walk serves both.
    """
    root = _root(schema)
    _, values = compile_with_fallbacks(root, root, assert_format=asserted, nesting_read=True)
    return values, root


class _Node:
    """A schema told from another by its identity, which it is kept under."""

    __slots__ = ("schema",)

    def __init__(self, schema: object) -> None:
        self.schema = schema

    def __eq__(self, other: object) -> bool:
        return hash(self) == hash(other)

    def __hash__(self) -> int:
        return id(self.schema)


def formatted(slot: Slot) -> Validator[Any] | None:
    """Return the set the slot's schema admits with each ``format`` asserted, else None.

    None is a slot whose set reads its formats so already or whose document writes none, and one
    writing a format the companion asserts by no set: what a validator refuses there is not known.
    """
    return _formatted(slot.root, slot.schema, asserted=slot.asserted)


def _formatted(root: Any, schema: Any, *, asserted: bool) -> Validator[Any] | None:
    """Return `formatted` of a slot holding ``schema`` in the document ``root``."""
    if asserted or not _writes_format(_Node(root)):
        return None
    return _asserting(_Node(root), _Node(schema))


@functools.lru_cache(maxsize=_FORMATS)
def _writes_format(root: _Node) -> bool:
    """Return whether the document may write a ``format``: some text of it is the keyword's."""
    return "'format'" in repr(root.schema)


@functools.lru_cache(maxsize=_FORMATS)
def _asserting(root: _Node, schema: _Node) -> Validator[Any] | None:
    try:
        return compiled(Compiler(root.schema, assert_format=True), schema.schema)
    except Unsupported:
        return None


def compiled(compiler: Compiler, schema: object) -> Validator[Any]:
    """Return the set ``schema`` admits, read against ``compiler``'s root as the companion reads it.

    A schema past valgebra's limit is read as `compile_with_fallbacks` reads it, which
    `compile_schema` and `read_tool` read a whole document through: the same set, held as a
    predicate where a clause per cell or a definition at each use is past the limit, so a
    relation read inside it is left undecided. ``compiler`` compiles every other schema, the
    sets it built kept for the next; one it refuses in any other way is refused again.
    """
    try:
        return compiler.compile(schema)
    except Unsupported:
        _, values = compile_with_fallbacks(
            compiler.root, schema, assert_format=compiler.assert_format
        )
        return values


def _objects(compiler: Compiler, schema: object) -> list[dict[str, Any]]:
    """Return the object schemas holding of every value ``schema`` admits, each read once.

    They are ``schema`` and what its `allOf` branches and its `$ref` apply in place, and theirs
    in turn (Core, sections 8.2.3.1 and 10.2.1.1), breadth first, each reference resolved
    against the base URI of the object holding it, as the companion compiles it: under an
    embedded resource, ``#/$defs/x`` names the resource's. A branch of an `anyOf`, a `oneOf` or
    a condition holds of some values alone, and is not read. An older draft, in which a `$ref`
    hides the keywords beside it, is upgraded first (`_root`), so every one read applies.
    """
    if isinstance(schema, dict) and "allOf" not in schema and "$ref" not in schema:
        return [schema]
    found: list[dict[str, Any]] = []
    seen: set[int] = set()
    pending = deque([schema])
    while pending:
        node = pending.popleft()
        if not isinstance(node, dict) or id(node) in seen:
            continue
        seen.add(id(node))
        found.append(node)
        if isinstance(branches := node.get("allOf"), list):
            pending.extend(branches)
        if isinstance(reference := node.get("$ref"), str):
            pending.append(compiler.resolve(reference, within=node))
    return found


#: The members of each type that holds a few alone (JSON Schema 2020-12 Validation, §6.1.1).
_TYPED: Mapping[object, tuple[Any, ...]] = {"null": (None,), "boolean": (True, False)}


#: The most integers of a range read one by one, the largest, up to which each is a float, and
#: the keywords bounding a range.
_COUNTED = 1024
_WHOLE = 2**53
_LIMITS = "minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"


def counted(schema: object, root: object) -> tuple[Any, ...] | None:
    """Return JSON values holding each ``schema`` admits, where it bounds its integers, else None.

    valgebra's integers hold each instance of a subclass of `int`, which no JSON text writes, as
    a bound reads one and a listed number does not: the integers from 1 to 3 are proven to lie
    outside 1, 2 and 3 by such an instance alone. What a range says of JSON values is read off
    its integers one by one, each also as the float it equals (JSON Schema 2020-12 Core, §4.2.2).
    A schema listing its values bounds none, and valgebra decides what it admits.
    """
    compiler = Compiler(root)
    if _alternatives(compiler, schema)[1]:
        return None
    found, every = _alternatives(compiler, schema, ranged=True)
    return tuple(found) if every else None


def _ranged(node: Mapping[str, Any]) -> tuple[Any, ...]:
    """Return the integers an object schema's own bounds admit, () where they leave too many.

    A bound past `_WHOLE` is read as none, so what is returned holds every integer admitted.
    """
    bounds = {name: node[name] for name in _LIMITS if abs(node.get(name, math.inf)) <= _WHOLE}
    low = [math.ceil(bounds["minimum"])] if "minimum" in bounds else []
    high = [math.floor(bounds["maximum"])] if "maximum" in bounds else []
    if "exclusiveMinimum" in bounds:
        low.append(math.floor(bounds["exclusiveMinimum"]) + 1)
    if "exclusiveMaximum" in bounds:
        high.append(math.ceil(bounds["exclusiveMaximum"]) - 1)
    if not low or not high or min(high) - max(low) >= _COUNTED:
        return ()
    whole = range(max(low), min(high) + 1)
    return (*whole, *map(float, whole))


def _alternatives(
    compiler: Compiler, schema: object, *, ranged: bool = False
) -> tuple[list[Any], bool]:
    """Return the members ``schema`` lists, and whether it admits no other value.

    An ``enum``, a ``const`` or a type of a few members lists every value, whichever schema
    applying in place holds it (`_objects`). An `anyOf` or a `oneOf` admits what its branches do
    (Core, sections 10.2.1.2 and 10.2.1.3), so the members of some are part of its own, and those
    of all the whole. No compiled schema comes back to itself in place, so the reading ends. With
    ``ranged`` a range of integers lists those it holds (`counted`).
    """
    some: list[Any] = []
    for node in _objects(compiler, schema):
        found, every = _enumerated(node, ranged=ranged)
        if every:
            return found, True
        some += found
        for branches in (node[key] for key in ("anyOf", "oneOf") if key in node):
            read = [_alternatives(compiler, one, ranged=ranged) for one in branches]
            found = [value for members, _ in read for value in members]
            if all(every for _, every in read):
                return found, True
            some += found
    return some, False


def _enumerated(node: dict[str, Any], *, ranged: bool) -> tuple[list[Any], bool]:
    """Return the members an object schema's own keywords list, and whether they list them all."""
    if isinstance(node.get("enum"), list):
        return list(node["enum"]), True
    if "const" in node:
        return [node["const"]], True
    types = node.get("type")
    typed = [
        _ranged(node) if ranged and name == "integer" else _TYPED.get(name)
        for name in (types if isinstance(types, list) else [types])
    ]
    return [value for members in typed for value in members or ()], all(typed)


def _fields(nodes: Sequence[dict[str, Any]]) -> tuple[Mapping[str, Any], frozenset[str]]:
    """Return a schema for each property ``nodes`` declare, and the names they require.

    Each node holds of every value, so a field's value lies in each of its declarations, and
    its schema is their meet (`_meet`); a name one node requires is required of every value.
    """
    if len(nodes) == 1:
        return _properties(nodes[0])
    declared: dict[str, list[Any]] = {}
    required: set[str] = set()
    for node in nodes:
        properties, needed = _properties(node)
        for name, schema in properties.items():
            declared.setdefault(name, []).append(schema)
        required |= needed
    return {name: _meet(found) for name, found in declared.items()}, frozenset(required)


def _meet(declarations: Sequence[object]) -> object:
    """Return a schema of the values each of ``declarations``, one or more, admits.

    It is the declaration where there is one, and their `allOf` where there are several. A
    sampler starts from the first, and reads the `allOf` as one schema.
    """
    if len(declarations) == 1:
        return declarations[0]
    return {"allOf": list(declarations)}


def _properties(node: dict[str, Any]) -> tuple[dict[str, Any], frozenset[str]]:
    properties = node.get("properties", {})
    required = node.get("required", [])
    if not isinstance(properties, dict) or not isinstance(required, list):
        return {}, frozenset()
    return properties, frozenset(name for name in required if isinstance(name, str))


def _named_schemas(node: dict[str, Any]) -> tuple[dict[str, Any], frozenset[str]]:
    """Return the schema of each name an object schema declares or requires, and those required.

    A required name no property declares takes the set `additionalProperties` gives every
    property neither `properties` nor `patternProperties` names (JSON Schema 2020-12 Core,
    §10.3.2.3), any JSON value where it is absent; beside `patternProperties` the name may match
    a pattern, so it takes any value here.
    """
    properties, required = _properties(node)
    extra = node.get("additionalProperties", True) if "patternProperties" not in node else True
    return {**properties, **dict.fromkeys(sorted(required - set(properties)), extra)}, required


def _plain(node: object) -> bool:
    return isinstance(node, dict) and set(node) - _HOLDERS <= _PLAIN


def _applying(compiler: Compiler, root: object) -> tuple[dict[str, Any], frozenset[str]]:
    """Return a schema for each name the objects holding of every value of ``root`` name.

    The names they require come second. The objects are those `_objects` reads, and a name
    takes the meet of every property schema they declare for it (`_fields`), or, where none
    declares it, of the schemas `_named_schemas` gives a name an object requires: each holds
    every value a member carries at the name.
    """
    nodes = _objects(compiler, root)
    declared, required = _fields(nodes)
    extra: dict[str, list[Any]] = {}
    for node in nodes:
        for name, schema in _named_schemas(node)[0].items():
            if name not in declared:
                extra.setdefault(name, []).append(schema)
    return {**{name: _meet(found) for name, found in extra.items()}, **declared}, required


def _with_shared(
    compiler: Compiler,
    nodes: Sequence[dict[str, Any]],
    declared: Mapping[str, Any],
    required: frozenset[str],
) -> tuple[Mapping[str, Any], frozenset[str]]:
    """Return ``declared`` and ``required`` (`_fields`) with each name a union shares (`_shared`).

    A name the objects declare and require keeps the meet of its declarations. Any other name
    every branch requires is required too, in the meet of what the objects declare for it and
    the union the branches give it.
    """
    shared = {
        name: _met(declared.get(name, True), one)
        for name, one in _shared(compiler, nodes).items()
        if name not in required or name not in declared
    }
    return {**declared, **shared}, required.union(shared)


#: The keywords holding the unions `_unions` reads: a value meets a branch of each.
_BRANCHING = frozenset({"anyOf", "oneOf", "if"})


def _shared(
    compiler: Compiler, nodes: Sequence[dict[str, Any]], seen: frozenset[int] = frozenset()
) -> dict[str, object]:
    """Return a schema for each name every branch of a union among ``nodes`` requires.

    Each value lies in a branch of an `anyOf` or a `oneOf` (Core, sections 10.2.1.2 and
    10.2.1.3), and in the `then` or the `else` of an `if` holding both (sections 10.2.2.2 and
    10.2.2.3), so a name every branch requires is one every value carries, and its value lies in
    the union of what the branches give it: selecting a field of a union of records is defined
    where every record defines it, and is the union of their fields (Castagna 2023, §4.2,
    eq. (14)). A branch admitting no value, the `false` schema, requires every name and gives
    none a value, and one `_branch_fields` cannot read shares none; a union of no other branch
    shares none either.
    """
    found: dict[str, object] = {}
    for node in nodes:
        for branches in _unions(node):
            read = [_branch_fields(compiler, one, seen) for one in branches if one is not False]
            given = [one for one in read if one is not None]
            if not given or len(given) < len(read):
                continue
            for name in set.intersection(*map(set, given)):
                found[name] = _met(found.get(name, True), _united([one[name] for one in given]))
    return found


def _branch_fields(
    compiler: Compiler, branch: object, seen: frozenset[int]
) -> dict[str, object] | None:
    """Return a schema for each name ``branch`` requires, or None where it cannot be read.

    A branch requires what the objects holding of its values require (`_applying`), with the
    schema `_applying` gives the name, and what a union among them shares, with the union it
    gives the name, the two met where both hold. None for a schema that is no object, as `true`
    requiring nothing, one met again on the way, and one the companion refuses to read, as one
    object held under two bases.
    """
    if not isinstance(branch, dict) or id(branch) in seen:
        return None
    try:
        named, required = _applying(compiler, branch)
        inner = _shared(compiler, _objects(compiler, branch), seen | {id(branch)})
    except Unsupported:
        return None
    own = {name: _met(named[name], inner.get(name, True)) for name in required}
    return {**inner, **own}


def _unions(node: dict[str, Any]) -> list[list[object]]:
    """Return the branches of each union ``node`` applies, one of which every value meets."""
    found = [node[key] for key in ("anyOf", "oneOf") if isinstance(node.get(key), list)]
    if "if" in node and "then" in node and "else" in node:
        found.append([node["then"], node["else"]])
    return found


def _met(first: object, second: object) -> object:
    """Return a schema of the values both admit, either one where the other admits any."""
    if second is True:
        return first
    if first is True:
        return second
    return _meet([first, second])


def _united(branches: Sequence[object]) -> object:
    """Return a schema of the values any of ``branches`` admits, each read once."""
    kept = list({id(one): one for one in branches}.values())
    if any(one is True for one in kept):
        return True
    return kept[0] if len(kept) == 1 else {"anyOf": kept}


def _names(
    compiler: Compiler, root: object, whole: Validator[Any]
) -> tuple[dict[str, object], dict[str, Validator[Any]] | None, frozenset[str]]:
    """Return a schema for each name ``root`` lists, the set of each, and those every record holds.

    A plain root names each itself: a name it declares or requires takes the set its schema
    compiles to (`_named_schemas`), required where the root requires it, and its sets are
    ``None``, each compiled where its reader holds the name. Any other root is read through
    valgebra-jsonschema's `Compiler.properties`: each key a branch names, with the values a
    member holds there, the meet of what every keyword of every branch says as the companion
    reads it, and none where valgebra proves the root admits no object. A name is required where
    an object every record lies in requires it (`_applying`), or where valgebra proves every
    record of ``whole`` holds it, as each branch of a `oneOf` may require a name the root leaves
    optional. Its schema is the one `_applying` gives, the meet of every declaration of it,
    ``True`` where none declares it: a sampler's start, every draw kept by the set, and what the
    walk listing the fields below it reads. A root past valgebra's limit, whose meet the
    companion leaves unread, names what `_applying` finds, sorted as the companion lists names,
    each read alone as `compiled` reads a slot past it, an upper bound the whole record's link
    narrows.
    """
    if isinstance(root, dict) and _plain(root):
        named, required = _named_schemas(root)
        return named, None, required
    named, required = _applying(compiler, root)
    try:
        found = compiler.properties()
    except Unsupported:
        found = {name: compiled(compiler, schema) for name, schema in sorted(named.items())}
    held = frozenset(
        name for name in found if name in required or inside(whole, having(name)) == "subset"
    )
    return {name: named.get(name, True) for name in found}, found, held


def _result_slots(
    tool: str, compiler: Compiler, schema: object, path: tuple[str, ...]
) -> list[Slot]:
    """Return the slot of ``schema`` at ``path`` and of every field it guarantees below.

    A field is read from every object holding of the values (`_objects`): one an object declares
    and some object requires is a slot of the meet of its declarations, so a field one `allOf`
    branch declares and another requires is one. So is one every branch of a union among them
    requires (`_shared`), of the meet of its declarations there and the union the branches give
    it. A field an object declares and nothing requires is no slot: the planner holds every slot
    after a call, and the verifier reads such a field where valgebra proves it present.
    """
    slots = [
        Slot(
            tool,
            path,
            schema,
            compiled(compiler, schema),
            required=True,
            root=compiler.root,
            # Every compiler here asserts each `format` or none, and never some by name.
            asserted=bool(compiler.assert_format),
        )
    ]
    if len(path) >= RESULT_DEPTH:
        return slots
    nodes = _objects(compiler, schema)
    declared, required = _fields(nodes)
    for node in nodes:
        if not _BRANCHING.isdisjoint(node):
            declared, required = _with_shared(compiler, nodes, declared, required)
            break
    for name in sorted(declared):
        if name not in required:
            continue
        try:
            slots.extend(_result_slots(tool, compiler, declared[name], (*path, name)))
        except Unsupported:
            # The walk compiles a field apart from the document, which the companion may
            # refuse though it reads the whole schema, as one object held under two bases:
            # such a field is no slot.
            continue
    return slots


def _guaranteed(
    tool: str,
    compiler: Compiler,
    schema: object,
    whole: Validator[Any] | None = None,
    path: tuple[str, ...] = (),
) -> tuple[Slot, ...]:
    """Return the slot of the value ``schema`` holds and of each field valgebra proves it carries.

    The value sits at ``path`` below the document's root.

    Selection asks the field to be defined (Castagna 2023, §3.2.2), and a read is applicable in
    a belief only where it is in every value of it (Bertoli et al. 2006, Def. 3.1). The walk
    reads ``properties`` and ``required`` itself, so a field it yields is kept only where
    valgebra proves the whole set inside the set selecting the field: every value carries it,
    inside its slot. ``whole`` is that set, the slot of ``schema`` itself where none is given. A
    tool's result and a task's input are read alike.
    """
    slots = _result_slots(tool, compiler, schema, path)
    whole = slots[0].values if whole is None else whole
    return tuple(
        slot
        for slot in slots
        if slot.path == path
        or whole.relation_to(selecting(slot.path[len(path) :], slot.values)) == "subset"
    )


def is_record(slot: Slot) -> bool:
    """Return whether valgebra proves each value of ``slot`` an object, which a key is tested of.

    Python reads `in` on an array as membership, on a string as a substring test and on a null as
    an error, so a key test of a value that may be one of them is refuted
    (`valgebra_planning.verify._Walk.branch`), and the planner writes none.
    """
    return inside(slot.values, OBJECT) == "subset"


def _opened(record: Slot, key: str) -> tuple[Slot, ...]:
    """Return the slot of a record's field and of each field valgebra proves that one carries.

    None where the companion refuses the field compiled apart (`declared_slot`).
    """
    slot = declared_slot(record, key)
    if slot is None:
        return ()
    compiler = Compiler(record.root, assert_format=record.asserted)
    return (slot, *_guaranteed(record.tool, compiler, slot.schema, slot.values, slot.path)[1:])


def _below_branch(slot: Slot) -> tuple[Slot, ...]:
    """Return the slot of a key a branch alone names and each field valgebra proves it carries.

    The fields are read from the schema the branches give the key (`_given`), each kept only
    where valgebra proves the key's set, as the companion reads it, inside it (`_guaranteed`).
    Where the companion refuses that schema compiled apart, as one object held under two bases,
    the key is read as `unread_below` reads it, any JSON value with no field below.
    """
    try:
        compiler = Compiler(slot.root, assert_format=slot.asserted)
        below = _guaranteed(slot.tool, compiler, slot.schema, slot.values, slot.path)[1:]
    except Unsupported:
        return (replace(slot, schema=True),)
    return (slot, *below)


def _passing(path: tuple[str, ...], members: tuple[Any, ...]) -> Validator[Any]:
    """Return the values a test passes: those carrying the key at ``path``, or outside members."""
    return selecting(path, complement(listed(list(members))) if members else anything)


def _unlisted(slot: Slot) -> Opening | None:
    """Return the test of a value on the members its schema lists that are no object, or None.

    It is read where valgebra proves every other value of the slot an object and the rest not
    empty: a test that a value is of a type refines it in each branch (Castagna et al. 2022, §1),
    so past the test the value is an object, read through the one branch of each `anyOf` or
    `oneOf` admitting one (`_object_branches`), and the test opens each field valgebra proves
    every such value carries. None where the schema lists no such member, or all of its values,
    or the companion refuses the reading, as a reference one object holds under two bases.
    """
    try:
        named, every = slot.alternatives()
        members = tuple(one for one in written(named) if not isinstance(one, dict))
        if every or not members:
            return None
        rest = intersection(slot.values, complement(listed(list(members))))
        if inside(rest, OBJECT) != "subset" or emptiness(rest) == "subset":
            return None
        compiler = Compiler(slot.root, assert_format=slot.asserted)
        schema = _object_branches(compiler, slot.schema)
        found = _guaranteed(slot.tool, compiler, schema, rest, slot.path)
    except Unsupported:
        return None
    narrowed = replace(slot, schema=schema, values=rest)
    return Opening(slot, found[1:], members, narrowed)


def nonfinite(value: Any) -> tuple[tuple[str | int, ...], float] | None:
    """Return the path to a number ``value`` holds that is not finite, at any depth, and the number.

    Python's `json` reads `Infinity` and `NaN`, which JSON has none of (RFC 8259, §6), and a
    number past the float range, as ``1e400``, as an infinity: a program's text writes neither,
    and a call carries neither as its server reads it. A value holding none returns None.
    """
    held: list[tuple[tuple[str | int, ...], Any]] = [((), value)]
    while held:
        path, here = held.pop()
        if isinstance(here, float) and not math.isfinite(here):
            return path, here
        if isinstance(here, list):
            held += (((*path, index), item) for index, item in enumerate(here))
        elif isinstance(here, dict):
            held += (((*path, key), item) for key, item in here.items())
    return None


#: The JSON values whose every number is finite, at any depth: those the mcp SDK writes as it
#: read them. It reads `1e999`, `Infinity` and `NaN` as Python's infinities and NaN and writes
#: each as null, so a value outside this set reaches a server or a client as another one. An
#: integer of any size is read as one and written whole, so it lies inside past the float range.
#: Written as valgebra-jsonschema writes its JSON values, each float bounded, it reads a record
#: of two strings in 1,426 instructions where the set compiled from a schema takes 2,506, and
#: one of a thousand rows in 0.43 M where that takes 2.9 M.
FINITE: Validator[Any] = recursive(
    lambda value: union(
        Validator(None | bool | str | int),
        Validator(Annotated[float, Ge(-sys.float_info.max), Le(sys.float_info.max)]),
        Validator([value]),
        Validator({str: value}),
    )
)


def unwritable(value: Any, names: frozenset[str]) -> str:
    """Return where ``value`` holds a number outside `FINITE`, written as `failures` writes it.

    Each key ``names`` does not hold is withheld as ``*``, being the value's own text. A JSON
    value outside `FINITE` holds one, so only a value outside the JSON values is placed nowhere.
    """
    path, _ = nonfinite(value) or ((), math.nan)
    return _where(_named(path, names))


#: The texts UTF-8 writes, which hold no lone surrogate, and the JSON values a request carries as
#: they are: those of `FINITE` whose every text is one. The mcp client fails as it encodes any
#: other, and closes the connection its every later call would go on.
_TEXT = compile_schema({"type": "string", "pattern": "^[^]*$"})
SENT: Validator[Any] = recursive(
    lambda value: union(
        Validator(None | bool | int),
        _TEXT,
        Validator(Annotated[float, Ge(-sys.float_info.max), Le(sys.float_info.max)]),
        Validator([value]),
        Validator({_TEXT: value}),
    )
)


def unsent(value: Any, names: frozenset[str]) -> str:
    """Return where ``value`` holds what no request carries as it is, and what it holds there.

    Each key ``names`` does not hold is withheld, as `unwritable` withholds one. A JSON value
    outside `SENT` whose numbers are finite holds a text outside it, a key or a value.
    """
    if nonfinite(value) is not None:
        return f"{unwritable(value, names)}a number its server reads as null"
    held: list[tuple[tuple[str | int, ...], Any]] = [((), value)]
    while held:
        path, here = held.pop()
        if isinstance(here, str) and not _TEXT.is_valid(here):
            where = _where(_named(path, names))
            return f"{where}a text holding a lone surrogate, which no request carries"
        if isinstance(here, list):
            held += (((*path, index), item) for index, item in enumerate(here))
        elif isinstance(here, dict):
            held += (((*path, key), one) for key, item in here.items() for one in (item, key))
    return "a value JSON does not write"


def written(members: Sequence[Any]) -> tuple[Any, ...]:
    """Return the members a program's test writes: every one that holds no infinity.

    A listing may hold a number past the float range, which `json.loads` reads as an infinity:
    no JSON text of a program's constant holds one, and a test without it is the narrower set.
    """
    kept = []
    for one in members:
        try:
            json.dumps(one, allow_nan=False)
        except ValueError:
            continue
        kept.append(one)
    return tuple(kept)


def _object_branches(compiler: Compiler, schema: object) -> object:
    """Return ``schema`` meeting the one branch of each `anyOf` or `oneOf` that admits an object.

    An object ``schema`` admits meets some branch of each (Core, sections 10.2.1.2 and
    10.2.1.3), and a branch valgebra proves to admit none holds no object, so where one branch
    is left every object lies in it: the meet admits the same objects, and its fields are read
    as `_objects` reads none of a branch's. A keyword leaving several branches is read as
    written.
    """
    picked = []
    for node in _objects(compiler, schema):
        for applying in ("anyOf", "oneOf"):
            branches = node.get(applying)
            if isinstance(branches, list):
                left = [one for one in branches if not apart(compiled(compiler, one), OBJECT)]
                picked += left if len(left) == 1 else []
    return {"allOf": [schema, *picked]} if picked else schema


def relates(record: Slot) -> bool:
    """Return whether a record's schema holds a keyword that may relate two of its keys.

    A plain object, whose keywords declare and require keys one by one, relates none.
    """
    return not (isinstance(record.schema, dict) and _plain(record.schema))


def branch_slots(record: Slot) -> tuple[Slot, ...]:
    """Return a slot of each key a branch of a result's schema alone names that it may lack.

    A root other than a plain object is read through valgebra-jsonschema's
    `Compiler.properties`, as a tool's arguments are: each key a branch names, a step below the
    root as `unread_below` places it, holding the set every branch gives it there. A key the
    root's own objects declare is read as `Slot.declared` reads it, one valgebra proves every
    value carries is none the result may lack, and a record below the root reads none of its
    branches.
    """
    if record.path or _plain(record.root):
        return ()
    compiler = Compiler(record.root, assert_format=record.asserted)
    try:
        named = compiler.properties()
    except Unsupported:
        return ()
    own = set(record.declared())
    nodes = _objects(compiler, record.schema)
    return tuple(
        replace(unread_below(record, name), schema=_given(compiler, nodes, name), values=values)
        for name, values in sorted(named.items())
        if name not in own and inside(record.values, having(name)) != "subset"
    )


def _given(compiler: Compiler, nodes: Sequence[dict[str, Any]], name: str) -> object:
    """Return a schema of the values a key takes where a value carries it, as unions give it.

    Past a test showing the key, a value lies in a branch of each union among ``nodes`` that
    lets it carry the key, so the key's value lies in the union of what those branches give it,
    the fields of the records defining the label (Castagna 2023, §4.2, eq. (14)), met across the
    unions, and no value where some union holds none. Any JSON value where no union is read, as a
    key a dependency names.
    """
    found: object = True
    for node in nodes:
        for branches in _unions(node):
            gives = [
                one
                for one in (_gives(compiler, branch, name) for branch in branches)
                if one is not False
            ]
            if not gives:
                return False
            found = _met(found, _united(gives))
    return found


def _gives(compiler: Compiler, branch: object, name: str) -> object:
    """Return a schema of the values ``branch`` lets a value carry at ``name``.

    The meet of what each object holding of its values gives the name: its declaration, or the
    set `additionalProperties` gives a name no property declares (JSON Schema 2020-12 Core,
    §10.3.2.3), any JSON value beside `patternProperties`. `false` where a branch admits no
    value or no value of it carries the name, and any JSON value where it is `true`, or a
    reference in it resolves under no one base of its own, as in an object held under two.
    """
    if branch is False:
        return False
    if not isinstance(branch, dict):
        return True
    try:
        nodes = _objects(compiler, branch)
    except Unsupported:
        return True
    schemas = []
    for node in nodes:
        properties, _ = _properties(node)
        if name in properties:
            schemas.append(properties[name])
        elif "patternProperties" not in node:
            schemas.append(node.get("additionalProperties", True))
    if any(one is False for one in schemas):
        return False
    return _meet(kept) if (kept := [one for one in schemas if one is not True]) else True


def item_slots(slot: Slot) -> tuple[Slot, ...]:
    """Return the slots of an item of the array ``slot`` holds: the item and what it guarantees.

    The item is read from the ``items`` of every object holding of the slot's values
    (`_objects`), the meet of them, against the slot's own root, its path the array's and
    ``[]``; an array no such object gives an ``items`` schema, or one giving ``prefixItems``,
    has none.
    """
    return slot.elements()


def field_slot(slot: Slot, key: str) -> Slot:
    """Return the slot of the field ``key`` of the object ``slot`` holds, present or not.

    A field selected lies in the projection of its record's type on the key (Castagna 2023,
    §4.2), which valgebra does not compute: the field is read from the ``properties`` of every
    object holding of the record's values (`_objects`), the meet of its declarations, against
    the record's root, a belief holding every value the field takes (Bertoli et al. 2006, §3)
    that other keywords of the record may narrow further. A key no property declares takes any
    JSON value. Whether the field is present is not the slot's to say.
    """
    return slot.below(key)


def _kind(slot: Slot) -> str | None:
    """Return the one JSON type a slot's schema names, or None: an integer is a number.

    A list of strings alone names theirs.
    """
    schema = slot.schema
    if not isinstance(schema, dict):
        return None
    kind, listed = schema.get("type"), schema.get("enum")
    if kind is None and isinstance(listed, list):
        return "string" if {*map(type, listed)} == {str} else None
    return "number" if kind == "integer" else kind if isinstance(kind, str) else None


def declared_slot(slot: Slot, key: str) -> Slot | None:
    """Return the slot of a field the record of ``slot`` declares, or None.

    A field is compiled apart from its record, and the companion refuses some so, as one whose
    reference another resource of the document resolves.
    """
    try:
        return slot.below(key)
    except Unsupported:
        return None


#: MCP's tool annotation hints, each read as the protocol reads a tool that sets none.
MCP_HINTS = frozenset({"readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint"})


def _annotations(spec: Mapping[str, Any], tool: str) -> Mapping[str, Any]:
    """Return the annotations ``tool``'s listing gives, none where it gives none.

    MCP's annotations are an object whose hints are booleans (2026-07-28, ``ToolAnnotations``).
    A listing given here is checked by no SDK, so annotations that are no object, or a hint of
    MCP's that is no boolean, are a `TypeError` naming the tool and the hint: read as absent, the
    hint would be MCP's default, where the `mcp` SDK reads a live server's ``0`` as false.
    """
    given = spec.get("annotations")
    if given is None:
        return {}
    if not isinstance(given, Mapping):
        msg = f"tool {tool!r}: its annotations are an object, not {type(given).__name__}"
        raise TypeError(msg)
    for hint, value in given.items():
        if hint in MCP_HINTS and not isinstance(value, bool):
            msg = f"tool {tool!r}: the hint {hint!r} is true or false, not {type(value).__name__}"
            raise TypeError(msg)
    return given


def _hints(given: Mapping[str, Any]) -> frozenset[str]:
    """Return the hints a tool's annotations give, MCP's defaults where it sets none.

    A tool is read-only only where it says so, and destructive and open-world unless it says
    otherwise; destructive is read where the tool is not read-only (MCP 2026-07-28,
    ``ToolAnnotations``). A policy keyed on ``destructiveHint`` reads a motion that sets no
    annotation. A hint is one MCP declares, and the two paths read it alike where it is a
    boolean. A listing given to `read_contract` holds no other (`_annotations`). `read_server`
    reads a live server's listing as the `mcp` SDK validates it: the SDK reads ``0`` as false
    and ``"yes"`` as true, and refuses the listing over a value it reads as neither. It drops a
    key MCP does not declare, so no such key is a hint on either path.
    """
    hints: set[str] = set()
    read_only = given.get("readOnlyHint") is True
    if read_only:
        hints.add("readOnlyHint")
    elif given.get("destructiveHint") is not False:
        hints.add("destructiveHint")
    if given.get("idempotentHint") is True:
        hints.add("idempotentHint")
    if given.get("openWorldHint") is not False:
        hints.add("openWorldHint")
    return frozenset(hints)


def _idempotent(given: Mapping[str, Any]) -> bool:
    """Return whether a tool's annotations say two calls act as one: read-only or idempotent."""
    return given.get("readOnlyHint") is True or given.get("idempotentHint") is True


def _tool(spec: Mapping[str, Any], *, asserted: bool) -> Tool:
    """Return the two sets a tool's entry declares, a refusal naming the tool and the schema.

    `read_tool` names the tool where the entry itself is refused, and no schema it refuses: one
    bad schema among a server's tools would be looked for by hand.
    """
    try:
        return read_tool(spec, assert_format=asserted)
    except Unsupported:
        output = spec.get("outputSchema")
        sides = {
            "inputSchema": spec.get("inputSchema", True),
            "outputSchema": True if output is None else output,
        }
        for side, schema in sides.items():
            try:
                compile_schema(schema, assert_format=asserted)
            except Unsupported as refused:
                refused_at(refused, f"tool {spec.get('name')!r}, {side}")
                raise
        raise


def read_contract(
    spec: Mapping[str, Any],
    *,
    assert_format: bool = False,
    closed_results: bool = False,
    refuses: bool = False,
    mints: Collection[str] = (),
    idempotency_key: str | None = None,
    echoes: Mapping[str, str] | None = None,
) -> Contract:
    """Read one entry of a server's tool list into its contract.

    With ``assert_format``, ``format`` is read as an assertion, as valgebra-jsonschema reads it
    on request, in every set the contract holds and every set read from its slots later.
    With ``closed_results``, the whole result is read closed, as valgebra-jsonschema's `closed`
    reads it: an open record takes any value at a key no field names, and a closed one none
    (Castagna 2023, §3.2). `unevaluatedProperties: false` at the root refuses a key exactly where
    no keyword evaluated it, through a `$ref` as beside it (Attouche et al. 2024, §2.2), where
    `additionalProperties` reads only the properties beside it (Attouche et al. 2024, §3.2). A
    server's structured result conforms to its output schema as published (MCP 2026-07-28,
    Output Schema), the open set, so the closed set assumes the server writes no key its schema
    does not declare, and `Contract.declared` keeps the published one. A field keeps the set its
    record declares, which a closing at the root leaves as written. With ``refuses``, the
    contract's `Contract.refuses` is set: the tool refuses some arguments its schemas admit, an
    outcome no listing states. ``mints`` names the result's fields where no two calls return one
    value, as `minting` reads them into `Contract.mints`, and ``idempotency_key`` the argument
    naming the operation a call asks for, as `keying` reads it into `Contract.idempotency_key`,
    and ``echoes`` each field of the result that repeats an argument, with the argument, as
    `echoing` reads them into `Contract.echoes`, which no listing states either.

    An argument is each name the input schema's root lists, as `_names` reads it: a plain root
    names each itself, and any other is read through valgebra-jsonschema's `Compiler.properties`,
    so a `$ref` beside ``type: "object"`` and an `allOf` list the names their targets and
    branches declare, each in the set every branch gives it, and a root valgebra proves to admit
    no object lists none, its tool called with no record it accepts. Raises `Unsupported` for
    what valgebra-jsonschema refuses to read: an input schema whose root does not state
    ``type: "object"`` itself, as the MCP SDK client refuses it (MCP 2026-07-28,
    `Tool.inputSchema`), and a closed result among them; `TypeError` for annotations that
    are no object or a hint that is no boolean; and `ValueError` for a name of ``mints`` that
    `minting` refuses, an ``idempotency_key`` `keying` does, or ``echoes`` `echoing` does.
    """
    tool = _tool(spec, asserted=assert_format)
    annotations = _annotations(spec, tool.name)
    compiler = _reader(spec["inputSchema"], asserted=assert_format)
    root = compiler.root
    schemas, sets, required = _names(compiler, root, tool.arguments)
    arguments = tuple(
        Slot(
            tool.name,
            (name,),
            schema,
            compiled(compiler, schema) if sets is None else sets[name],
            required=name in required,
            root=root,
            asserted=assert_format,
        )
        for name, schema in schemas.items()
    )
    output = spec.get("outputSchema")
    results: tuple[Slot, ...] = ()
    returns, declared, out_root = tool.result, None, None
    # valgebra-jsonschema's `read_tool` reads a result exactly where the tool lists an output
    # schema, so the result read stands for the schema listed.
    if tool.result is not None:
        reader, whole = _reader(output, asserted=assert_format), tool.result
        out_root = reader.root
        results = _guaranteed(tool.name, reader, out_root, whole)
        if closed_results:
            shut = closed(output)
            try:
                returns = compiled(Compiler(shut, assert_format=assert_format), shut)
            except Unsupported as refused:
                refused_at(refused, f"tool {tool.name!r}: its output schema read closed")
                raise
            declared, out_root = whole, shut
            results = (replace(results[0], schema=shut, values=returns, root=shut), *results[1:])
    contract = Contract(
        name=tool.name,
        arguments=arguments,
        results=results,
        accepts=tool.arguments,
        returns=returns,
        plain=_plain(root),
        idempotent=_idempotent(annotations),
        hints=_hints(annotations),
        declared=declared,
        schemas=(root, out_root),
        asserted=assert_format,
        refuses=refuses,
        description=_text(spec.get("description")),
        title=_text(spec.get("title")) or _text(annotations.get("title")),
        listing=spec,
    )
    if idempotency_key is not None:
        contract = replace(contract, idempotency_key=keying(contract, idempotency_key))
    if echoes:
        contract = replace(contract, echoes=echoing(contract, echoes))
    return replace(contract, mints=minting(contract, mints)) if mints else contract


def _text(value: object) -> str:
    """Return a listing's words, or none where the value is no text."""
    return value.strip() if isinstance(value, str) else ""


def read_sets(named: Mapping[str, object], *, assert_format: bool = False) -> dict[str, Slot]:
    """Read the sets a library names: the JSON Schema of each, by the name a program tests it by.

    A program tests a value against one as against a tool's argument, `if c1 in
    sets.within_reach:`, a type-case on a set no tool takes (Castagna et al. 2022, §1). Each is a
    slot of `SETS`, so a message writes it as the program does. With ``assert_format``,
    ``format`` is read as an assertion, as the library's contracts read it. Raises `Unsupported`
    naming the set whose schema valgebra-jsonschema refuses to read.
    """
    read = {}
    for name, schema in named.items():
        try:
            values, root = _document(schema, asserted=assert_format)
        except Unsupported as refused:
            refused_at(refused, place(SETS, (name,)))
            raise
        read[name] = Slot(
            SETS,
            (name,),
            root,
            values,
            required=False,
            root=root,
            asserted=assert_format,
        )
    return read


def unshadowed(tools: Iterable[str], sets: Mapping[str, Slot]) -> None:
    """Raise `ValueError` for a tool named as a program reads the ``sets`` a library names off.

    `sets.to` would be both the tool's argument and the library's set.
    """
    if SETS in tools and sets:
        written = place(SETS, (next(iter(sets)),))
        message = (
            f"a tool is named {SETS!r}, and a program reads {written}, a set the library names"
        )
        raise ValueError(message)


def unclashed(
    task: Task, contracts: Mapping[str, object], sets: Mapping[str, Slot] | None = None
) -> None:
    """Raise `ValueError` where ``task`` names a value it starts with as one of ``contracts``.

    A value's source is read by its name: an input's slots carry the input's name where a
    result's carry its tool, and a flow rule names its sources by input or by tool alike. An
    input named as a tool would read as that tool's result. A tool named as the library's
    ``sets`` are read off is refused too (`unshadowed`).
    """
    if sets:
        unshadowed(contracts, sets)
    clash = sorted(set(task.held) & set(contracts))
    if clash:
        msg = f"task {task.name!r} names an input as a tool: {', '.join(clash)}"
        raise ValueError(msg)
    for tool, argument, value in task.constants:
        if tool not in contracts:
            # A tool the caller leaves out, as the planner leaves out one no program needs,
            # takes no call; `fixes` reads the constant against every tool listed.
            continue
        slots = [s for s in getattr(contracts[tool], "arguments", ()) if s.path == (argument,)]
        if not slots:
            written = place(tool, (argument,))
            msg = f"task {task.name!r} fixes {written}, which is no argument of a tool"
            raise ValueError(msg)
        if not slots[0].values.is_valid(value):
            msg = f"task {task.name!r} fixes {place(tool, (argument,))} to a value outside its set"
            raise ValueError(msg)


def fixes(task: Task, contracts: Mapping[str, object]) -> None:
    """Raise `ValueError` where ``task`` fixes an argument of a tool ``contracts`` does not list.

    `unclashed` reads each constant against the tools it is given, which may be some of them. A
    stop on a tool not listed is no fault here: it tolerates what no program over these tools
    meets, as where the task is planned without a tool to learn whether it needs it.
    """
    if missing := sorted({tool for tool, _, _ in task.constants} - set(contracts)):
        msg = f"task {task.name!r} fixes an argument of a tool not listed: {', '.join(missing)}"
        raise ValueError(msg)
    for tool, argument in task.fresh:
        slots = getattr(contracts.get(tool), "arguments", ())
        if not any(slot.path == (argument,) for slot in slots):
            msg = (
                f"task {task.name!r} reads {place(tool, (argument,))} fresh, which is no "
                "argument of a tool"
            )
            raise ValueError(msg)
    unclashed(task, contracts)


def keys_read(spec: Mapping[str, Any], keys: frozenset[str], what: str) -> None:
    """Refuse a key ``spec`` holds and its reader does not read, naming it.

    A rule means what its keys say: a key read past in silence, a misspelled ``only`` or
    ``arguments``, would leave a rule weaker than the one its author wrote.
    """
    unknown = sorted(set(spec) - keys)
    if unknown:
        named = ", ".join(map(repr, unknown))
        message = f"{what}: {named} is no key it reads; it reads {', '.join(sorted(keys))}"
        raise ValueError(message)


#: Whom a rule's state is held for in a proxy: every client together, or each principal apart.
SCOPES = frozenset({"shared", "principal"})


def scope_of(spec: Mapping[str, Any], what: str) -> str:
    """Return the ``scope`` ``spec`` names, ``"shared"`` where absent; refuse any other value."""
    value = spec.get("scope", "shared")
    if value not in SCOPES:
        message = f"{what}: 'scope' is 'shared' or 'principal', not {value!r}"
        raise ValueError(message)
    return value


def reason_of(spec: Mapping[str, Any], what: str) -> str:
    """Return the ``reason`` ``spec`` gives, empty where absent; refuse one that is no text."""
    reason = spec.get("reason", "")
    if not isinstance(reason, str):
        message = f"{what}: 'reason' is a text, not {reason!r}"
        raise TypeError(message)
    return reason


def flag(spec: Mapping[str, Any], key: str, what: str) -> bool:
    """Return the boolean ``spec`` holds at ``key``, false where absent; refuse any other value."""
    value = spec.get(key, False)
    if not isinstance(value, bool):
        message = f"{what}: {key!r} is true or false, not {type(value).__name__}"
        raise TypeError(message)
    return value


def by_name(inputs: Mapping[str, Any]) -> bool:
    """Return whether a task's ``inputs`` map each name to its schema, and are not one schema."""
    return all(isinstance(schema, (dict, bool)) for schema in inputs.values())


def _ends(
    task: str, goals: Sequence[object], stops: Mapping[str, object], *, asserted: bool
) -> tuple[tuple[tuple[Validator[Any], object], ...], tuple[tuple[str, Validator[Any]], ...]]:
    """Return the sets a task's goals and its tolerated stops admit, a refusal naming which one."""
    wanted: list[tuple[Validator[Any], object]] = []
    tolerated: list[tuple[str, Validator[Any]]] = []
    try:
        wanted.extend(_document(schema, asserted=asserted) for schema in goals)
        tolerated.extend(
            (origin, compile_schema(schema, assert_format=asserted))
            for origin, schema in stops.items()
        )
    except Unsupported as refused:
        places = [f"goals[{at}]" for at in range(len(goals))] if len(goals) > 1 else ["goal"]
        places += [f"stops[{origin!r}]" for origin in stops]
        refused_at(refused, f"task {task!r}, {places[len(wanted) + len(tolerated)]}")
        raise
    return tuple(wanted), tuple(tolerated)


def read_task(
    name: str,
    inputs: Mapping[str, object],
    goal: object,
    *,
    stops: Mapping[str, object] | None = None,
    fallbacks: Sequence[object] = (),
    constants: Mapping[str, Mapping[str, Any]] | None = None,
    fresh: Mapping[str, Sequence[str]] | None = None,
    reads: Sequence[str] = (),
    assert_format: bool = False,
) -> Task:
    """Read a task: the schema of each value the agent starts with, and of the goal.

    ``inputs`` maps each input to its schema, or is one object schema of them all, as a tool's
    ``inputSchema`` is. A schema is an object or a boolean, so ``inputs`` holding another value,
    as ``"type": "object"``, ``"type": ["object"]``, a ``$ref``'s text or an ``allOf``'s list
    are, is the one schema, and otherwise the mapping. The one schema lists its names as
    `read_contract` lists a tool's arguments, a root that is a bare ``$ref`` among them: each
    name every record of it holds is an input, read under its root so a reference into its
    ``$defs`` resolves, and each other is named in `Task.optional` and not held.
    ``stops`` maps a tool or an input to the JSON Schema of the whole value a path may stop on
    there. ``fallbacks`` are goals the task accepts where ``goal`` is not reached, in the order
    it prefers them: the task's goal is then the union of all, and the planner returns in the
    first where it can. ``constants`` maps a tool to the JSON value of each argument the task's
    intent fixes, as ``{"confirm_with_user": {"action": "grasp"}}``, and ``fresh`` a tool to the
    arguments whose value is read after the last call before it that may act, as
    ``{"grasp": ["distance"]}``: a place is the pair of a tool and an argument, keyed apart, as a
    tool's name may hold a dot. Either of another shape is a `TypeError`, and an argument both
    fixed and fresh a `ValueError`, since a constant is read at no time. ``reads`` names
    the inputs a program must read before it returns, as the run whose events the task asks;
    one that is no input is a `ValueError`. With
    ``assert_format``, ``format`` is read as an assertion, as `read_contract` reads it. Raises
    `Unsupported` for a schema valgebra-jsonschema refuses to read, naming how ``inputs`` was
    read: as the one schema, or an input by its own.

    A program holds an input by its name, so an input it holds whose name no program spells
    (`program.spelled`) is a `ValueError`: ``class`` is a keyword, ``a-b`` no identifier,
    ``__debug__`` Python's constant, and Python reads a name in its NFKC form, so a capital in
    Fraktur as the plain capital and a name holding the ligature U+FB01 as one spelling ``fi``,
    names a task may hold as well (The Python Language Reference, 3.15, §2.3.4). So is an input
    named as a name the program's language spells, `stop`, `retry` or `ToolError`, as one named
    as a tool is (`unclashed`): a program holding it calls or tests the input's value where it
    spells the language's name, and has no other spelling of that name.
    """
    held = {}
    optional: frozenset[str] = frozenset()
    if not by_name(inputs):
        # The object is compiled whole first, as a tool's `inputSchema` is: a keyword no schema
        # may hold, as a `required` that is no list, is refused, not read as no input.
        try:
            whole = compile_schema(inputs, assert_format=assert_format)
        except Unsupported as refused:
            refused_at(refused, f"task {name!r} reads its inputs as one schema")
            raise
        compiler = _reader(inputs, asserted=assert_format)
        schemas, sets, required = _names(compiler, compiler.root, whole)
        for var in sorted(required):
            _spelled(name, var)
            values = None if sets is None else sets[var]
            slots = _guaranteed(var, compiler, schemas[var], values)
            held[var] = slots if values is None else (replace(slots[0], values=values), *slots[1:])
        optional = frozenset(schemas) - required
    else:
        for var, schema in inputs.items():
            _spelled(name, var)
            try:
                reader = _reader(schema, asserted=assert_format)
                held[var] = _guaranteed(var, reader, reader.root)
            except Unsupported as refused:
                refused_at(refused, f"task {name!r} reads its input {var!r} by its own schema")
                raise
    goals, tolerated = _ends(name, (goal, *fallbacks), stops or {}, asserted=assert_format)
    fixed = [
        (tool, argument, value)
        for tool, values in _by_tool(name, constants, "constants", Mapping).items()
        for argument, value in values.items()
    ]
    read_fresh = tuple(
        (tool, argument)
        for tool, arguments in _by_tool(name, fresh, "fresh", Sequence).items()
        for argument in arguments
    )
    # A constant is written into the program and read at no time, so no call can come after
    # the last one before it that may act: fixed and fresh at once, the task asks for nothing
    # a program can hold. One holding an infinity is none a program's text writes.
    for tool, argument, value in fixed:
        if (found := nonfinite(value)) is not None:
            message = (
                f"task {name!r} fixes {place(tool, (argument,))} to a value holding {found[1]!r}, "
                "which no program writes: a constant is a finite JSON number"
            )
            raise ValueError(message)
        if (tool, argument) in read_fresh:
            message = (
                f"task {name!r}: {place(tool, (argument,))} is fixed to a constant and read fresh, "
                "and a constant is read at no time"
            )
            raise ValueError(message)
    for var in sorted(set(reads) - set(held)):
        named = "an input it does not require" if var in optional else "no input it names"
        message = f"task {name!r}: it reads {var!r}, which is {named}"
        raise ValueError(message)
    return Task(
        name=name,
        held=held,
        goal=goals[0][0] if len(goals) == 1 else union(*(values for values, _ in goals)),
        goal_schema=goals[0][1],
        stops=tolerated,
        preferred=goals if len(goals) > 1 else (),
        constants=tuple(fixed),
        fresh=read_fresh,
        reads=frozenset(reads),
        asserted=assert_format,
        optional=optional,
    )


def _spelled(task: str, var: object) -> None:
    """Raise a `ValueError` naming ``task``'s input ``var`` where no program spells its name.

    Nor may an input hold a name of the program's language (`program.LANGUAGE`). A name Python
    reads as one of them in its NFKC form is no name a program spells already.
    """
    if isinstance(var, str) and spelled(var):
        if var not in LANGUAGE:
            return
        message = f"task {task!r} names an input as a name of the program's language: {var}"
        raise ValueError(message)
    if not isinstance(var, str) or not var.isidentifier():
        why = "which is no Python identifier"
    elif keyword.iskeyword(var):
        why = "which Python reads as a keyword"
    elif var == "__debug__":
        why = "which Python reads as its constant"
    else:
        why = f"which Python reads as {unicodedata.normalize('NFKC', var)!r}"
    message = f"task {task!r}: no program spells its input {var!r}, {why}"
    raise ValueError(message)


def _by_tool(task: str, given: object, key: str, kind: type) -> Mapping[str, Any]:
    """Return ``given``, a mapping of each tool to what ``key`` gives its arguments, or raise.

    What a tool maps to is a ``kind`` of argument names: a mapping to their values, or a list
    of them, never a string, whose characters no argument's name lists. Another shape is a
    `TypeError` naming the key and the tool.
    """
    if given is None:
        return {}
    if not isinstance(given, Mapping):
        msg = f"task {task!r}: {key!r} maps each tool to its arguments, not {type(given).__name__}"
        raise TypeError(msg)
    for tool, arguments in given.items():
        if (
            not isinstance(tool, str)
            or isinstance(arguments, str)
            or not isinstance(arguments, kind)
            or not all(isinstance(argument, str) for argument in arguments)
        ):
            shape = "an object of values" if kind is Mapping else "a list"
            msg = f"task {task!r}: {key!r} maps the tool {tool!r} to its arguments in {shape}"
            raise TypeError(msg)
    return given


def listed(values: Sequence[Any]) -> Validator[Any]:
    """Return the set of JSON values ``values`` lists, as an ``enum`` reads them."""
    try:
        text = json.dumps(list(values))
    except (TypeError, ValueError):
        # A value no JSON text holds is compiled as it stands, or refused.
        return compile_schema({"enum": list(values)})
    return _listed(text)


@functools.lru_cache(maxsize=_TESTS)
def _listed(text: str) -> Validator[Any]:
    """Return the set an ``enum`` of the JSON array ``text`` holds, kept by its text."""
    return compile_schema({"enum": json.loads(text)})


def parting(values: Sequence[Any]) -> Validator[Any] | None:
    """Return a set holding each value Python's ``==`` and JSON's part on against ``values``.

    ``values`` are JSON values, as `json.loads` returns them; another raises `TypeError`.

    The set holds each value Python holds equal to one of ``values`` and JSON does not, or is
    None where no listed value holds a boolean or a number equal to 0 or 1. JSON holds two
    values equal only where they are of one type (JSON Schema 2020-12 Core, §4.2.2). Python
    holds a boolean equal to the number it behaves as, ``True == 1.0`` and ``False == 0`` (The
    Python Language Reference, 3.15, §3.2.4.1, §6.10.1, §6.10.2), at any depth of a list or an
    object, ``[True] == [1]``, and ``in`` a tuple or a list compares by ``==``. On JSON values
    each pair JSON holds equal Python holds equal, so the two part only at a place where one
    value holds a boolean and the other the number it behaves as. The set is each value holding
    the other at such a place of a listed value, less those a listed value equals as JSON does:
    it may hold more than the values the two part on, never fewer. A test narrows the belief of
    the value it reads to the values it holds of (Bertoli et al. 2006, Def. 3.4), and the walk
    narrows by JSON's equality: where the belief meets this set, Python's test may answer
    otherwise than the one the walk read.
    """
    # A text or null holds no boolean and no number, and a key test lists nothing: most tests
    # are answered here, before the values are written to be cached.
    if all(isinstance(value, str) or value is None for value in values):
        return None
    return _parted(json.dumps(list(values)))


@functools.lru_cache(maxsize=_TESTS)
def _parted(text: str) -> Validator[Any] | None:
    """Return `parting`'s set for the JSON array ``text``, kept by its text."""
    values = json.loads(text)
    places = [_holding(path, other) for value in values for path, other in _kinds(value, ())]
    if not places:
        return None
    return compile_schema({"anyOf": places, "not": {"enum": values}})


def _kinds(
    value: Any, path: tuple[str | int, ...]
) -> Iterator[tuple[tuple[str | int, ...], dict[str, Any]]]:
    """Yield each place of ``value`` holding a boolean or a number equal to 0 or 1, and its other.

    The other is the schema of the number a boolean behaves as, or of the boolean a number is.
    """
    if isinstance(value, bool):
        yield path, {"enum": [int(value)]}
    elif isinstance(value, (int, float)) and value in (0, 1):
        yield path, {"const": bool(value)}
    elif isinstance(value, list):
        for at, item in enumerate(value):
            yield from _kinds(item, (*path, at))
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _kinds(item, (*path, key))


def _holding(path: tuple[str | int, ...], schema: dict[str, Any]) -> dict[str, Any]:
    """Return the schema of the values holding a member of ``schema`` at ``path``."""
    for step in reversed(path):
        if isinstance(step, int):
            items = [True] * step + [schema]
            schema = {"type": "array", "minItems": step + 1, "prefixItems": items}
        else:
            schema = {"type": "object", "required": [step], "properties": {step: schema}}
    return schema


def record_of(fields: Mapping[str, Validator[Any]], *, closed: bool) -> Validator[Any]:
    """Return the objects holding every key of ``fields`` as written, each value in its set.

    valgebra's dict display reads a trailing ``?`` as an optional field and strips it, so a
    key ending in one is required through the companion's ``required``, which reads a key as
    written, and spelled optional with a ``?`` appended, which the display strips once. Any
    other key keeps the display valgebra decides most often. ``closed`` admits no other key, as a
    display does; otherwise a clause admits every other key with any value. The records inside the
    fields' sets keep the sets they are given.
    """
    if any(key.endswith("?") for key in fields):
        present = compile_schema({"type": "object", "required": sorted(fields)})
        spelled = {f"{key}?": values for key, values in fields.items()}
        if closed:
            return intersection(present, Validator(spelled))
        return intersection(present, Validator({**spelled, str: anything}))
    if closed:
        return Validator(dict(fields))
    return Validator({**fields, str: anything})


@functools.cache
def having(key: str) -> Validator[Any]:
    """Return the objects holding ``key``, whatever else they hold."""
    return record_of({key: anything}, closed=False)


@functools.lru_cache(maxsize=_PAIRS)
def meet(one: Validator[Any], other: Validator[Any]) -> str:
    """Return valgebra's answer on whether two sets share no value, ``subset`` where proven.

    A library's sets are asked against one another by each search, each task planned over it and
    each verification, so an answer is kept: equal validators denote one set.
    """
    return intersection(one, other).relation_to(nothing)


@functools.lru_cache(maxsize=_PAIRS)
def inside(values: Validator[Any], target: Validator[Any]) -> str:
    """Return valgebra's answer on whether ``values`` lie in ``target``, kept as `meet`'s is."""
    return values.relation_to(target)


@functools.lru_cache(maxsize=_PAIRS)
def emptiness(values: Validator[Any]) -> str:
    """Return valgebra's answer on whether ``values`` hold no value, ``subset`` where proven.

    A verification asks it of the beliefs a program's tests leave, and a program verified again,
    as a critic's repair round verifies it, builds equal ones, so an answer is kept as `meet`'s
    is, apart from the pairs a library's sets are asked in.
    """
    return values.relation_to(nothing)


@functools.lru_cache(maxsize=_TESTS)
def sides(values: Validator[Any], tested: Validator[Any]) -> tuple[Validator[Any], Validator[Any]]:
    """Return what a test on ``values`` leaves in ``tested`` and out of it, kept as `meet` is."""
    return intersection(values, tested), intersection(values, complement(tested))


def apart(one: Validator[Any], other: Validator[Any]) -> bool:
    """Return whether valgebra proves two sets share no value (`meet`)."""
    return meet(one, other) == "subset"


def _built(slots: Sequence[Slot]) -> Any:
    """Return the value holding a member of each innermost slot at its path, or `_UNKNOWN`."""
    outer = {slot.path[:at] for slot in slots for at in range(len(slot.path))}
    built: Any = _UNKNOWN
    for slot in slots:
        if slot.path in outer:
            continue
        known = slot.members()
        if not known:
            return _UNKNOWN
        built = placed(built, slot.path, known[0])
    return built


def placed(value: Any, path: tuple[str, ...], held: Any) -> Any:
    """Return ``value`` with ``held`` at ``path``, each record on the way made where it is none."""
    if not path:
        return held
    record = value if isinstance(value, dict) else {}
    return {**record, path[0]: placed(record.get(path[0]), path[1:], held)}


def _tries(schema: object) -> Iterator[Any]:
    """Yield values ``schema`` may admit: those it names, a range's ends and middle, and edges."""
    if isinstance(schema, dict):
        named = schema.get("enum")
        yield from named if isinstance(named, list) else ()
        if "const" in schema:
            yield schema["const"]
    read = interval(schema)
    if read is not None:
        ends = [at for at in (read.low, read.high) if at is not None]
        for at in ends:
            # A bound with a fraction was read from a float, so a float holds it.
            yield int(at) if at.denominator == 1 else float(at)
        if len(ends) == _ENDS:
            yield int((ends[0] + ends[1]) / 2)
    yield from EDGES


def selecting(path: tuple[str, ...], values: Validator[Any]) -> Validator[Any]:
    """Return the objects whose field at ``path`` lies in ``values``, whatever else they hold."""
    for key in reversed(path):
        values = record_of({key: values}, closed=False)
    return values


def within(path: tuple[str, ...], values: Validator[Any]) -> Validator[Any]:
    """Return the values whose field at ``path``, wherever each key on it is, lies in ``values``.

    Each key is spelled optional with a ``?`` appended, which valgebra's display strips once,
    so a key is read as written; a clause admits every other key with any value.
    """
    for key in reversed(path):
        values = Validator({f"{key}?": values, str: anything})
    return values


def unread(slot: Slot) -> Slot:
    """Return ``slot`` taking any JSON value: what a reading valgebra did not prove leaves."""
    return Slot(
        slot.tool,
        slot.path,
        schema=True,
        values=anything,
        required=slot.required,
        root=slot.root,
        asserted=slot.asserted,
    )


def unread_below(origin: Slot, step: str) -> Slot:
    """Return the slot one ``step`` below ``origin`` taking any JSON value, and present.

    What the walk reads of a field or an element the companion refuses compiled apart: the step
    is there, as the key test or the iteration reading it says, and holds any value.
    """
    return Slot(
        origin.tool,
        (*origin.path, step),
        schema=True,
        values=anything,
        required=True,
        root=origin.root,
        asserted=origin.asserted,
    )


#: The keywords of a schema document whose keys or items name properties: the names a refusal
#: may print, since the document publishes them.
_NAMING = frozenset({"properties", "dependentRequired", "dependentSchemas"})

#: How many failures a refusal lists: the walk stops at the last of them.
_FAILURES_SHOWN = 3


#: The keys a postcondition reads.
_POSTCONDITION_KEYS = frozenset({"after", "when", "read", "with", "shows"})


@dataclass(frozen=True, slots=True)
class Postcondition:
    """What a library declares a call leaves a later read showing.

    Whenever ``after`` returns a result in ``when``, a call to ``read`` made after it, before
    any other call that may act, on the values ``after`` was given at each pair of ``given``,
    returns a value in ``shows``. With ``acted`` the same holds whenever ``after`` acted at
    all, answered with an error or not, so a read outside ``shows`` after its error says it
    did not act: ``shows`` is then the weakest trace any effect of it leaves, a partial one
    included. It is the library's claim about the world, which no contract states and none
    implies (Mansoor et al. 2026, §4.3): the verifier reads it as an assumption, and the
    runner checks one on a returned call on each read it covers.
    """

    after: str
    when: Validator[Any]
    read: str
    #: Each argument of ``read`` and the argument of ``after`` whose value it takes.
    given: tuple[tuple[str, str], ...]
    shows: Validator[Any]
    #: ``when`` and ``shows`` as written, the documents a refusal reads names from.
    schemas: tuple[object, object]
    #: Whether ``format`` in them is read as an assertion, as the library asks.
    asserted: bool = False
    #: Whether the claim holds whenever ``after`` acted, ``"when": "acted"``.
    acted: bool = False

    def field(self, path: tuple[str, ...]) -> Validator[Any]:
        """Return the set the field at ``path`` of a read this covers lies in.

        A value inside ``shows`` carries each field inside the set the ``properties`` of
        ``shows`` give it, read as `field_slot` reads a record's field; below an array's items
        it takes any value. The field is read from the document ``shows`` is compiled from, an
        older draft's upgraded, so a draft-07 ``$ref`` overrides the keywords beside it there as
        in ``shows``.
        """
        shown = _root(self.schemas[1])
        slot = Slot(
            self.read, (), shown, self.shows, required=True, root=shown, asserted=self.asserted
        )
        for key in path:
            if key == ITEM:
                return anything
            slot = field_slot(slot, key)
        return slot.values

    @property
    def name(self) -> str:
        """Return the postcondition as a link names what it rests on."""
        return f"the postcondition of {self.after} on {self.read}"

    def follows(self, tool: str, returned: object) -> bool:
        """Return whether a read is held to this after a call to ``tool`` that ``returned``.

        One claimed of a call that ``acted``, answered with an error or not, holds none: a call
        that returned may not have acted, and whether it did is never seen.
        """
        return not self.acted and tool == self.after and self.when.is_valid(returned)


#: A call that may act and returned: its tool, its arguments and its result.
Acted: TypeAlias = tuple[str, Mapping[str, Any], Any]


def _covers(post: Postcondition, acted: Acted, tool: str, arguments: Mapping[str, Any]) -> bool:
    """Return whether a call to ``tool`` on ``arguments`` reads what ``acted`` left.

    Each argument the claim fixes is equal, as a JSON value, to the one ``acted`` was given.
    """
    after, given, returned = acted
    return (
        tool == post.read
        and post.follows(after, returned)
        and all(
            mine in arguments
            and theirs in given
            and json_key(arguments[mine]) == json_key(given[theirs])
            for mine, theirs in post.given
        )
    )


def unshown(
    postconditions: Iterable[Postcondition],
    acted: Acted,
    tool: str,
    arguments: Mapping[str, Any],
    value: Any,
) -> Iterator[tuple[str, str]]:
    """Yield each postcondition ``value`` lies outside, read by ``tool`` after ``acted``, and how.

    ``acted`` is the last call made before the read that may act.
    """
    for post in postconditions:
        if _covers(post, acted, tool, arguments) and not post.shows.is_valid(value):
            detail = failures(
                post.shows, value, declared(*post.schemas), post.schemas[1], asserted=post.asserted
            )
            yield post.name, f"{tool} returned a value outside {post.name} ({detail})"


def _tool_of(
    spec: Mapping[str, Any], key: str, contracts: Mapping[str, Contract], what: str
) -> str:
    """Return the tool ``spec`` names at ``key`` where ``contracts`` lists it; else raise."""
    tool = spec.get(key)
    if not isinstance(tool, str) or tool not in contracts:
        msg = f"{what}: {tool!r} is no tool listed"
        raise ValueError(msg)
    return tool


def _argument_of(contracts: Mapping[str, Contract], tool: str, name: object, what: str) -> str:
    """Return ``name`` where it is an argument of ``tool``; raise `ValueError` naming it."""
    if not isinstance(name, str) or not any(
        slot.path == (name,) for slot in contracts[tool].arguments
    ):
        msg = f"{what}: {name!r} is no argument of {tool}"
        raise ValueError(msg)
    return name


def read_postcondition(
    spec: Mapping[str, Any], contracts: Mapping[str, Contract], *, assert_format: bool = False
) -> Postcondition:
    """Read one postcondition of a library over the tools ``contracts`` lists.

    ``spec`` holds ``after`` and ``read``, two tools, ``with``, a non-empty object naming
    each argument of ``read`` the claim fixes and the argument of ``after`` whose value it
    takes, ``shows``, a JSON Schema over ``read``'s result, and optionally ``when``, a JSON
    Schema over ``after``'s result, every result where absent, or ``"acted"``, every call of
    ``after`` that acted. A key it does not read, a tool not listed and a ``with`` naming no
    argument are a `ValueError`, and a ``when`` or ``shows`` that is no schema a `TypeError`.
    """
    what = f"postcondition of {spec.get('after')!r} on {spec.get('read')!r}"
    keys_read(spec, _POSTCONDITION_KEYS, what)
    after, read = _tool_of(spec, "after", contracts, what), _tool_of(spec, "read", contracts, what)
    pairs = spec.get("with")
    if not isinstance(pairs, dict) or not pairs:
        msg = f"{what}: 'with' names each argument of {read} and the argument of {after} it takes"
        raise ValueError(msg)
    given = tuple(
        (_argument_of(contracts, read, mine, what), _argument_of(contracts, after, theirs, what))
        for mine, theirs in pairs.items()
    )
    when, shows = spec.get("when", True), spec.get("shows")
    acted = when == "acted"
    if acted:
        when = True
    for key, schema in (("when", when), ("shows", shows)):
        if not isinstance(schema, dict | bool):
            msg = f"{what}: {key!r} is a JSON Schema, not {type(schema).__name__}"
            raise TypeError(msg)
    sets: list[Validator[Any]] = []
    try:
        sets.extend(compile_schema(one, assert_format=assert_format) for one in (when, shows))
    except Unsupported as refused:
        refused_at(refused, f"{what}, {('when', 'shows')[len(sets)]!r}")
        raise
    met, shown = sets
    return Postcondition(
        after,
        met,
        read,
        given,
        shown,
        (when, shows),
        assert_format,
        acted,
    )


def declared(*roots: object) -> frozenset[str]:
    """Return every property name the schema documents ``roots`` declare."""
    names: set[str] = set()
    stack = list(roots)
    while stack:
        node = stack.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                # A value of no kind that holds a schema, or a name, is left where it stands.
                if isinstance(value, dict):
                    if key in _NAMING:
                        names.update([name for name in value if isinstance(name, str)])
                    stack.append(value)
                elif isinstance(value, list):
                    if key == "required":
                        names.update([name for name in value if isinstance(name, str)])
                    else:
                        stack.append(value)
        elif isinstance(node, list):
            stack.extend(node)
    return frozenset(names)


class Failure(NamedTuple):
    """Where a value lies outside a set, as a refusal may name it to whoever made the call."""

    #: The path to the value refused, each key ``names`` does not hold None: withheld, as no key
    #: the contract declares is, ``*`` among them.
    path: tuple[str | int | None, ...]
    #: The keyword of the schema that refuses the value there, where one is found.
    keyword: str | None
    #: The keyword's location in the schema, a JSON pointer, `/properties/run_id/type`, as
    #: valgebra-jsonschema's `located` writes it, where one is found.
    location: str | None
    #: Valgebra's code for the failure.
    code: str
    #: What the keyword asks for, as the schema writes it, where it is one of `_BOUNDS` and short.
    bound: str | None = None


#: The keywords a refusal names with their own value: a bound, a type, a format, the values listed.
#: Any other holds a schema, or a `pattern`, a program to read.
_BOUNDS = frozenset(
    {
        *("type", "format", "const", "enum", "multipleOf"),
        *("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"),
        *("minLength", "maxLength", "minItems", "maxItems", "minProperties", "maxProperties"),
    }
)
#: The most characters of a keyword's value a refusal writes.
_BOUND_SHOWN = 80


#: The most keywords' values kept beside a compiler: a recursive schema has no end of locations.
_BOUNDS_KEPT = 64
#: What names the keyword a failure breaks, and what the keywords found ask for, by location.
_Locator = tuple[Compiler, dict[str, str | None], bool]

#: The keywords a value meets by one schema of several, as Python writes a contract's keys.
_IF, _ANY_OF, _ONE_OF = "'if':", "'anyOf':", "'oneOf':"


def _locator(schema: object, compiler: Compiler) -> _Locator:
    """Return what names the failures of ``schema``, a document's root, by ``compiler``."""
    # Python writes a contract in fewer steps than `json`, and a text that quotes a keyword as a
    # key asks for the whole report alone, which names every failure as well.
    text = repr(schema)
    return compiler, {}, _IF in text or _ANY_OF in text or _ONE_OF in text


def _bound(locator: _Locator, keyword: str | None, location: Any) -> str | None:
    """Return the value of the keyword at ``location`` as JSON, a type or a format as its name.

    It is the contract's, which the tool's listing shows whoever makes the call, and nothing of the
    call, so it is kept by its location. One longer than `_BOUND_SHOWN` is left to the listing.
    """
    if keyword not in _BOUNDS:
        return None
    compiler, bounds, _ = locator
    if location not in bounds:
        if len(bounds) == _BOUNDS_KEPT:
            bounds.clear()
        # A keyword stands in the schema object its location names.
        holder: Any = compiler.at(location)
        value = holder[keyword]
        named = keyword in ("type", "format") and isinstance(value, str)
        written = value if named else json.dumps(value)
        bounds[location] = written if len(written) <= _BOUND_SHOWN else None
    return bounds[location]


def failed(
    values: Validator[Any],
    value: object,
    names: frozenset[str],
    schema: object = None,
    *,
    asserted: bool = False,
) -> Iterator[Failure]:
    """Yield where ``value`` lies outside ``values``: its first failures, at most three.

    The failures are the first valgebra's full report holds, in its order, and the walk stops there,
    unless ``schema`` writes a union or a condition: how many follow is not counted, so a value
    failing a thousand times costs its refusal no more than one failing three. Each is named by the
    keyword of ``schema``, the document ``values`` is compiled from, an older draft read upgraded as
    `compile_schema` reads it, that refuses the value at its path, and that keyword's location, as a
    validator's output names an error (JSON Schema 2020-12 Core, §12.3) and valgebra-jsonschema's
    ``located`` and ``failures`` find it, ``asserted`` reading ``format`` as ``values`` does; and by
    valgebra's code, the only name where none is found, as with no ``schema``. An integer's bound
    fails in valgebra as a union of two kinds, which its code names and ``minimum`` does not. The
    value is never given, nor a key ``names`` does not hold, which the path holds as None: a refusal
    reaches whoever made the call, and a value outside its contract, or a key it chose, would reach
    them through it.
    """
    return _failed(values, value, names, _locator(schema, _reader(schema, asserted=asserted)))


def _failed(
    values: Validator[Any], value: object, names: frozenset[str], locator: _Locator
) -> Iterator[Failure]:
    """Yield `failed`'s failures, each keyword named by ``locator``.

    A failure under a union or a condition is told by the branch whose every failure is reported,
    and by the side its value picks (JSON Schema 2020-12 Core, §10.2.2), so the whole report is
    read. A tag no branch lists is told by the union. No other keyword needs more than the failure.
    """
    compiler, _, sided = locator
    try:
        values.validate(value, limit=None if sided else _FAILURES_SHOWN)
    except ValidationError as error:
        if sided:
            told = compiler.failures(error, value, limit=_FAILURES_SHOWN)
        else:
            told = [compiler.located(failure, value) for failure in error.errors]
        for one in told:
            found: Any = one
            keyword, location = found.get("keyword"), found.get("keywordLocation")
            bound = _bound(locator, keyword, location)
            yield Failure(_named(found["path"], names), keyword, location, found["code"], bound)


def failures(
    values: Validator[Any],
    value: object,
    names: frozenset[str],
    schema: object = None,
    *,
    asserted: bool = False,
) -> str:
    """Return where ``value`` lies outside ``values``, each of `failed`'s lines once.

    A line is a failure's path and its keyword, or valgebra's code where none is found, as
    ``items[0].*: type string``. A bound, a type, a format and the values listed follow their
    keyword, the contract's own and no value a rule admits (Zhou 2026, §4.2). Each step is written
    as a program reads it (`valgebra_planning.program.member`), an index as ``[0]``, and a withheld
    key as a bare ``*``, as python-jsonschema writes a path, quoting each step that is no identifier
    (`ValidationError.json_path`): ``a.b``, ``["a.b"]``, ``[""]`` and ``["*"]`` are four paths,
    and a withheld key is none of them. Two failures that read alike, as two keys withheld, are
    one line.
    """
    return _written(failed(values, value, names, schema, asserted=asserted))


def _written(found: Iterator[Failure]) -> str:
    """Return the line `failures` writes of the failures ``found``."""
    lines = (
        f"{_where(one.path)}{one.keyword or one.code}{'' if one.bound is None else f' {one.bound}'}"
        for one in found
    )
    return "; ".join(dict.fromkeys(lines)) or "no failure valgebra names"


def _named(path: object, names: frozenset[str]) -> tuple[str | int | None, ...]:
    """Return a failure's ``path``, each key ``names`` does not hold None."""
    steps = path if isinstance(path, tuple) else ()
    return tuple(
        [
            step if isinstance(step, int) or (isinstance(step, str) and step in names) else None
            for step in steps
        ]
    )


def _where(path: tuple[str | int | None, ...]) -> str:
    """Return a failure's path written for a refusal, a colon after it where it is not empty."""
    written = "".join(
        [
            f"[{step}]" if isinstance(step, int) else ".*" if step is None else member(step)
            for step in path
        ]
    )
    return f"{written.removeprefix('.')}: " if written else ""
