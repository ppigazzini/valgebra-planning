"""A program of tool calls and type tests, and its text.

A program is a block: calls, each binding arguments to references or to constants and naming
its result, then one ending. A return hands a reference back, a stop marks a value the program
does not cover, and a test branches on whether a reference lies in a tool's argument or in a set
the library names, each branch a block of its own. A reference is a variable and a path of fields
below it, ``c1.order.status``; a constant is a JSON value, ``"delivered"``.

The text reads as Python, so a program written elsewhere in that form is read back by
`valgebra_planning.critic`.
"""

from __future__ import annotations

import json
import keyword
import re
import unicodedata
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, NamedTuple

__all__ = [
    "Block",
    "Branch",
    "Call",
    "Const",
    "For",
    "Next",
    "Ref",
    "Return",
    "Stop",
    "alias",
    "member",
    "place",
    "render",
    "steps",
]


#: How many names keep how a program writes them: a program writes a few names many times.
_NAMES = 1024


@lru_cache(maxsize=_NAMES)
def spelled(name: str) -> bool:
    """Return whether Python spells ``name``: an identifier, no keyword, that it reads unchanged.

    Python reads an identifier in its NFKC form, so a name in another form, as one holding the
    ligature U+FB01, would be read as another name. An ASCII name is in that form. ``__debug__``
    is a constant no assignment may name (The Python Standard Library, 3.15, Built-in
    Constants), so Python refuses it as a keyword argument or a parameter, and reads its constant
    where a program writes it as a value or a call.
    """
    return (
        name.isidentifier()
        and not keyword.iskeyword(name)
        and name != "__debug__"
        and (name.isascii() or unicodedata.normalize("NFKC", name) == name)
    )


#: The first code point past the Basic Multilingual Plane.
_ASTRAL = 0x10000


def quoted(name: str) -> str:
    """Return ``name`` as the Python string literal a program writes it as.

    JSON escapes a character past the Basic Multilingual Plane as two surrogates, which a Python
    literal reads as two characters and not as the one: such a name is written by `repr`.
    """
    return json.dumps(name) if all(ord(char) < _ASTRAL for char in name) else repr(name)


def printable(text: str) -> str:
    """Return ``text`` as one line of a screen: a character that is not printable is its escape.

    A server names its tools, and a name may hold the codes that clear a screen, end its line or
    turn the order it is read in.
    """
    if text.isprintable():
        return text
    return "".join(char if char.isprintable() else json.dumps(char)[1:-1] for char in text)


@lru_cache(maxsize=_NAMES)
def member(name: str) -> str:
    """Return how a program writes the field or the argument ``name`` after what holds it.

    A name Python spells follows a dot, ``.to``, and any other is subscripted by the literal a
    program writes it as (`quoted`), ``["from"]``, ``["a.b"]`` or ``[""]``: a step written so
    starts with ``.`` or ``[`` and ends where its name does, so a path written a step at a time
    reads back as its steps.
    """
    return f".{name}" if spelled(name) else f"[{quoted(name)}]"


@lru_cache(maxsize=_NAMES)
def _written(path: tuple[str, ...]) -> str:
    """Return how a program writes ``path`` after what holds it: each field or key in turn."""
    return "".join(map(member, path))


class Ref(NamedTuple):
    """A variable, and the fields below it: ``c1.order.status`` is ``c1`` at ``order.status``.

    A named tuple: a search keys on references at every step, and the interpreter hashes and
    compares a tuple without calling Python code.
    """

    variable: str
    path: tuple[str, ...] = ()

    def __str__(self) -> str:
        """Return the reference as a program writes it, a key no attribute names subscripted.

        A key that is no Python identifier, or is a keyword, as `a-b` or `class`, reads back only
        as a subscript, `x["a-b"]`, the form the critic reads it in. The fields are read off the
        tuple at once, which the interpreter does in fewer steps than reading each by its name.
        """
        variable, path = self
        return variable + _written(path) if path else variable


@dataclass(frozen=True, slots=True)
class Const:
    """A JSON value written into a call, held as its JSON text so a program stays hashable."""

    text: str

    @staticmethod
    def of(value: Any) -> Const:
        """Return the constant ``value``, a JSON value."""
        return Const(json.dumps(value, sort_keys=True))

    @property
    def value(self) -> Any:
        """Return the value the constant holds."""
        return json.loads(self.text)

    def __str__(self) -> str:
        return repr(self.value)


@dataclass(frozen=True, slots=True)
class Call:
    """Call ``tool``, each argument bound to a reference or a constant, the result ``result``.

    A tool may answer with an error. ``retry`` makes the call again until it succeeds, which
    only a tool that is read-only or idempotent allows; ``on_error`` is the block run instead
    of the rest, where the result is never bound.
    """

    tool: str
    bindings: tuple[tuple[str, Ref | Const], ...]
    result: str
    retry: bool = False
    on_error: Block | None = None
    #: The line of the program's text the statement stands on, 1 the first, as `read_program`
    #: reads it; 0 where no text was read. Two programs that differ in it alone are one program.
    line: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Return:
    """Hand back the value of a reference: the task's goal must hold it."""

    ref: Ref
    #: The line of the program's text the statement stands on, 1 the first, as `read_program`
    #: reads it; 0 where no text was read. Two programs that differ in it alone are one program.
    line: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Stop:
    """End a path the program does not cover; ``ref`` is the value left uncovered there."""

    ref: Ref
    #: The line of the program's text the statement stands on, 1 the first, as `read_program`
    #: reads it; 0 where no text was read. Two programs that differ in it alone are one program.
    line: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Branch:
    """Branch on whether ``ref`` lies in a set: a tool's argument, a set the library names, or more.

    With ``key`` set the set is every object holding that key, and the branch where it holds
    reads the fields the key opens. With ``tool`` empty the set is ``values``, read as a JSON
    Schema ``enum``: ``1`` and ``1.0`` are one value there. Otherwise it is the argument
    ``argument`` of ``tool``, or, with `SETS` for ``tool`` in a library naming sets, the set it
    names ``argument``: ``c1 in sets.within_reach``.

    ``then`` runs where ``ref`` lies in the set, and ``otherwise`` where it does not. With
    ``negated`` set the program writes the test negated, ``ref not in ...`` or ``ref != ...``,
    so it writes ``then`` as its ``else`` and ``otherwise`` as its ``if``'s body, and a place
    names each side as the program writes it.
    """

    ref: Ref
    tool: str
    argument: str
    then: Block
    otherwise: Block
    values: tuple[Any, ...] = ()
    key: str = ""
    negated: bool = False
    #: The line of the program's text the statement stands on, 1 the first, as `read_program`
    #: reads it; 0 where no text was read. Two programs that differ in it alone are one program.
    line: int = field(default=0, compare=False)

    @property
    def written(self) -> tuple[tuple[Block, bool, str], tuple[Block, bool, str]]:
        """Return each side in the order the program writes it, the `if` body first.

        Each is the side's block, whether ``ref`` lies in the set there, and its name, ``then``
        or ``else``.
        """
        inside, outside = (self.then, True), (self.otherwise, False)
        first, second = (outside, inside) if self.negated else (inside, outside)
        return (*first, "then"), (*second, "else")

    @property
    def against(self) -> str:
        """Return the set as a program writes it."""
        if self.tool:
            return slot(self.tool, self.argument)
        # Each value as a Python literal, as a call writes a constant, so the test reads back.
        return "(" + "".join(f"{v!r}, " for v in self.values).rstrip(" ") + ")"


class Next:
    """End one iteration of a loop's body.

    It holds nothing, so each is equal to any other. A plain class: a dataclass has its methods
    written and compiled at every import, which costs more than the three it needs.
    """

    __slots__ = ()

    def __eq__(self, other: object) -> bool:
        """Return whether ``other`` ends an iteration too."""
        return isinstance(other, Next)

    def __hash__(self) -> int:
        """Return the hash each one has."""
        return hash(Next)

    def __repr__(self) -> str:
        """Return the call that builds one."""
        return "Next()"


#: What opens the reference a loop over `range` reads: no name Python spells holds a `(`.
_COUNTED = "range("


def counting(times: int) -> Ref:
    """Return the reference a loop of ``times`` iterations reads, written ``range(times)``."""
    return Ref(f"{_COUNTED}{times})")


def counted(ref: Ref) -> int:
    """Return how many times a loop reading ``ref`` runs, or 0 where it reads an array held."""
    name = ref.variable
    return int(name[len(_COUNTED) : -1]) if name.startswith(_COUNTED) else 0


@dataclass(frozen=True, slots=True)
class For:
    """Run ``body`` once for each item of the array ``ref`` holds, named ``item``; then ``after``.

    A loop over `range` reads no value the program holds: its reference is `counting`'s, and its
    items are the whole numbers from 0 up to its ``times``.

    What the loop binds, its item and the body's calls, is scoped to its iteration: the next
    iteration and ``after`` read nothing of it. Python scopes no name to an iteration, so
    `valgebra_planning.critic.read_program` refuses a text binding a name read past the
    iteration binding it, where the two would part.
    """

    ref: Ref
    item: str
    body: Block
    after: Block
    #: The line of the program's text the statement stands on, 1 the first, as `read_program`
    #: reads it; 0 where no text was read. Two programs that differ in it alone are one program.
    line: int = field(default=0, compare=False)

    @property
    def times(self) -> int:
        """Return how many times a loop over `range` runs its body, and 0 for one over an array."""
        return counted(self.ref)


@dataclass(frozen=True, slots=True)
class Block:
    """Calls in order, then one ending; a loop's body ends in `Next`."""

    calls: tuple[Call, ...]
    end: Return | Stop | Branch | For | Next


def place(tool: str, path: tuple[str, ...]) -> str:
    """Return how a message names the place ``path`` of ``tool``: as a program writes it.

    A place is the pair of a tool and a path, an argument and the fields below it or a field of
    the result, and no text is split back into one. A message writes the tool by its alias and
    each step as a reference writes a field, one Python does not spell subscripted: ``send.to``,
    ``send["from"]``. MCP allows a tool's name a dot (MCP 2026-07-28, server/tools), so the
    argument ``c`` of a tool ``a.b`` is ``a_b.c`` and the argument ``b.c`` of ``a`` is
    ``a["b.c"]``: a step holding a dot is subscripted, and `aliases` refuses two tools of one
    library that one alias spells, so two places of a library are written apart.
    """
    return alias(tool) + _written(path)


def slot(tool: str, argument: str) -> str:
    """Return how a program's test names the argument ``argument`` of ``tool`` (`place`)."""
    return place(tool, (argument,))


#: The names a program's language spells beside the tools: `stop` ends a path, `retry` calls a
#: read-only or idempotent tool again, `ToolError`, the preamble's class, is what a handler
#: tests a tool's error against, and `range` gives a loop its count.
LANGUAGE = frozenset({"stop", "retry", "ToolError", "range"})

#: The name a program reads a library's sets off, as `sets.within_reach`. Only a library naming
#: sets takes it, so a tool named so is refused there alone.
SETS = "sets"

#: The names a program and its stubs bind beside the tools: the language's own, the typing names
#: the preamble imports, and the builtins a stub's hints read.
BOUND = LANGUAGE | {"Any", "Literal", "str", "int", "float", "bool", "list", "dict"}


@lru_cache(maxsize=_NAMES)
def alias(name: str) -> str:
    """Return the identifier a program calls a tool by: its name, where Python spells one.

    MCP allows a tool's name dots and hyphens, and a proxy may prefix one with its server's
    (MCP 2026-07-28, server/tools), so ``g1.grasp`` and ``get-run`` name tools no Python call
    spells. Such a name is called by an alias: each character outside ``[A-Za-z0-9_]`` written
    ``_``, a leading digit taking a leading ``_``, and a keyword or ``__debug__`` a trailing
    ``_``, as ``g1_grasp``, ``get_run``, ``class_`` and ``__debug___``. A name the program or
    its stubs bind beside the tools (`BOUND`) takes a trailing ``_`` too: a tool named ``stop``
    would read as the language's stop, and one named ``Literal`` would shadow the stubs' own.
    """
    if spelled(name) and name not in BOUND:
        return name
    written = re.sub(r"[^A-Za-z0-9_]", "_", name)
    if not written or written[0].isdigit():
        written = "_" + written
    # What is left is an identifier of ASCII alone, so Python spells it but for a keyword or
    # `__debug__`.
    return written + "_" if not spelled(written) or written in BOUND else written


def aliases(names: Iterable[str]) -> dict[str, str]:
    """Return each tool's name by the alias a program calls it by; collisions are a `ValueError`.

    Two names one alias spells, or an alias spelling another tool's own name, would make one
    call read as two tools, so the library is refused naming both.
    """
    named: dict[str, str] = {}
    listed = set(names)
    for name in sorted(listed):
        written = alias(name)
        other = named.get(written) or (written if written != name and written in listed else None)
        if other is not None:
            message = f"tools {other!r} and {name!r} are both called {written!r} in a program"
            raise ValueError(message)
        named[written] = name
    return named


def named(block: Block, names: Mapping[str, str]) -> Block:
    """Return ``block`` with each tool an alias calls written by its name (`aliases`)."""
    moved = {written: name for written, name in names.items() if written != name}
    return _named(block, moved) if moved else block


def _named(block: Block, names: Mapping[str, str]) -> Block:
    calls = tuple(
        replace(
            call,
            tool=names.get(call.tool, call.tool),
            on_error=None if call.on_error is None else _named(call.on_error, names),
        )
        for call in block.calls
    )
    end = block.end
    if isinstance(end, Branch):
        end = replace(
            end,
            tool=names.get(end.tool, end.tool),
            then=_named(end.then, names),
            otherwise=_named(end.otherwise, names),
        )
    elif isinstance(end, For):
        end = replace(end, body=_named(end.body, names), after=_named(end.after, names))
    return Block(calls, end)


def _passed(bindings: Iterable[tuple[str, Ref | Const]]) -> str:
    """Return a call's arguments as a program writes them.

    An argument Python does not spell, as ``from`` or ``reply-to``, is no keyword of a call, and
    is passed by its name in a dictionary unpacked into it: ``send(to=to, **{"from": sender})``.
    """
    passed: list[str] = []
    run: list[str] = []
    for name, ref in bindings:
        if not spelled(name):
            run.append(f"{quoted(name)}: {ref}")
            continue
        if run:
            passed.append("**{" + ", ".join(run) + "}")
            run = []
        passed.append(f"{name}={ref}")
    if run:
        passed.append("**{" + ", ".join(run) + "}")
    return ", ".join(passed)


#: What a walk writing a program reads of it: the names it holds, and the aliases it calls.
_Found = tuple[set[str], set[str]]


def render(block: Block, indent: str = "", *, held: Iterable[str] = ()) -> str:
    """Return the program as Python-like text, one step a line.

    A tool is called by its alias, and off the tools module, ``tools.a_b(...)``, where the alias
    is a name the program holds: one it binds or reads, or one of ``held``, as a task's inputs,
    which a program of no function holds by their names. Python would call the value the bare
    name holds, and reads the module's attribute off the module, which no binding changes.

    Raises `TypeError` for anything but a `Block`: a plan with no program holds None.
    """
    if not isinstance(block, Block):
        message = f"render takes a program, a Block, not {type(block).__name__}"
        raise TypeError(message)
    names = {unicodedata.normalize("NFKC", name) for name in held}
    called: set[str] = set()
    lines: list[str] = []
    _rendered(block, indent, lines, frozenset(), (names, called))
    if called.isdisjoint(names):
        return "\n".join(lines)
    # An alias the program holds a name of, which few programs write: it is written again, each
    # call of it off the module, and the names read again are dropped.
    lines.clear()
    _rendered(block, indent, lines, frozenset(names), (set(), set()))
    return "\n".join(lines)


def _rendered(
    block: Block, indent: str, lines: list[str], names: frozenset[str], found: _Found
) -> None:
    """Add ``block``'s lines as `render` writes them, each alias among ``names`` off the module.

    Each name the block binds or reads, at any depth, goes into ``found``'s first set, and each
    alias it calls into its second: one walk writes the program and reads its names.
    """
    held, aliases = found
    start = len(lines)
    for call in block.calls:
        called = alias(call.tool)
        held.add(call.result)
        aliases.add(called)
        for _, ref in call.bindings:
            if isinstance(ref, Ref):
                held.add(ref.variable)
        if called in names:
            called = f"tools.{called}"
        made = f"{called}({_passed(call.bindings)})"
        line = f"{call.result} = " + (f"retry({made})" if call.retry else made)
        if call.on_error is None:
            lines.append(f"{indent}{line}")
        else:
            lines += [f"{indent}try:", f"{indent}    {line}", f"{indent}except ToolError:"]
            _rendered(call.on_error, indent + "    ", lines, names, found)
    _ending(block.end, indent, lines, names, found, start)


def _ending(
    end: Return | Stop | Branch | For | Next,
    indent: str,
    lines: list[str],
    names: frozenset[str],
    found: _Found,
    start: int,
) -> None:
    """Add the lines of a block's ``end`` as `_rendered` does, the block's own from ``start``."""
    if isinstance(end, Next):
        # A body Python reads holds a statement, and a block holding none but its end has none.
        if len(lines) == start:
            lines.append(f"{indent}pass")
        return
    held, aliases = found
    held.add(end.ref.variable)
    if isinstance(end, Return):
        lines.append(f"{indent}return {end.ref}")
    elif isinstance(end, Stop):
        lines.append(f"{indent}stop({end.ref})")
    elif isinstance(end, For):
        held.add(end.item)
        lines.append(f"{indent}for {end.item} in {end.ref}:")
        _rendered(end.body, indent + "    ", lines, names, found)
        _rendered(end.after, indent, lines, names, found)
    else:
        against = end.against
        if end.tool:
            aliases.add(alias(end.tool))
            if alias(end.tool) in names:
                against = f"tools.{against}"
        among = "not in" if end.negated else "in"
        tested = (
            f"{quoted(end.key)} {among} {end.ref}" if end.key else f"{end.ref} {among} {against}"
        )
        first, second = (end.otherwise, end.then) if end.negated else (end.then, end.otherwise)
        lines.append(f"{indent}if {tested}:")
        _rendered(first, indent + "    ", lines, names, found)
        lines.append(f"{indent}else:")
        _rendered(second, indent + "    ", lines, names, found)


def sided(branch: Branch, then: Block, otherwise: Block, ref: Ref | None = None) -> Branch:
    """Return ``branch`` with ``then`` and ``otherwise`` as its sides, and ``ref`` where given.

    Built by position: `dataclasses.replace` reads each field by name, which costs a planner's
    rewrite of a program more than its search does.
    """
    return Branch(
        branch.ref if ref is None else ref,
        branch.tool,
        branch.argument,
        then,
        otherwise,
        branch.values,
        branch.key,
        branch.negated,
        branch.line,
    )


def steps(block: Block) -> int:
    """Return the calls and tests on the longest path of a program, error paths included."""
    end = block.end
    below = 1 + max(steps(end.then), steps(end.otherwise)) if isinstance(end, Branch) else 0
    if isinstance(end, For):
        below = 1 + steps(end.body) + steps(end.after)
    longest = len(block.calls) + below
    for at, call in enumerate(block.calls, start=1):
        if call.on_error is not None:
            longest = max(longest, at + steps(call.on_error))
    return longest


def renumber(block: Block, first: int = 1) -> Block:
    """Return the program with its results named ``c`` and a number, from ``first`` along each path.

    Two branches that differ only in the names of their results read the same once both are
    numbered from where they start.
    """
    return _renumber(block, {}, first)


def _renamed(ref: Ref, names: dict[str, str]) -> Ref:
    return Ref(names.get(ref.variable, ref.variable), ref.path)


def _renumber(block: Block, names: dict[str, str], first: int) -> Block:
    names = dict(names)
    calls = []
    for at, call in enumerate(block.calls, start=first):
        bindings = tuple(
            (name, ref if isinstance(ref, Const) else _renamed(ref, names))
            for name, ref in call.bindings
        )
        on_error = None if call.on_error is None else _renumber(call.on_error, names, at)
        names[call.result] = f"c{at}"
        calls.append(Call(call.tool, bindings, names[call.result], call.retry, on_error))
    after = first + len(calls)
    end = block.end
    if isinstance(end, Return):
        ending: Return | Stop | Branch | For | Next = Return(_renamed(end.ref, names))
    elif isinstance(end, Stop):
        ending = end if end.ref.variable not in names else Stop(_renamed(end.ref, names))
    elif isinstance(end, Next):
        ending = end
    elif isinstance(end, For):
        body, rest = _renumber(end.body, names, after), _renumber(end.after, names, after)
        ending = For(_renamed(end.ref, names), end.item, body, rest)
    else:
        ending = sided(
            end,
            _renumber(end.then, names, after),
            _renumber(end.otherwise, names, after),
            _renamed(end.ref, names),
        )
    return Block(tuple(calls), ending)
