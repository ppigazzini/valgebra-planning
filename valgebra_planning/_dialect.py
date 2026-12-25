r"""A pattern as Python's `re` reads it, written in ECMA-262's dialect where the two agree.

Progent's runtime checks a privilege policy with python-jsonschema, whose ``pattern`` is
`re.search`, and matches a string restriction with `re.match`, both in Python's dialect
(Shi et al. 2025, §7); valgebra-jsonschema reads a pattern in ECMA-262's under the ``u`` flag
(JSON Schema 2020-12 Core, §6.4). The two read alike the constructs that section asks authors
to keep to, characters, classes, quantifiers, groups and alternation, but for two: Python's
``$`` matches before a final line feed too, and its ``.`` every character but a line feed.
`python_pattern` reads a pattern of those constructs and writes it in ECMA-262's dialect with
Python's meaning, ``.`` as ``[^\n]`` and a ``$`` ending a branch as ``\n?$``, which consumes
the line feed where nothing can follow it. A pattern holding any other construct is left
unread: ``\d``, ``\w``, ``\s`` and ``\b``, which Python reads over Unicode's tables of the
interpreter running it; a ``$`` something may follow; a lookaround, a named group, a
backreference or a flag; and each form one of the dialects refuses or reads apart, as ``[]a]``,
or Python warns may change meaning, as ``[a--b]``.

The module decides nothing about sets: valgebra-jsonschema reads each pattern it writes.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

#: The characters ECMA-262 gives a pattern's syntax: each is itself in both dialects only escaped.
_SYNTAX = frozenset("^$\\.*+?()[]{}|")
#: The escapes of a control character both dialects read alike, by the code point each is.
_CONTROLS = {"t": 0x9, "n": 0xA, "v": 0xB, "f": 0xC, "r": 0xD}
_HEX = frozenset("0123456789abcdefABCDEF")
#: Python refuses a count from this one on ("the repetition number is too large").
_MAX_COUNT = 4_294_967_295
_COUNT = re.compile(r"\{(?P<low>[0-9]+)(?:,(?P<high>[0-9]*))?\}")
#: The pairs Python warns of inside a class, as set operations a later release may read.
_SET_OPERATIONS = ("--", "&&", "||", "~~")

#: The keywords holding one schema, those holding a list of them, and those mapping names to
#: them, ``dependencies`` mapping a name to a schema or to names: every place a schema object of
#: a document asserts at.
_SCHEMA_ONE = frozenset(
    {
        "additionalProperties",
        "items",
        "contains",
        "propertyNames",
        "not",
        "if",
        "then",
        "else",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_SCHEMA_LISTS = frozenset({"allOf", "anyOf", "oneOf", "prefixItems"})
_SCHEMA_MAPS = frozenset(
    {"properties", "patternProperties", "$defs", "definitions", "dependentSchemas", "dependencies"}
)
#: Each of them by what its value holds, one lookup where three sets would take three.
_SCHEMA_PLACES: Mapping[str, type] = (
    dict.fromkeys(_SCHEMA_ONE, object) | dict.fromkeys(_SCHEMA_LISTS, list)
) | dict.fromkeys(_SCHEMA_MAPS, dict)

#: The surrogates, which ECMA-262 under ``u`` pairs and Python reads one by one.
_SURROGATES = range(0xD800, 0xE000)


class _ApartError(Exception):
    """A construct the two dialects read apart, or one `python_pattern` does not read."""


class _Reader:
    """A pattern read from its start, each construct written as it is read."""

    def __init__(self, pattern: str) -> None:
        self.pattern = pattern
        self.at = 0

    def peek(self, ahead: int = 0) -> str:
        """Return the character ``ahead`` of the one read next, or ``""`` past the end."""
        return self.pattern[self.at + ahead : self.at + ahead + 1]

    def alternatives(self) -> tuple[str, bool]:
        r"""Read alternatives up to a closing parenthesis or the end.

        Return them written, and whether a ``$`` ends one: written as ``\n?$``, it holds only
        where nothing follows the alternatives, which their reader checks.
        """
        written, ends = [], False
        while True:
            text, end = self.sequence()
            written.append(text)
            ends = ends or end
            if self.peek() != "|":
                return "|".join(written), ends
            self.at += 1

    def sequence(self) -> tuple[str, bool]:
        """Read terms up to ``|``, ``)`` or the end; return them and whether ``$`` ends them."""
        written, end = [], False
        while self.peek() not in ("", "|", ")"):
            if end:
                raise _ApartError
            text, end = self.term()
            written.append(text)
        return "".join(written), end

    def term(self) -> tuple[str, bool]:
        """Read an anchor, or an atom and its quantifier."""
        if self.peek() == "$":
            self.at += 1
            return "\\n?$", True
        if self.peek() == "^":
            self.at += 1
            return "^", False
        text, end = self.atom()
        counted = self.quantifier()
        if counted and end:
            raise _ApartError
        return text + counted, end

    def atom(self) -> tuple[str, bool]:
        """Read a character, an escape, a class, ``.`` or a group; return whether ``$`` ends it."""
        here = self.peek()
        if here == ".":
            self.at += 1
            return "[^\\n]", False
        if here == "(":
            return self.group()
        if here == "[":
            return self.character_class(), False
        if here == "\\":
            start = self.at
            self.escape(in_class=False)
            return self.pattern[start : self.at], False
        if here in _SYNTAX or ord(here) in _SURROGATES:
            raise _ApartError
        self.at += 1
        return here, False

    def group(self) -> tuple[str, bool]:
        """Read a group, capturing or not; any other form is apart, its ``?`` read as an atom."""
        opener = "(?:" if self.pattern.startswith("(?:", self.at) else "("
        self.at += len(opener)
        text, end = self.alternatives()
        if self.at == len(self.pattern):
            raise _ApartError
        self.at += 1
        return f"{opener}{text})", end

    def escape(self, *, in_class: bool) -> int:
        """Read an escape both dialects read as one character; return its code point."""
        letter = self.peek(1)
        if letter in _SYNTAX or letter == "/" or (in_class and letter == "-"):
            self.at += 2
            return ord(letter)
        if letter in _CONTROLS:
            self.at += 2
            return _CONTROLS[letter]
        size = {"x": 2, "u": 4}.get(letter)
        if size is None:
            raise _ApartError
        digits = self.pattern[self.at + 2 : self.at + 2 + size]
        if len(digits) < size or not _HEX.issuperset(digits) or int(digits, 16) in _SURROGATES:
            raise _ApartError
        self.at += 2 + size
        return int(digits, 16)

    def character_class(self) -> str:
        """Read a class of characters and ranges, its ``-`` a range's but first or last."""
        start = self.at
        self.at += 2 if self.pattern.startswith("[^", self.at) else 1
        first = self.at
        while self.peek() != "]":
            # A range's upper end is never a `-` alone: it would follow the range's, a pair below.
            if self.peek() == "-" and self.at != first and self.peek(1) != "]":
                raise _ApartError
            low = self.class_atom()
            if self.peek() == "-" and self.peek(1) != "]":
                self.at += 1
                if low > self.class_atom():
                    raise _ApartError
        if self.at == first:
            raise _ApartError
        self.at += 1
        text = self.pattern[start : self.at]
        if any(pair in text for pair in _SET_OPERATIONS):
            raise _ApartError
        return text

    def class_atom(self) -> int:
        """Read one character of a class; return its code point."""
        here = self.peek()
        if here == "\\":
            return self.escape(in_class=True)
        if here in ("", "[") or ord(here) in _SURROGATES:
            raise _ApartError
        self.at += 1
        return ord(here)

    def quantifier(self) -> str:
        """Read the quantifier after an atom, greedy or lazy, or none."""
        here = self.peek()
        if here in ("*", "+", "?"):
            self.at += 1
            counted = here
        elif here == "{":
            found = _COUNT.match(self.pattern, self.at)
            if found is None:
                raise _ApartError
            low, high = int(found["low"]), found["high"]
            most = int(high) if high else None
            if low >= _MAX_COUNT or (most is not None and not low <= most < _MAX_COUNT):
                raise _ApartError
            self.at = found.end()
            counted = found[0]
        else:
            return ""
        if self.peek() == "?":
            self.at += 1
            counted += "?"
        return counted


def python_pattern(pattern: str) -> str | None:
    """Return ``pattern`` as Python's `re` reads it, written in ECMA-262's dialect.

    None where the pattern holds a construct the two read apart and none is written for it,
    or one either refuses.
    """
    reader = _Reader(pattern)
    try:
        written, _ = reader.alternatives()
    except (_ApartError, RecursionError):
        return None
    return written if reader.at == len(pattern) else None


def python_schema(schema: Any, unread: list[str]) -> Any:
    """Return ``schema`` with each pattern as Python's `re` reads it, in ECMA-262's dialect.

    A pattern left unread stays as written and is appended to ``unread``, and so is each key
    of ``patternProperties`` Python reads apart, which a reference may name. Only the places a
    schema sits at are read (`_SCHEMA_PLACES`), so a ``const`` or an ``enum`` naming
    an object with a ``pattern`` keeps it.
    """
    if not isinstance(schema, dict):
        return schema
    read: dict[str, Any] = {}
    for word, value in schema.items():
        holds = _SCHEMA_PLACES.get(word)
        if word == "pattern" and isinstance(value, str):
            written = python_pattern(value)
            if written is None:
                unread.append(value)
            read[word] = value if written is None else written
        elif word == "patternProperties" and isinstance(value, dict):
            unread += [key for key in value if python_pattern(key) != key]
            read[word] = {key: python_schema(part, unread) for key, part in value.items()}
        elif holds is list and isinstance(value, list):
            read[word] = [python_schema(part, unread) for part in value]
        elif holds is dict and isinstance(value, dict):
            read[word] = {name: python_schema(part, unread) for name, part in value.items()}
        else:
            read[word] = python_schema(value, unread) if holds is object else value
    return read
