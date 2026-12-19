from __future__ import annotations

import re
import warnings
from typing import Any

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from valgebra_planning._dialect import python_pattern, python_schema
from valgebra_planning._valgebra import compile_schema

_LITERALS = [
    "a",
    "b",
    "0",
    "\u00e9",
    "-",
    "/",
    " ",
    ".",
    "\\.",
    "\\$",
    "\\^",
    "\\\\",
    "\\/",
    "\\]",
    "\\(",
    "\\|",
    "\\{",
    "\\n",
    "\\r",
    "\\t",
    "\\v",
    "\\x41",
    "\\u00e9",
]
#: A character, an escape, or `.`, which the dialects part on, as a quarter of them.
_ATOMS = st.sampled_from([*_LITERALS, *["."] * 7])
_ITEMS = ["a", "b", "0-9", "a-c", "\\n", "\\r", "\\-", "\\]", "\u00e9", ".", "$", "|"]
_QUANTIFIERS = ["", "", "", "*", "+", "?", "{2}", "{1,}", "{0,2}", "*?", "+?", "??", "{1,2}?"]
#: A group's, bounded: an unbounded group around an unbounded atom sends Python's backtracking
#: `re.search`, the reading held against, into time exponential in the text.
_GROUP_QUANTIFIERS = ["", "", "?", "??", "{2}", "{0,2}", "{1,2}?"]
_CHARACTERS = [
    "a",
    "b",
    "c",
    "A",
    "0",
    "9",
    "\u00e9",
    "\u0663",
    "-",
    "/",
    " ",
    ".",
    "$",
    "^",
    "\\",
    "]",
    "(",
    "|",
    "{",
    "\n",
    "\r",
    "\t",
    "\x0b",
    "\u2028",
]
#: Every character a drawn pattern names, and those the dialects part on: `\r` and U+2028,
#: which ECMA-262's `.` refuses, a line feed, which Python's `$` may stand before, and digits
#: and letters past ASCII's.
_ALPHABET = st.sampled_from(_CHARACTERS)
_TEXTS = st.text(_ALPHABET, max_size=5)
_CLASSES = st.builds(
    lambda negated, lead, items, trail: f"[{negated}{lead}{''.join(items)}{trail}]",
    st.sampled_from(["", "^"]),
    st.sampled_from(["", "-"]),
    st.lists(st.sampled_from(_ITEMS), min_size=1, max_size=3),
    st.sampled_from(["", "-"]),
).filter(lambda written: not any(pair in written for pair in ("--", "&&", "||", "~~")))


@st.composite
def _sequences(draw: st.DrawFn, depth: int, *, final: bool) -> str:
    """Draw terms a ``$`` ends only where ``final`` says nothing can follow them."""
    size = draw(st.integers(0, 3))
    terms, ended = [], False
    for index in range(size):
        kind = draw(st.sampled_from(["atom", "atom", "class", "start", *(["group"] * (depth < 2))]))
        if kind == "start":
            terms.append("^")
            continue
        counted = draw(st.sampled_from(_GROUP_QUANTIFIERS if kind == "group" else _QUANTIFIERS))
        if kind == "group":
            ended = final and index == size - 1 and not counted
            inner = draw(_patterns(depth + 1, final=ended))
            terms.append(f"{draw(st.sampled_from(['(', '(?:']))}{inner}){counted}")
        else:
            terms.append(draw(_CLASSES if kind == "class" else _ATOMS) + counted)
    if final and not ended and draw(st.booleans()):
        terms.append("$")
    return "".join(terms)


@st.composite
def _patterns(draw: st.DrawFn, depth: int = 0, *, final: bool = True) -> str:
    """Draw a pattern of the constructs the two dialects read alike, ``.`` and ``$`` among them."""
    return "|".join(
        draw(_sequences(depth, final=final)) for _ in range(draw(st.integers(1, 3 - depth)))
    )


def _cut(text: str) -> str:
    """Return the first ten characters of ``text``, which bound Python's backtracking."""
    return text[:10]


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(data=st.data())
def test_a_pattern_of_constructs_the_dialects_read_alike_keeps_python_s_meaning(
    data: st.DataObject,
) -> None:
    # Python's `re.search` is Progent's runtime's reading; the written pattern is read by
    # valgebra-jsonschema in ECMA-262's, and the two hold the same strings.
    pattern = data.draw(_patterns(), label="pattern")
    re.purge()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        re.compile(pattern)
    written = python_pattern(pattern)
    assert written is not None
    read = compile_schema({"type": "string", "pattern": written})
    texts = data.draw(
        st.lists(
            st.one_of(st.from_regex(pattern, alphabet=_ALPHABET).map(_cut), _TEXTS),
            min_size=1,
            max_size=8,
        ),
        label="texts",
    )
    for text in texts:
        assert read.is_valid(text) is bool(re.search(pattern, text)), (written, text)


@pytest.mark.parametrize(
    ("pattern", "written"),
    [
        ("^a.b$", "^a[^\\n]b\\n?$"),
        ("(?:a$|b$)", "(?:a\\n?$|b\\n?$)"),
        ("(a$|b)", "(a\\n?$|b)"),
        ("^[a-z.]+@example\\.com$", "^[a-z.]+@example\\.com\\n?$"),
        ("kitchen|hall", "kitchen|hall"),
        ("[a-]|[-a]|[^-a]|[a-c\\]]", "[a-]|[-a]|[^-a]|[a-c\\]]"),
        ("[a-a]|[\\x41-A]|[!-\\-]", "[a-a]|[\\x41-A]|[!-\\-]"),
        ("\\x41\\u00e9\\/\\v", "\\x41\\u00e9\\/\\v"),
        ("w{2,2}x{1,}?y{2}z{0,4294967294}", "w{2,2}x{1,}?y{2}z{0,4294967294}"),
        ("", ""),
        ("$", "\\n?$"),
    ],
)
def test_a_dot_and_a_dollar_ending_a_branch_are_written_with_python_s_meaning(
    pattern: str, written: str
) -> None:
    assert python_pattern(pattern) == written


@pytest.mark.parametrize(
    "pattern",
    [
        "\\d",
        "\\D",
        "\\w",
        "\\W",
        "\\s",
        "\\S",
        "\\b",
        "\\B",
        "a$b",
        "a$$",
        "(a$)*",
        "(a$)b",
        "(?=a)",
        "(?!a)",
        "(?<=a)b",
        "(?P<n>a)",
        "(?<n>a)",
        "(?i)a",
        "(a)\\1",
        "\\0",
        "\\cA",
        "\\p{L}",
        "\\u{61}",
        "\\uD83D",
        "\\x4",
        "\\Z",
        "\\a",
        "a\\-b",
        "\\\u00e9",
        "a\\",
        "a{,3}",
        "a{",
        "a{2,1}",
        "a{4294967295}",
        "a{1,4294967295}",
        "a**",
        "a*{2}",
        "^*",
        "}",
        "]",
        "a)",
        "(a",
        "[]a]",
        "[^]",
        "[a",
        "[a-",
        "[[a]",
        "[a&&b]",
        "[a||b]",
        "[a~~b]",
        "[a--b]",
        "[a-b-c]",
        "[z-a]",
        "[\\x5a-\\x41]",
        "[\\d]",
        "[\\b]",
        "\ud800",
        "[\ud800]",
        "(" * 2000 + ")" * 2000,
    ],
)
def test_a_pattern_python_reads_apart_or_either_refuses_is_left_unread(pattern: str) -> None:
    assert python_pattern(pattern) is None


def test_a_schema_s_patterns_are_read_where_a_schema_sits_and_nowhere_else() -> None:
    unread: list[str] = []
    schema = {
        "properties": {"pattern": {"pattern": "a$"}, "b": {"const": {"pattern": "a$"}}},
        "items": {"anyOf": [{"pattern": "."}]},
        "$defs": {"d": {"not": {"pattern": "^b$"}}},
        "enum": [{"pattern": "c$"}],
        "dependencies": {"x": ["y"]},
        "const": "a.b$",
    }
    assert python_schema(schema, unread) == {
        "properties": {"pattern": {"pattern": "a\\n?$"}, "b": {"const": {"pattern": "a$"}}},
        "items": {"anyOf": [{"pattern": "[^\\n]"}]},
        "$defs": {"d": {"not": {"pattern": "^b\\n?$"}}},
        "enum": [{"pattern": "c$"}],
        "dependencies": {"x": ["y"]},
        "const": "a.b$",
    }
    assert unread == []


def test_a_pattern_python_reads_apart_stays_as_written_and_is_named() -> None:
    # A key of `patternProperties` is named where Python reads it apart at all, as a reference
    # may name it as it is written.
    unread: list[str] = []
    schema: dict[str, Any] = {
        "pattern": "\\d",
        "patternProperties": {"a$": {}, "b": {"pattern": "\\w"}},
        "anyOf": [{"pattern": "\\s"}],
        "not": {"pattern": "\\b"},
    }
    assert python_schema(schema, unread) == schema
    assert unread == ["\\d", "a$", "\\w", "\\s", "\\b"]
