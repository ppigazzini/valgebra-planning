"""The reader refuses at a line and raises no other class.

What Python's parser and compiler refuse of a text, the reader refuses at the line Python names;
what a text holds past what a program says, it refuses at the line holding it.
"""

from __future__ import annotations

import ast
import contextvars
import inspect
import sys
import textwrap
import threading
import warnings
from collections.abc import Callable
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import critic
from valgebra_planning.critic import MAX_BLOCKS, MAX_DEPTH, ProgramError, read_program


def _lines(*lines: str) -> str:
    """Return a text of ``lines``, each ended."""
    return "".join(f"{line}\n" for line in lines)


def _refusal(source: str) -> str:
    """Return the reader's refusal of ``source``."""
    with pytest.raises(ProgramError) as refused:
        read_program(source)
    return str(refused.value)


def _as_function(source: str) -> str:
    """Return ``source`` as Python compiles it: a function as written, a block as an async one's
    body, its `await` read as at a module's top level."""
    body = ast.parse(textwrap.dedent(source)).body
    if len(body) == 1 and isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        return source
    return "async def plan():\n" + textwrap.indent(textwrap.dedent(source), "    ")


_ARGUMENT = "an argument is a value the program holds or a JSON constant"
_LISTED = "a value is tested against a tool's argument or listed constants"


@pytest.mark.parametrize(
    ("literal", "source", "refusal"),
    [
        ("{[]: 0}", "c1 = f(x={[]: 0})\nreturn c1\n", f"line 1: {_ARGUMENT}"),
        ("{[1]}", "c1 = f(x={[1]})\nreturn c1\n", f"line 1: {_ARGUMENT}"),
        (
            "{[]: 0}",
            "c1 = f()\nif c1.x in ({[]: 0},):\n    return c1\nstop(c1)\n",
            f"line 2: {_LISTED}",
        ),
    ],
)
def test_a_literal_python_does_not_evaluate_is_refused_at_its_line(
    literal: str, source: str, refusal: str
) -> None:
    # A list keying a dictionary or held in a set raises TypeError, as Python building the
    # display raises it.
    with pytest.raises(TypeError):
        ast.literal_eval(literal)
    assert _refusal(source) == refusal


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("c1 = f()\nreturn c1['\ud800']\n", 2),
        ("# \udc80\nc1 = f()\nreturn c1\n", 1),
        ("c1 = f()\nreturn c1\n# \ud83d", 3),
        ("\nc1 = f()\nreturn c1['\ud800']\n", 3),
    ],
)
def test_a_text_holding_a_lone_surrogate_is_refused_at_its_line(source: str, line: int) -> None:
    refusal = f"line {line}: a program is Unicode text, and a lone surrogate is none of it"
    assert _refusal(source) == refusal


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("c1 = f()\x00\nreturn c1\n", 1),
        ("c1 = f()\nreturn c1 \x00\n", 2),
        ("\nc1 = f()\x00\nreturn c1 \x00\n", 2),
    ],
)
def test_a_text_holding_a_null_character_is_refused_at_its_line(source: str, line: int) -> None:
    # The line is the first null character's, counted from the text's first line, an empty one
    # among them.
    assert _refusal(source) == f"line {line}: source code string cannot contain null bytes"


#: An integer of 4302 decimal digits, written in hexadecimal: Python parses it, and writes it
#: as no text under the default limit, 4300 digits.
_HUGE = "0x" + "f" * 3572


@pytest.mark.parametrize(
    "source",
    [
        f"c1 = f(x={_HUGE})\nreturn c1\n",
        f"c1 = f(x=-{_HUGE})\nreturn c1\n",
        f"c1 = f(x=[1, {{'a': {_HUGE}}}])\nreturn c1\n",
        f"c1 = f()\nif c1.x in (0, {_HUGE}):\n    return c1\nstop(c1)\n",
    ],
)
@pytest.mark.parametrize("limit", [None, 1000])
def test_an_integer_past_the_digit_limit_is_refused_at_its_line(
    source: str, limit: int | None
) -> None:
    line = source.count("\n", 0, source.index("0x")) + 1
    kept = sys.get_int_max_str_digits()
    try:
        if limit is not None:
            sys.set_int_max_str_digits(limit)
        refusal = _refusal(source)
    finally:
        sys.set_int_max_str_digits(kept)
    assert refusal == (
        f"line {line}: an integer constant takes more than {limit or kept} digits, the most "
        "Python converts to decimal text"
    )


def test_the_digit_limit_in_force_is_the_one_read_against() -> None:
    kept = sys.get_int_max_str_digits()
    written, past = hex(10**1000 - 1), hex(10**1000)
    try:
        sys.set_int_max_str_digits(1000)
        read_program(f"c1 = f(x={written})\nreturn c1\n")
        assert _refusal(f"c1 = f(x={past})\nreturn c1\n").startswith(
            "line 1: an integer constant takes more than 1000 digits"
        )
        sys.set_int_max_str_digits(0)
        read_program(f"c1 = f(x={_HUGE})\nreturn c1\n")
    finally:
        sys.set_int_max_str_digits(kept)
    # A decimal literal past the limit is Python's parser's to refuse, at its line.
    assert _refusal("c1 = f()\nc2 = g(x=" + "9" * 4301 + ")\nreturn c2\n").startswith(
        "line 2: Exceeds the limit (4300 digits) for integer string conversion"
    )


@pytest.mark.parametrize(
    ("source", "refusal"),
    [
        (
            "c1 = f(x=" + "- " * 200_000 + "1)\nreturn c1\n",
            "the program's text nests too deep for Python to parse",
        ),
        (
            "c1 = f(x=" + "(" * 300 + "1" + ")" * 300 + ")\nreturn c1\n",
            "line 1: too many nested parentheses",
        ),
    ],
)
def test_a_text_past_what_python_parses_is_refused(source: str, refusal: str) -> None:
    assert _refusal(source) == refusal


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("c1 = f()\nreturn c1['\\ud800']\n", 2),
        ("c1 = f()\nc2 = g(y=c1['\\ud800'])\nreturn c2\n", 2),
        ("c1 = f()\nif '\\ud800' in c1:\n    return c1\nstop(c1)\n", 2),
        ("c1 = f(x={'\\ud800': 1})\nreturn c1\n", 1),
        ("c1 = f(**{'\\ud800': 1})\nreturn c1\n", 1),
        ("c1 = f()\nif c1.x in ({'a': {'\\ud800': 2}},):\n    return c1\nstop(c1)\n", 2),
        ("c1 = f()\nif c1.x in f['\\ud800']:\n    return c1\nstop(c1)\n", 2),
    ],
)
def test_a_name_holding_a_lone_surrogate_is_refused_at_its_line(source: str, line: int) -> None:
    # The text is ASCII: an escape writes the surrogate, and no record JSON carries is keyed
    # by one.
    assert source.isascii()
    refusal = f"line {line}: a key is Unicode text, and '\\ud800' holds a lone surrogate"
    assert _refusal(source) == refusal


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("c1 = f(x='\\ud800')\nreturn c1\n", 1),
        ("c1 = f(x={'a': ['b', '\\ud800']})\nreturn c1\n", 1),
        ("c1 = f()\nif c1.x in ('a', '\\ud800'):\n    return c1\nstop(c1)\n", 2),
        ("c1 = f()\nif c1.x == '\\ud800':\n    return c1\nstop(c1)\n", 2),
    ],
)
def test_a_constant_holding_a_lone_surrogate_is_refused_at_its_line(source: str, line: int) -> None:
    refusal = f"line {line}: a text constant is Unicode text, and '\\ud800' holds a lone surrogate"
    assert _refusal(source) == refusal


@pytest.mark.parametrize(
    ("source", "refusal"),
    [
        (
            "def plan():\n    c1 = await f()\n    return c1\n",
            "line 2: 'await' outside async function",
        ),
        (
            "def plan():\n    c1 = retry(await f())\n    return c1\n",
            "line 2: 'await' outside async function",
        ),
        (
            _lines(
                "def plan():",
                "    c1 = f()",
                "    for it in c1.items:",
                "        c2 = await g(x=it)",
                "    return c1",
            ),
            "line 4: 'await' outside async function",
        ),
        (
            "def plan(a, a):\n    c1 = f(x=a)\n    return c1\n",
            "line 1: duplicate parameter 'a' in function definition",
        ),
        (
            "def plan(a, *, a):\n    c1 = f(x=a)\n    return c1\n",
            "line 1: duplicate parameter 'a' in function definition",
        ),
        (
            "def plan(__debug__):\n    c1 = f()\n    return c1\n",
            "line 1: cannot assign to __debug__",
        ),
        ("__debug__ = f()\nreturn __debug__\n", "line 1: cannot assign to __debug__"),
        (
            "c1 = f()\nfor __debug__ in c1.items:\n    c2 = g(x=__debug__)\nreturn c1\n",
            "line 2: cannot assign to __debug__",
        ),
        ("c1 = f(\n    __debug__=1,\n)\nreturn c1\n", "line 2: cannot assign to __debug__"),
        (
            _lines(
                "try:",
                "    c1 = f()",
                "except ToolError as __debug__:",
                "    stop(__debug__)",
                "return c1",
            ),
            "line 3: cannot assign to __debug__",
        ),
        (
            "    c1 = f()\n    c2 = g(__debug__=1)\n    return c2\n",
            "line 2: cannot assign to __debug__",
        ),
    ],
)
def test_a_text_python_does_not_compile_is_refused_at_its_line(source: str, refusal: str) -> None:
    with pytest.raises(SyntaxError):
        compile(_as_function(source), "<program>", "exec")
    assert _refusal(source) == refusal


@pytest.mark.parametrize(
    ("source", "refusal"),
    [
        (
            _lines("    c1 = f()", "    c2 = c1(x=1)", "    return c2"),
            "line 2: c1 is a name the program binds, so Python calls the value it holds",
        ),
        (
            _lines("    c1 = f()", "    c2 = g(x=1, x=2)", "    return c2"),
            "line 2: the argument 'x' is passed twice",
        ),
    ],
)
def test_a_text_indented_whole_is_refused_at_the_line_it_writes(source: str, refusal: str) -> None:
    # The reader reads it as a function's body, a line below the text's.
    assert _refusal(source) == refusal


@pytest.mark.parametrize(
    ("raised", "refusal"),
    [
        (MemoryError(), "the program's text nests too deep for Python to parse"),
        (RecursionError(), "the program's text nests too deep for Python to parse"),
        (ValueError("bad"), "Python does not parse the program's text: bad"),
        (OverflowError("long"), "Python does not parse the program's text: long"),
    ],
)
def test_each_class_python_parses_with_is_refused(
    monkeypatch: pytest.MonkeyPatch, raised: Exception, refusal: str
) -> None:
    # `compile` documents five classes; the reader places a lone surrogate, Python's
    # `ValueError`, before parsing, and no test text is long past what it holds.
    def refusing(_source: str) -> ast.Module:
        raise raised

    monkeypatch.setattr(critic, "_parse", refusing)
    assert _refusal("c1 = f()\nreturn c1\n") == refusal


@pytest.mark.parametrize(
    "source",
    [
        "c1 = await f()\nreturn c1\n",
        "    c1 = await f()\n    return c1\n",
        _lines(
            "async def plan():",
            "    c1 = await f()",
            "    c2 = retry(await g(x=c1))",
            "    return c2",
        ),
        "c1 = f(**{'__debug__': 1})\nreturn c1\n",
        "c1 = f()\nreturn __debug__\n",
    ],
)
def test_a_text_python_compiles_is_read(source: str) -> None:
    compile(_as_function(source), "<program>", "exec")
    read_program(source)


#: A test each of whose sides ends.
_ENDING = ("c1 = f()", "if c1.x in (1,):", "    return c1", "else:", "    stop(c1)")


@pytest.mark.parametrize(
    ("source", "line"),
    [
        (_lines(*_ENDING, "c2 = g()", "return c2"), 6),
        (_lines(*_ENDING, "while True:", "    pass"), 6),
        (
            _lines(
                "c1 = f()",
                "if c1.x in (1,):",
                "    return c1",
                "elif c1.x in (2,):",
                "    stop(c1)",
                "else:",
                "    return c1",
                "return c1",
            ),
            8,
        ),
        (
            _lines(
                "c1 = f()",
                "if c1.x in (1,):",
                "    return c1",
                "else:",
                "    if c1.y in (2,):",
                "        return c1",
                "    else:",
                "        stop(c1)",
                "return c1",
            ),
            9,
        ),
        (
            _lines(
                "c1 = f()",
                "for it in c1.items:",
                "    if it.x in (1,):",
                "        return c1",
                "    else:",
                "        stop(c1)",
                "    c2 = g()",
                "return c1",
            ),
            7,
        ),
    ],
)
def test_a_statement_no_path_reaches_is_refused_at_its_line(source: str, line: int) -> None:
    refusal = f"line {line}: no path reaches this statement: each side of the test before it ends"
    assert _refusal(source) == refusal


def _tests_in_a_row(count: int) -> str:
    """Return a program of ``count`` tests in a row, each returning on one side."""
    tests = "".join(f"if c1.x in ({k},):\n    return c1\n" for k in range(count))
    return f"c1 = f()\n{tests}stop(c1)\n"


def _elifs(count: int) -> str:
    """Return a program of one test and ``count`` - 1 `elif`s, each returning."""
    tests = "".join(f"elif c1.x in ({k},):\n    return c1\n" for k in range(1, count))
    return f"c1 = f()\nif c1.x in (0,):\n    return c1\n{tests}else:\n    stop(c1)\n"


def _loops_in_a_row(count: int) -> str:
    """Return a program of ``count`` loops in a row, each calling."""
    loops = "".join(f"for x{k} in c1.xs:\n    c{k + 2} = f()\n" for k in range(count))
    return f"c1 = f()\n{loops}return c1\n"


def _handlers_in_a_row(count: int) -> str:
    """Return a program of ``count`` guarded calls in a row, each handler running out."""
    tries = "".join(
        f"try:\n    c{k + 2} = f()\nexcept ToolError:\n    pass\n" for k in range(count)
    )
    return f"c1 = f()\n{tries}return c1\n"


@pytest.mark.parametrize("written", [_tests_in_a_row, _elifs, _loops_in_a_row])
def test_a_program_nesting_to_max_depth_is_read(written: Callable[[int], str]) -> None:
    read_program(written(MAX_DEPTH))


@pytest.mark.parametrize("written", [_tests_in_a_row, _elifs, _loops_in_a_row, _handlers_in_a_row])
def test_a_program_nesting_past_max_depth_is_refused_naming_the_count(
    written: Callable[[int], str],
) -> None:
    # Each test, loop and handler in a row holds what follows it, so the reader reads the next
    # inside it; the bound holds where Python's recursion limit would not. Handlers that run
    # out double the paths, past MAX_PATHS long before MAX_DEPTH, and the depth is counted
    # before the program is read. 2000 is past Python's recursion limit and inside what 3.11's
    # parser reads of an elif chain, 2500.
    for count in (MAX_DEPTH + 1, 400, 2000):
        assert _refusal(written(count)) == (
            f"the program takes {count} tests, loops and handlers on one path, past {MAX_DEPTH}: "
            "each in a row holds what follows it; test a value against its listed constants in "
            "one `in (...)`"
        )


def test_handlers_that_end_are_read_in_a_row() -> None:
    # A handler that ends holds nothing after it, so the reader reads what follows in a row.
    tries = "".join(
        f"try:\n    c{k + 2} = f()\nexcept ToolError:\n    stop(c1)\n" for k in range(300)
    )
    source = f"c1 = f()\n{tries}return c1\n"
    assert critic._depth(ast.parse(source).body) == 1
    read_program(source)


@pytest.mark.parametrize(
    ("source", "levels"),
    [
        ("for x in c1.xs:\n    if x in (1,):\n        stop(x)\n", 2),
        ("try:\n    c2 = f()\nexcept ToolError:\n    if c1.x in (1,):\n        stop(c1)\n", 2),
        ("try:\n    c2 = f()\nfinally:\n    stop(c1)\n", 1),
    ],
    ids=["a-loop", "a-handler", "a-try-of-no-handler"],
)
def test_a_loop_and_a_handler_each_add_a_level_past_their_body(source: str, levels: int) -> None:
    # The count runs before the reader reads a statement: a `try` of no handler, which the reader
    # refuses, counts as one.
    assert critic._depth(ast.parse(source).body) == levels


def test_a_program_wide_and_shallow_is_counted_by_its_longest_path() -> None:
    # Two hundred and fifty-five tests nested as a tree, each side ending, take eight on a path.
    def tree(level: int, indent: str) -> str:
        if level == 0:
            return f"{indent}return c1\n"
        inner = indent + "    "
        test = f"{indent}if c1.x in ({level},):\n{tree(level - 1, inner)}"
        return f"{test}{indent}else:\n{tree(level - 1, inner)}"

    source = "c1 = f()\n" + tree(8, "")
    assert source.count("if ") == 255
    assert critic._depth(ast.parse(source).body) == 8
    read_program(source)


def _frames() -> int:
    """Return how many frames the stack holds here."""
    frame = inspect.currentframe()
    count = 0
    while frame is not None:
        frame, count = frame.f_back, count + 1
    return count


def test_a_reading_deep_in_the_stack_is_refused_where_the_stack_runs_out() -> None:
    # 128 `elif`s take about 520 frames to read; a caller leaving 200 sees a refusal.
    source = _elifs(MAX_DEPTH)
    kept = sys.getrecursionlimit()
    sys.setrecursionlimit(_frames() + 200)
    try:
        refusal = _refusal(source)
    finally:
        sys.setrecursionlimit(kept)
    assert refusal == (
        "the program nests deeper than Python's stack holds where it is read: read it nearer "
        "the stack's base"
    )
    read_program(source)


#: The lines each kind `_nest` writes takes: a loop, a handler, a test's body, its `else` and
#: an `elif`'s body.
_WRITTEN = {"l": 1, "h": 3, "i": 1, "e": 3, "c": 3}


def _nest(kinds: str, head: str) -> str:
    """Return a program nesting a loop for each `l` of ``kinds``, a handler for each `h`, a
    test's body for each `i`, its `else` for each `e` and an `elif`'s body for each `c`, each
    inside the one before, under ``head``."""
    lines = ["c1 = f()"]
    for depth, kind in enumerate(kinds):
        pad = "    " * depth
        if kind == "l":
            lines.append(f"{pad}for i{depth} in c1.items:")
        elif kind == "h":
            lines += [f"{pad}try:", f"{pad}    c{depth + 2} = g()", f"{pad}except ToolError:"]
        elif kind == "i":
            lines.append(f"{pad}if c1.x in ({depth},):")
        else:
            test = f"{pad}elif c1.y in ({depth},):" if kind == "c" else f"{pad}else:"
            lines += [f"{pad}if c1.x in ({depth},):", f"{pad}    stop(c1)", test]
    lines += ["    " * len(kinds) + "stop(c1)", "return c1"]
    if not head:
        return "\n".join(lines) + "\n"
    return head + "\n" + "".join(f"    {line}\n" for line in lines)


_DEEPEST = [
    "l" * MAX_BLOCKS,
    "h" * MAX_BLOCKS,
    ("lh" * MAX_BLOCKS)[:MAX_BLOCKS],
    "hli" * 4,
    "lehc" * 4,
]


@pytest.mark.parametrize("kinds", _DEEPEST)
@pytest.mark.parametrize("head", ["", "def plan():", "async def plan():"])
def test_blocks_nested_to_max_blocks_are_read_and_python_compiles_them(
    kinds: str, head: str
) -> None:
    source = _nest(kinds, head)
    compile(_as_function(source), "<program>", "exec")
    read_program(source)
    # The next loop or handler is refused at its line.
    deeper = kinds + "l"
    line = 1 + bool(head) + sum(_WRITTEN[kind] for kind in kinds) + 1
    assert _refusal(_nest(deeper, head)) == (
        f"line {line}: a path nests at most {MAX_BLOCKS} loops and handlers one inside another, "
        "below the limit past which Python's compiler refuses them as too many statically "
        "nested blocks"
    )


def test_blocks_nested_after_a_test_in_an_else_are_refused_past_max_blocks() -> None:
    # The `else` holds a test and a loop after it: it is no `elif`, and the loops are walked.
    lines = ["c1 = f()", "if c1.x in (0,):", "    stop(c1)", "else:"]
    lines += ["    if c1.y in (1,):", "        stop(c1)"]
    lines += [
        "    " * (depth + 1) + f"for i{depth} in c1.items:" for depth in range(MAX_BLOCKS + 1)
    ]
    lines.append("    " * (MAX_BLOCKS + 2) + "stop(c1)")
    assert _refusal(_lines(*lines)) == (
        f"line {7 + MAX_BLOCKS}: a path nests at most {MAX_BLOCKS} loops and handlers one inside "
        "another, below the limit past which Python's compiler refuses them as too many "
        "statically nested blocks"
    )


@st.composite
def _texts(draw: st.DrawFn) -> str:
    """Draw a program from the forms Python's compiler refuses beside what it accepts: an
    `await`, names `__debug__`, parameters named twice, and loops, handlers and tests nested."""
    name = st.sampled_from(["c2", "c3", "__debug__"])
    keyword = st.sampled_from(["x", "y", "__debug__"])
    awaited = st.sampled_from(["", "await "])
    head = draw(
        st.sampled_from(["", "def plan(a):", "def plan(a, a):", "def plan(__debug__):"])
        | st.sampled_from(["async def plan(a):", "async def plan(a, *, a):"])
    )
    lines = [f"c1 = {draw(awaited)}f({draw(keyword)}=1)"]
    kinds = draw(st.lists(st.sampled_from("lhi"), max_size=12))
    for depth, kind in enumerate(kinds):
        pad = "    " * depth
        if kind == "l":
            lines.append(f"{pad}for {draw(name)} in c1.items:")
        elif kind == "h":
            handler = draw(st.sampled_from(["", " as e", " as __debug__"]))
            called = f"{draw(name)} = {draw(awaited)}g({draw(keyword)}=1)"
            lines += [f"{pad}try:", f"{pad}    {called}", f"{pad}except ToolError{handler}:"]
        else:
            lines.append(f"{pad}if c1.x in ({depth},):")
    pad = "    " * len(kinds)
    lines += [f"{pad}{draw(name)} = {draw(awaited)}h({draw(keyword)}=1)", f"{pad}stop(c1)"]
    lines.append("return c1")
    if not head:
        return "\n".join(lines) + "\n"
    return head + "\n" + "".join(f"    {line}\n" for line in lines)


@settings(max_examples=600, deadline=None)
@given(_texts())
def test_a_text_the_reader_reads_python_compiles(source: str) -> None:
    try:
        read_program(source)
    except ProgramError:
        return
    compile(_as_function(source), "<program>", "exec")


_ESCAPED = 'c1 = f(x="\\d")\nreturn c1\n'


def test_a_parse_drops_its_own_warnings_and_no_other_threads() -> None:
    # Four threads read an escape Python warns of while a fifth compiles one under names of
    # its own: the fifth's warnings all show, and none of the readings'.
    start = threading.Barrier(5)

    def reading() -> None:
        start.wait()
        for _ in range(50):
            read_program(_ESCAPED)

    def compiling() -> None:
        start.wait()
        for at in range(50):
            compile('x = "\\d"\n', f"<other {at}>", "exec")

    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        threads = [threading.Thread(target=reading) for _ in range(4)]
        threads.append(threading.Thread(target=compiling))
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
    assert sorted(warning.filename for warning in shown) == sorted(
        f"<other {at}>" for at in range(50)
    )


def test_a_caller_raising_warnings_as_errors_reads_an_escape_python_warns_of() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        read_program(_ESCAPED)
        with pytest.raises(SyntaxError):
            compile('x = "\\d"\n', "<other>", "exec")


def test_an_expression_s_parse_drops_its_own_warnings_as_a_program_s_does() -> None:
    # A remedy reads a claim's subject back as an expression.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert isinstance(critic._parse('c1["\\d"]', mode="eval").body, ast.Subscript)


def test_a_second_parse_leaves_the_filters_as_they_stand(monkeypatch: pytest.MonkeyPatch) -> None:
    # Changing the filters makes Python forget the warnings it showed once. Outside a caller's
    # `catch_warnings`, a fresh context's, `warnings.filters` are the filters in force.
    changed: list[tuple[Any, ...]] = []
    filtering = warnings.filterwarnings

    def counted(*args: Any, **kwargs: Any) -> None:
        changed.append(args)
        filtering(*args, **kwargs)

    monkeypatch.setattr(warnings, "filterwarnings", counted)

    def twice() -> None:
        read_program(_ESCAPED)
        changed.clear()
        read_program(_ESCAPED)

    contextvars.Context().run(twice)
    assert changed == []
