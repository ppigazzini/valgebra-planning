from __future__ import annotations

import json
import re
import sys
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any, NoReturn

import pytest
from open_sets import SPARSE

from valgebra_planning import critic
from valgebra_planning import verify as verifier
from valgebra_planning.codemode import repair
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import (
    MAX_CALLS,
    MAX_FIELDS,
    MAX_NESTING,
    MAX_PATHS,
    MAX_VALUES,
    ProgramError,
    critique,
    read_program,
)
from valgebra_planning.flows import read_flow
from valgebra_planning.library import read_library
from valgebra_planning.mining import Types, mine
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.program import Block, Branch, For, Ref, Return, Stop, render, renumber
from valgebra_planning.verify import Link, Unreached

EXAMPLE = Path(__file__).parent.parent / "examples" / "parcels"
TOOLS = {
    contract.name: contract
    for contract in map(
        read_contract, json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))["tools"]
    )
}
TASKS = {
    spec["name"]: read_task(spec["name"], spec["inputs"], spec["goal"])
    for spec in json.loads((EXAMPLE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
}


@pytest.mark.parametrize("name", sorted(TASKS))
def test_every_planned_program_reads_back_as_itself(name: str) -> None:
    found = plan(TOOLS, TASKS[name])
    assert found.program is not None
    text = render(found.program)
    assert render(read_program(text)) == text


def test_a_program_written_against_typed_tool_apis_is_read_and_proven() -> None:
    source = '''
async def plan(tracking):
    """Return a parcel or say why not."""
    c1 = await tools.find_parcel(tracking=tracking)
    if c1["parcel"]["state"] != "delivered":
        stop(c1["parcel"]["state"])
    if c1["parcel"]["weight_g"] in tools.book_return.weight_g:
        c2 = await tools.book_return(
            parcel_id=c1["parcel"]["parcel_id"],
            state=c1["parcel"]["state"],
            weight_g=c1["parcel"]["weight_g"],
        )
        return c2["label_id"]
    else:
        c3 = await tools.book_freight_return(
            parcel_id=c1["parcel"]["parcel_id"],
            state=c1["parcel"]["state"],
            weight_g=c1["parcel"]["weight_g"],
        )
        return c3["label_id"]
'''
    result = critique(source, TOOLS, TASKS["return a parcel"])
    end = result.program.end
    assert isinstance(end, Branch)
    assert end.values == ("delivered",)
    assert result.verification.count("proven") == len(result.verification.links) == 9
    # The stop is the body of the `!=` test, its `then` as the program writes it.
    assert result.notes == ("uncovered: c1.parcel.state (at then)",)


def test_the_naive_chain_gets_its_counterexamples_and_the_guards_to_add() -> None:
    source = (
        "c1 = find_parcel(tracking=tracking)\n"
        "c2 = book_return(parcel_id=c1.parcel.parcel_id, state=c1.parcel.state,"
        " weight_g=c1.parcel.weight_g)\n"
        "return c2.label_id\n"
    )
    result = critique(source, TOOLS, TASKS["return a parcel"])
    assert not result.accepted
    assert len(result.notes) == 2
    state, weight = result.notes
    assert state.startswith("refuted: c1.parcel.state <= book_return.state (line 2); ")
    assert "lies outside" in state
    assert state.endswith(
        "test `if c1.parcel.state in book_return.state:` and make the call in that branch"
    )
    assert weight.startswith("refuted: c1.parcel.weight_g <= book_return.weight_g")


def test_a_construct_the_reader_does_not_read_is_refused_by_line() -> None:
    with pytest.raises(ProgramError, match="line 2"):
        read_program("c1 = find_parcel(tracking=tracking)\nwhile c1:\n    pass\nreturn c1\n")
    with pytest.raises(ProgramError, match="by name"):
        read_program("c1 = find_parcel(tracking)\nreturn c1\n")
    with pytest.raises(ProgramError, match="equality"):
        read_program("if a == b:\n    return a\nelse:\n    return b\n")


_FOUND = "c1 = find_parcel(tracking=tracking)\n"
#: Why a program reads no `continue` and no `break`, wherever one stands.
_NO_ELSE = (
    "a block ends in a return, a stop or a test, and this one has no `else`: write one, or, where "
    "the tests before it leave no other value, write it as their `else`"
)
_CONTINUE = "a program reads no `continue`: a loop's body ends each iteration where it ends"
_BREAK = (
    "a program reads no `break`: write in its place what follows the loop, to its `return` or "
    "`stop`"
)
#: What is told of a test Python joins of two, and of one on a name bound inside it.
_AND = (
    "a test compares one value once: for `and`, write the second test inside the first, `if a:` "
    "and under it `if b:`"
)
_OR = (
    "a test compares one value once: for `or`, write a test for each, `if a:` then `elif b:`, or "
    "list the constants one value may equal, `if value in (1, 2):`"
)
_BOUND = (
    "a name is bound on a line of its own: write `c2 = walk(...)` before this one, and read `c2` "
    "here"
)
#: What each test a program does not read is told, and what to write for it.
_NOT_HELD = "not with another it holds: call a tool that compares them, and test its answer"
_ORDERS_TWO = (
    "a program orders no two values it holds: call a tool that compares them, and test its answer"
)
_ORDERS_NONE = (
    "a test orders no value: test it against a set the library names for the bound, "
    "`if value in sets.within_reach:`, or against the argument it is passed to"
)
_EMPTY = "the program is empty: it ends in a `return` or a `stop`"
_NO_IDENTITY = "`is` tests an identity, which no JSON value has: write `==`"


def _tested(test: str) -> str:
    """Return a program testing ``test`` on the parcel found, each side returning it."""
    return f"{_FOUND}if {test}:\n    return c1\nreturn c1\n"


def _caught(handler: str) -> str:
    """Return a program finding a parcel in a `try` whose handler is ``handler``."""
    return f"try:\n    {_FOUND}{handler}\n    stop(tracking)\nreturn c1\n"


@pytest.mark.parametrize(
    ("test", "told"),
    [
        *((f"c1.a {ordered}", _ORDERS_NONE) for ordered in ("< 3", "<= -3", "> 3", ">= 3.5")),
        ("3 > c1.a", _ORDERS_NONE),
        ("not 0 < c1.a <= 3", _ORDERS_NONE),
        ("c1.a < c1.b", _ORDERS_TWO),
        ("not c1.a >= tracking", _ORDERS_TWO),
        ("0 < c1.a <= c1['b']", _ORDERS_TWO),
        ("c1.a is None", _NO_IDENTITY),
        ("c1.a is not None", _NO_IDENTITY),
        ("c1.a < c1.b is True", _NO_IDENTITY),
        ("c1.a in (1,) in (2,)", "a test compares one value once"),
        ("walk()", "a test compares one value once"),
        ("c1.a == 1 and c1.b == 2", _AND),
        ("not (c1.a and c1.b)", _AND),
        ("c1.a == 1 or c1.a == 2", _OR),
        ("c1.a == 1 and c1.b == 2 or c1.b == 3", _OR),
        # Each side of a range orders a value, so no test inside another is read either.
        ("c1.a <= 3 and c1.a >= 0", _ORDERS_NONE),
        ("c1.a == 1 or not c1.b < 3", _ORDERS_NONE),
        ("c1.a == 1 and c1.a < c1.b", _ORDERS_TWO),
        ("c2 := walk()", _BOUND),
        ("(c2 := walk()).a == 1", _BOUND),
        ("(c2 := await tools.walk(at=c1)).a['b'] == 1", _BOUND.replace("= walk", "= await walk")),
        ("(c2 := c1.a) == 1", _BOUND.replace("walk(...)", "c1.a")),
        ("(c2 := c1.walk()) == 1", _BOUND.replace("walk(...)", "tool(...)")),
    ],
)
def test_a_test_no_program_makes_is_told_what_to_write(test: str, told: str) -> None:
    with pytest.raises(ProgramError) as refused:
        read_program(_tested(test))
    assert str(refused.value) == f"line 2: {told}"


@pytest.mark.parametrize(
    ("source", "refused"),
    [
        (_caught("except ValueError:"), "line 1: a try catches `ToolError` alone"),
        (_caught("except:"), "line 1: a try catches `ToolError` alone"),
        (
            "a, b = find_parcel(tracking=tracking)\nreturn a\n",
            "line 1: a call's result is bound to one name",
        ),
        (
            "a = b = find_parcel(tracking=tracking)\nreturn a\n",
            "line 1: a call's result is bound to one name",
        ),
        (
            _tested("c1.parcel.state in (tracking,)"),
            "line 2: a value is tested against a tool's argument or listed constants",
        ),
        (
            _tested("c1.parcel.delivered"),
            (
                "line 2: a test names the value it looks for: write "
                "`c1.parcel.delivered == True` for a boolean"
            ),
        ),
        (
            _tested('not c1["parcel"]'),
            (
                "line 2: a test names the value it looks for: write `c1['parcel'] == False` "
                "for a boolean"
            ),
        ),
        (
            _tested("not not c1"),
            "line 2: a test names the value it looks for: write `c1 == True` for a boolean",
        ),
        (_tested("c1.a in (1,) and c1.b"), f"line 2: {_AND}"),
        (
            f"{_FOUND}c2: Parcel = notify(tracking=c1)\nreturn c2\n",
            "line 2: an assignment states no type: write `c2 = notify(...)`",
        ),
        (
            f"{_FOUND}c2: int = 5",
            "line 2: an assignment states no type: write `c2 = 5`",
        ),
        (f"{_FOUND}c2: int\nreturn c1\n", "line 2: a program states no type: leave this line out"),
        (
            _tested("c1.parcel.weight_g == -tracking"),
            f"line 2: a value is compared for equality with a constant, {_NOT_HELD}",
        ),
        (
            _tested("c1.parcel.weight_g == -True"),
            "line 2: a value is tested against a tool's argument or listed constants",
        ),
        (_tested("1 < c1.parcel.weight_g < 3"), f"line 2: {_ORDERS_NONE}"),
        (_tested('"parcel" == c1'), "line 2: a key is tested with `in` or `not in`"),
        (_tested("c1.parcel.weight_g < 3"), f"line 2: {_ORDERS_NONE}"),
        (_FOUND, "line 1: a block ends in a return, a stop or a test"),
        (
            f"{_FOUND}c2 = notify(tracking=c1)\n",
            "line 2: a block ends in a return, a stop or a test",
        ),
        (
            f"{_FOUND}if c1.parcel.state in ('lost',):\n    return c1\n",
            f"line 2: {_NO_ELSE}",
        ),
        (
            f"{_FOUND}if c1.parcel.state in ('lost',):\n    c2 = notify(tracking=c1)\n",
            "line 3: a block ends in a return, a stop or a test",
        ),
        (
            f"{_FOUND}for e in c1.parcel.events:\n    continue\nreturn c1\n",
            f"line 3: {_CONTINUE}",
        ),
        (
            f"{_FOUND}for e in c1.parcel.events:\n    break\nreturn c1\n",
            f"line 3: {_BREAK}",
        ),
        (
            (
                f"{_FOUND}for e in c1.parcel.events:\n    try:\n"
                "        c2 = notify(tracking=tracking)\n"
                "    except ToolError:\n        continue\n    return c2\nreturn c1\n"
            ),
            f"line 6: {_CONTINUE}",
        ),
        (
            (
                f"{_FOUND}for e in c1.parcel.events:\n    continue\n"
                "    c2 = notify(tracking=tracking)\nreturn c1\n"
            ),
            f"line 3: {_CONTINUE}",
        ),
        (f"{_FOUND}return\n", "line 2: a block ends in a return, a stop or a test"),
        (
            f"{_FOUND}c1.parcel\nreturn c1\n",
            (
                "line 2: before a block's last statement come calls, each bound to a name, a "
                "`try` around one, and loops"
            ),
        ),
        (
            # `c1` is the program's already, so the hint names the next.
            f"tools.find_parcel(tracking=tracking)\n{_FOUND}return c1\n",
            "line 1: a call's result is bound to a name: `c2 = find_parcel(...)`",
        ),
        (
            # A method is no tool, so the hint names none.
            f"{_FOUND}c1.parcel.notify(tracking=tracking)\nreturn c1\n",
            "line 2: a call's result is bound to a name: `c2 = tool(...)`",
        ),
    ],
    ids=[
        "another-error",
        "any-error",
        "unpacked",
        "two-names",
        "a-name-listed",
        "a-truth",
        "a-truth-negated",
        "a-truth-negated-twice",
        "two-tests",
        "a-type-stated",
        "a-type-stated-of-a-constant",
        "a-type-alone",
        "a-name-below-zero",
        "a-boolean-below-zero",
        "chained",
        "a-key-compared",
        "an-order",
        "a-call-last",
        "two-calls-last",
        "an-if-running-out",
        "an-if-ending-in-a-call",
        "a-continue",
        "a-break",
        "a-continue-in-a-handler",
        "a-continue-before-the-last",
        "a-bare-return",
        "a-constant-before-the-last",
        "an-attribute-call-unbound",
        "a-method-call-unbound",
    ],
)
def test_a_form_the_reader_does_not_read_is_refused_at_its_line(source: str, refused: str) -> None:
    # An `if` whose side returns and that nothing follows runs out on its other side, where
    # Python returns None: no block of the program ends there.
    with pytest.raises(ProgramError, match=f"^{re.escape(refused)}$"):
        read_program(source)


@pytest.mark.parametrize(
    ("ending", "written"),
    [
        ("return one(id='x')", "`c2 = one(...)`, then `return c2`"),
        ("return await tools.one(id='x')", "`c2 = one(...)`, then `return c2`"),
        ("return retry(await one(id='x'))", "`c2 = retry(...)`, then `return c2`"),
        ("return one(id='x').a.b", "`c2 = one(...)`, then `return c2.a.b`"),
        ("return one(id='x')['a-b']", '`c2 = one(...)`, then `return c2["a-b"]`'),
        ("stop(one(id='x'))", "`c2 = one(...)`, then `stop(c2)`"),
    ],
    ids=["a-call", "awaited-off-the-module", "retried", "fields", "a-key", "stopped-on"],
)
def test_a_call_returned_or_stopped_on_is_answered_with_the_assignment(
    ending: str, written: str
) -> None:
    """A call in a `return` is left unbound, as a bare call is, and is answered alike."""
    with pytest.raises(ProgramError) as refused:
        read_program(f"c1 = rows()\n{ending}\n")
    assert str(refused.value) == f"line 2: a call's result is bound to a name: {written}"


@pytest.mark.parametrize(
    ("source", "said"),
    [
        ("c1 = rows()\nreturn stop(c1)\n", "line 2: a value is a variable and the fields below it"),
        (
            "c1 = rows()\nreturn c1.f(x=1)\n",
            "line 2: a value is a variable and the fields below it",
        ),
        (
            "c1 = rows()\nreturn one(id='x')[0]\n",
            (
                "line 2: a field is read by its name, as `c1.items`, and an array's items by a "
                "loop, `for item in c1.items:`"
            ),
        ),
        (
            "async def plan():\n    await tools.one(id='x')\n    return 1\n",
            "line 2: a call's result is bound to a name: `c1 = one(...)`",
        ),
    ],
    ids=["a-stop-returned", "a-method", "an-index", "awaited-alone"],
)
def test_a_call_left_unbound_is_answered_only_with_an_assignment_the_reader_reads(
    source: str, said: str
) -> None:
    """`stop` ends a path and binds no result, and a method is no tool, so neither is named in an
    assignment, nor is a call read at an index, which is refused for the index; an awaited call
    is one still."""
    with pytest.raises(ProgramError) as refused:
        read_program(source)
    assert str(refused.value) == said


@pytest.mark.parametrize("number", ["-1", "-0.5", "+2", "0", "-0"])
def test_a_number_is_compared_as_it_is_listed(number: str) -> None:
    """`r.n == -1` is the test `r.n in (-1,)`, whose `-` Python reads apart from the number."""
    for equal, listed in (("==", "in"), ("!=", "not in")):
        end = read_program(_tested(f"c1.parcel.weight_g {equal} {number}"))
        assert end == read_program(_tested(f"c1.parcel.weight_g {listed} ({number},)"))
        assert read_program(render(end)) == end


@pytest.mark.parametrize(
    ("negated", "plain"),
    [
        ("not c1.parcel.state in ('lost',)", "c1.parcel.state not in ('lost',)"),
        ("not c1.parcel.state == 'lost'", "c1.parcel.state != 'lost'"),
        ("not c1.parcel.state not in ('lost',)", "c1.parcel.state in ('lost',)"),
        ("not not c1.parcel.state in ('lost',)", "c1.parcel.state in ('lost',)"),
        ("not 'parcel' in c1", "'parcel' not in c1"),
        (
            "not c1.parcel.weight_g in book_return.weight_g",
            "c1.parcel.weight_g not in book_return.weight_g",
        ),
    ],
    ids=["in", "equal", "not-in", "twice", "a-key", "an-argument"],
)
def test_a_test_negated_by_not_is_read_as_python_reads_it(negated: str, plain: str) -> None:
    """`not x in y` is `x not in y`, and each `not` swaps the sides again."""
    body = "\n    c2 = notify(tracking=tracking)\n    return c2\nstop(c1)\n"
    read = read_program(f"{_FOUND}if {negated}:{body}")
    assert read == read_program(f"{_FOUND}if {plain}:{body}")
    assert isinstance(read.end, Branch)
    assert read.end.negated == (" not in " in plain or " != " in plain)


#: The result of `h`, which the task asks for.
_N = {
    "type": "object",
    "properties": {"n": {"type": "integer"}},
    "required": ["n"],
    "additionalProperties": False,
}
#: A tool whose result's `u` is "a" or "b", and one whose `k` is at most 5.
_SIDES = {
    "g": read_contract(
        {
            "name": "g",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"u": {"enum": ["a", "b"]}},
                "required": ["u"],
                "additionalProperties": False,
            },
        }
    ),
    "h": read_contract(
        {
            "name": "h",
            "inputSchema": {
                "type": "object",
                "properties": {"k": {"type": "integer", "maximum": 5}},
            },
            "outputSchema": _N,
        }
    ),
}


@pytest.mark.parametrize(
    ("test", "body", "otherwise", "notes"),
    [
        (
            test,
            "x = h(k=9)\n    return x",
            "stop(r)",
            (
                "refuted: 9 <= h.k (at then, line 3); 9 lies outside; write a constant h.k admits",
                "uncovered: r (at else)",
            ),
        )
        for test in ("r.u == 'b'", "r.u != 'a'", "r.u not in ('a',)", "not r.u in ('a',)")
    ]
    + [
        (
            "r.u != 'a'",
            "stop(r)",
            "y = h(k=8)\n    return y",
            (
                "refuted: 8 <= h.k (at else, line 5); 8 lies outside; write a constant h.k admits",
                "uncovered: r (at then)",
            ),
        ),
        (
            "r.u != 'a'",
            "x = h(k=9)\n    return x",
            "y = h(k=8)\n    return y",
            (
                "refuted: 9 <= h.k (at then, line 3); 9 lies outside; write a constant h.k admits",
                "refuted: 8 <= h.k (at else, line 6); 8 lies outside; write a constant h.k admits",
            ),
        ),
    ],
    ids=["equal", "unequal", "not-in", "not", "the-else-calls", "both-call"],
)
def test_a_negated_test_s_notes_name_its_sides_as_written(
    test: str, body: str, otherwise: str, notes: tuple[str, ...]
) -> None:
    """The body of `if r.u != "a":` is the test's `then`, as of `if r.u == "b":`, and the notes
    come in the order the program writes the sides."""
    source = f"r = g()\nif {test}:\n    {body}\nelse:\n    {otherwise}\n"
    task = read_task("t", {}, _N)
    assert critique(source, _SIDES, task).notes == notes


@pytest.mark.parametrize(
    ("test", "written"),
    [
        ("c1.parcel.state != 'lost'", "c1.parcel.state not in ('lost',)"),
        ("not 'parcel' in c1", '"parcel" not in c1'),
        (
            "c1.parcel.weight_g not in book_return.weight_g",
            "c1.parcel.weight_g not in book_return.weight_g",
        ),
    ],
    ids=["unequal", "a-key", "an-argument"],
)
def test_a_negated_test_renders_as_written_and_reads_back(test: str, written: str) -> None:
    source = f"{_FOUND}if {test}:\n    c2 = notify(tracking=tracking)\n    return c2\nstop(c1)\n"
    read = read_program(source)
    text = render(read)
    assert text == (
        f"{_FOUND}if {written}:\n    c2 = notify(tracking=tracking)\n    return c2\n"
        "else:\n    stop(c1)"
    )
    assert read_program(text) == read
    # Numbering the results again, as the planner compares two branches, keeps the test written.
    assert renumber(read) == read


_BOUND = "a call's result is bound to a name"
#: The most digits `int` converts to text: the number after this many nines takes one more.
_DIGITS = sys.get_int_max_str_digits()


@pytest.mark.parametrize(
    ("source", "said"),
    [
        (
            "c1 = rows()\nfor r in c1.rows:\n    return one(id=r.id)\nstop(c1)\n",
            f"line 3: {_BOUND}: `c2 = one(...)`, then `return c2`",
        ),
        (
            (
                "c1 = rows()\nfor r in c1.rows:\n    one(id=r.id)\n    c3 = one(id=r.id)\n"
                "    return c3\nstop(c1)\n"
            ),
            f"line 3: {_BOUND}: `c4 = one(...)`",
        ),
        (
            # `c12` is read nowhere, and `c10` is past `c9` as a number, not as text.
            "def plan(c12, c9):\n    c10 = one(id=c9)\n    one(id='x')\n    return c10\n",
            f"line 3: {_BOUND}: `c13 = one(...)`",
        ),
        (
            "c01 = rows()\nc2 = one(id=c01.x)\nreturn one(id='x')\n",
            f"line 3: {_BOUND}: `c3 = one(...)`, then `return c3`",
        ),
        (
            "c0 = rows()\nreturn one(id='x')\n",
            f"line 2: {_BOUND}: `c1 = one(...)`, then `return c1`",
        ),
        (
            f"c{'9' * _DIGITS} = rows()\nreturn one(id='x')\n",
            f"line 2: {_BOUND}: `c1{'0' * _DIGITS} = one(...)`, then `return c1{'0' * _DIGITS}`",
        ),
        (
            f"c{'9' * 5000} = rows()\nreturn one(id='x')\n",
            f"line 2: {_BOUND}: `c1{'0' * 5000} = one(...)`, then `return c1{'0' * 5000}`",
        ),
    ],
    ids=[
        "in-a-loop",
        "after-a-later-call",
        "parameters",
        "padded",
        "zero",
        "at-int-s-digits",
        "past-int-s-digits",
    ],
)
def test_a_call_left_unbound_is_named_past_every_call_the_program_names(
    source: str, said: str
) -> None:
    """The name a hint gives is no name the program writes, so following it binds nothing twice:
    `c1` in the loop would rebind the result the loop runs over."""
    with pytest.raises(ProgramError) as refused:
        read_program(source)
    assert str(refused.value) == said


def test_a_name_given_outside_a_reading_is_the_first() -> None:
    # No module is read, so no name is written that the hint's name must pass.
    assert critic._fresh() == "c1"


def test_a_retry_of_an_awaited_call_is_read_as_the_call_retried() -> None:
    awaited = read_program(
        "async def plan(tracking):\n    c1 = retry(await find_parcel(tracking=tracking))\n"
        "    return c1\n"
    )
    assert awaited == read_program("c1 = retry(find_parcel(tracking=tracking))\nreturn c1\n")
    assert awaited.calls[0].retry


FREIGHT = read_policy(
    json.loads((EXAMPLE / "policies.json").read_text(encoding="utf-8"))["policies"][0]
)
VERIFIED = read_flow(json.loads((EXAMPLE / "flows.json").read_text(encoding="utf-8"))["flows"][0])
OBSERVED = json.loads((EXAMPLE / "observed.json").read_text(encoding="utf-8"))["calls"]
DIRECT_NOTICE = """\
c1 = find_parcel(tracking=tracking)
c2 = notify(email=c1.parcel.contact)
return c2.notice_id
"""


def test_a_policy_the_program_breaks_is_refuted_with_its_remedy() -> None:
    plain = plan(TOOLS, TASKS["settle a parcel"]).program
    assert plain is not None
    checked = critique(render(plain), TOOLS, TASKS["settle a parcel"], policies=[FREIGHT])
    assert not checked.accepted
    assert checked.notes == (
        (
            "refuted: policy freight approved first (at then.then, line 4): book_freight_return "
            "reaches violated; from start, approve_freight leads to approved"
        ),
    )


def test_a_flow_the_program_breaks_is_refuted_with_its_remedy() -> None:
    task = TASKS["notify a parcel's contact"]
    assert critique(DIRECT_NOTICE, TOOLS, task).accepted
    # Of two rules, the note reads the one the link is of.
    made = replace(VERIFIED, name="another rule", tool="find_parcel", argument="tracking")
    checked = critique(DIRECT_NOTICE, TOOLS, task, flows=[made, VERIFIED])
    assert not checked.accepted
    [note] = [note for note in checked.notes if note.startswith("refuted: flow ")]
    assert note == (
        "refuted: flow notices go to verified addresses: c1.parcel.contact from find_parcel "
        "reaches notify.email (line 2); pass a value not from find_parcel, or what "
        "verify_contact returns for it"
    )


def test_an_error_nothing_handles_names_the_block_to_add() -> None:
    checked = critique(DIRECT_NOTICE, TOOLS, TASKS["notify a parcel's contact"], errors=True)
    assert not checked.accepted
    assert any(
        note.startswith(
            "uncovered: an error of notify; give the call a `try:`/`except ToolError:` block, or "
            "`retry(...)` a read-only or idempotent tool"
        )
        for note in checked.notes
    )
    retried = DIRECT_NOTICE.replace("notify(email", "retry(notify(email").replace(
        "contact)", "contact))"
    )
    checked = critique(retried, TOOLS, TASKS["notify a parcel's contact"], errors=True)
    assert any(
        note.startswith("refuted: notify may be retried (line 2); retry only a read-only")
        for note in checked.notes
    )


def _tally(name: str, *, refuses: bool) -> Contract:
    """Return a tool of no argument returning a number, refusing some calls where ``refuses``."""
    number = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    spec = {"name": name, "inputSchema": {"type": "object"}, "outputSchema": number}
    return read_contract(spec, refuses=refuses)


@pytest.mark.parametrize(
    ("refuses", "cover"),
    [
        (
            True,
            (
                "no value is held there for a block to stop on, and count refuses, so a bare retry "
                "is refused again: only a block calling on toward the goal covers it"
            ),
        ),
        (
            False,
            (
                "no value is held there for a block to stop on: `retry(...)` a read-only or "
                "idempotent tool, or give the call a block calling on toward the goal"
            ),
        ),
    ],
)
def test_an_error_where_no_value_is_held_names_no_block_stopping_on_one(
    *, refuses: bool, cover: str
) -> None:
    # The planner leaves the call bare: the program holds no value a block could stop on there.
    tools = {"count": _tally("count", refuses=refuses)}
    task = read_task("how many", {}, {"type": "integer"})
    found = plan(tools, task, errors=True)
    assert found.program is not None
    source = render(found.program)
    assert source == "c1 = count()\nreturn c1.n"
    note = f"uncovered: an error of count; {cover} (at top)"
    assert critique(source, tools, task, errors=True).notes == (note,)


@pytest.mark.parametrize(
    ("inputs", "source"),
    [
        ({"k": {"type": "string"}}, "c1 = count()\nreturn c1.n\n"),
        ({}, "c1 = look()\nc2 = count()\nreturn c2.n\n"),
    ],
)
def test_an_error_of_a_tool_that_refuses_names_a_block_and_no_bare_retry(
    inputs: dict[str, Any], source: str
) -> None:
    tools = {"count": _tally("count", refuses=True), "look": _tally("look", refuses=False)}
    notes = critique(source, tools, read_task("how many", inputs, {"type": "integer"})).notes
    assert notes[-1] == (
        "uncovered: an error of count; give the call a `try:`/`except ToolError:` block; count "
        "refuses, so a bare retry is refused again (at top)"
    )


def test_mined_types_are_notes_and_decide_nothing() -> None:
    task = TASKS["notify a parcel's contact"]
    checked = critique(DIRECT_NOTICE, TOOLS, task, types=mine(OBSERVED, TOOLS))
    assert checked.accepted
    assert checked.notes == (
        "assumed: the observed calls show c1.parcel.contact and notify.email as two types",
    )
    # The notes of the mined types follow those of the verification, which they keep.
    errors = critique(DIRECT_NOTICE, TOOLS, task, errors=True, types=mine(OBSERVED, TOOLS))
    assert [note.split(";")[0] for note in errors.notes] == [
        "uncovered: an error of find_parcel",
        "uncovered: an error of notify",
        "assumed: the observed calls show c1.parcel.contact and notify.email as two types",
    ]


def test_a_sink_called_under_a_test_on_an_untrusted_value_is_moved_out_of_the_branch() -> None:
    implicit = read_flow(
        {
            **json.loads((EXAMPLE / "flows.json").read_text(encoding="utf-8"))["flows"][0],
            "implicit": True,
        }
    )
    branched = (
        f"{_FOUND}"
        'if c1.parcel.state == "lost":\n'
        "    c2 = verify_contact(email=c1.parcel.contact)\n"
        "    c3 = notify(email=c2.email)\n"
        "    return c3.notice_id\n"
        "else:\n"
        "    stop(c1.parcel.state)\n"
    )
    checked = critique(branched, TOOLS, TASKS["notify a parcel's contact"], flows=[implicit])
    refuted = (
        "refuted: flow notices go to verified addresses: notify runs under a test on find_parcel "
        "(at then, line 4); make the sink call outside the branch that tests the untrusted value"
    )
    assert checked.notes == (refuted, "uncovered: c1.parcel.state (at else)")


def test_mined_types_are_read_in_a_loop_and_after_it_and_no_item_is_typed() -> None:
    # A loop's item is no input and no tool's result the observed calls name, so its binding
    # crosses no type; the contact notified after the loop crosses the two the calls show.
    email = {"type": "string", "pattern": "^[^@ ]+@[^@ ]+$"}
    contacts = read_contract(
        {
            "name": "list_contacts",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"emails": {"type": "array", "items": email}},
                "required": ["emails"],
            },
        }
    )
    tools = {**TOOLS, "list_contacts": contacts}
    looped = (
        f"{_FOUND}"
        "c2 = list_contacts()\n"
        "for email in c2.emails:\n"
        "    c3 = notify(email=email)\n"
        "c4 = notify(email=c1.parcel.contact)\n"
        "return c4.notice_id\n"
    )
    task = TASKS["notify a parcel's contact"]
    checked = critique(looped, tools, task, types=mine(OBSERVED, tools))
    assert checked.accepted
    assert checked.notes == (
        "assumed: the observed calls show c1.parcel.contact and notify.email as two types",
    )


LITERAL = """\
c1 = find_parcel(tracking=tracking)
c2 = book_return(parcel_id=c1.parcel.parcel_id, state="delivered", weight_g=500)
return c2.label_id
"""


def test_a_constant_is_read_rendered_and_proven_by_membership() -> None:
    program = read_program(LITERAL)
    assert render(program) == LITERAL.replace('"delivered"', "'delivered'").rstrip("\n")
    assert render(read_program(render(program))) == render(program)
    claims = {
        link.claim: link.verdict
        for link in critique(LITERAL, TOOLS, TASKS["return a parcel"]).verification.links
    }
    assert claims["'delivered' <= book_return.state"] == "proven"
    assert claims["500 <= book_return.weight_g"] == "proven"


def test_a_constant_outside_its_argument_is_refuted_by_itself() -> None:
    checked = critique(LITERAL.replace("500", "99999"), TOOLS, TASKS["return a parcel"])
    assert not checked.accepted
    note = "refuted: 99999 <= book_return.weight_g (line 2); 99999 lies outside"
    assert checked.notes == (f"{note}; write a constant book_return.weight_g admits",)


def test_a_constant_is_one_json_value_in_either_spelling() -> None:
    checked = critique(LITERAL.replace("500", "500.0"), TOOLS, TASKS["return a parcel"])
    assert "500.0 <= book_return.weight_g" in {
        link.claim for link in checked.verification.links if link.verdict == "proven"
    }


@pytest.mark.parametrize("written", ["(1, 2)", "{1, 2}", "b'x'", "float('nan')", "1e999"])
def test_a_constant_that_is_no_json_value_is_refused(written: str) -> None:
    with pytest.raises(ProgramError, match="line 2"):
        read_program(LITERAL.replace("500", written))


def test_a_key_no_attribute_names_reads_back_as_a_subscript() -> None:
    source = 'c1 = get()\nc2 = use(tag=c1["a-b"]["c.d"])\nreturn c1["class"].k'
    program = read_program(source)
    assert render(program) == source
    assert render(read_program(render(program))) == source


@pytest.mark.parametrize(
    "values", [(True,), (None, "a"), (1, 2.5)], ids=["bool", "null", "numbers"]
)
def test_a_test_of_listed_values_renders_as_python_and_reads_back(values: tuple[Any, ...]) -> None:
    program = Block(
        (),
        Branch(
            Ref("c1", ("confirmed",)),
            "",
            "",
            Block((), Return(Ref("c1"))),
            Block((), Stop(Ref("c1"))),
            values,
        ),
    )
    text = render(program)
    assert render(read_program(text)) == text


@pytest.mark.parametrize(
    ("source", "named"),
    [
        ("c1 = find_parcel(parcel_id=parcel_id\nreturn c1\n", "line 1: '(' was never closed"),
        ("c1 = find_parcel(parcel_id=parcel_id)\n  return c1\n", "line 2: unexpected indent"),
    ],
)
def test_text_python_cannot_parse_is_refused_by_its_own_line(source: str, named: str) -> None:
    """A `SyntaxError` both readings raise is a `ProgramError` at the source's line.

    The reader parses the text as written, and again as a function's body, which reads a
    block indented whole; text neither reading parses is named by the first one's line and
    message, not the wrapper's line below it.
    """
    with pytest.raises(ProgramError, match=re.escape(named)):
        read_program(source)
    indented = "    c1 = find_parcel(parcel_id=parcel_id)\n    return c1\n"
    assert read_program(indented) == read_program(indented.replace("    ", ""))


@pytest.mark.parametrize("listed", ["(-1,)", "([1, 2],)", '({"a": 1},)', "(-0.5, 2)"])
def test_a_listed_constant_reads_back_as_it_is_rendered(listed: str) -> None:
    """A test's constants are the literals `render` writes, so a planned test reads back."""
    source = f"c1 = find_parcel(parcel_id=parcel_id)\nif c1.parcel.state in {listed}:\n"
    program = read_program(source + "    return c1\nreturn c1\n")
    assert read_program(render(program)) == program


@pytest.mark.parametrize("item", ['b"obj_1"', "...", "1j"])
def test_a_listed_constant_no_json_value_is_refused_by_its_line(item: str) -> None:
    source = f"c1 = find_parcel(parcel_id=parcel_id)\nif c1.parcel.state in ({item},):\n"
    with pytest.raises(ProgramError, match="line 2: a test lists JSON values"):
        read_program(source + "    return c1\nreturn c1\n")


def _ran(source: str) -> str:
    """Return a program's text as the reader reads it, rendered."""
    return render(read_program(source))


def test_an_if_with_no_else_runs_on_into_what_follows_it() -> None:
    """Python runs the statements after an `if` once its side runs out, in a loop's body too.

    The side that runs out carries them, so a lost parcel is notified and then booked, as
    Python runs it, where the reader made the booking the `if`'s other side alone.
    """
    source = (
        "c1 = list_parcels()\n"
        "for p in c1.parcels:\n"
        "    c2 = find_parcel(parcel_id=p.id)\n"
        "    if c2.parcel.state in ('lost',):\n"
        "        c3 = notify(parcel_id=p.id)\n"
        "    c4 = book_return(parcel_id=p.id)\n"
        "return c1\n"
    )
    assert _ran(source) == (
        "c1 = list_parcels()\n"
        "for p in c1.parcels:\n"
        "    c2 = find_parcel(parcel_id=p.id)\n"
        "    if c2.parcel.state in ('lost',):\n"
        "        c3 = notify(parcel_id=p.id)\n"
        "        c4 = book_return(parcel_id=p.id)\n"
        "    else:\n"
        "        c4 = book_return(parcel_id=p.id)\n"
        "return c1"
    )


def test_a_handler_runs_on_into_what_follows_its_try() -> None:
    source = (
        "c1 = list_parcels()\n"
        "for p in c1.parcels:\n"
        "    try:\n"
        "        c2 = find_parcel(parcel_id=p.id)\n"
        "    except ToolError:\n"
        "        c3 = notify(parcel_id=p.id)\n"
        "    c4 = book_return(parcel_id=p.id)\n"
        "return c1\n"
    )
    program = read_program(source)
    loop = program.end
    assert isinstance(loop, For)
    (guarded, booked) = loop.body.calls
    assert guarded.on_error is not None
    assert [call.tool for call in guarded.on_error.calls] == ["notify", "book_return"]
    assert booked.tool == "book_return"


def test_a_nested_if_with_no_else_ends_as_its_outer_side_does() -> None:
    source = (
        "c1 = find_parcel(parcel_id=parcel_id)\n"
        "if c1.parcel.state in ('lost',):\n"
        "    if c1.parcel.weight_g in (1,):\n"
        "        c2 = notify(parcel_id=parcel_id)\n"
        "    return c1\n"
        "return c1\n"
    )
    assert _ran(source) == (
        "c1 = find_parcel(parcel_id=parcel_id)\n"
        "if c1.parcel.state in ('lost',):\n"
        "    if c1.parcel.weight_g in (1,):\n"
        "        c2 = notify(parcel_id=parcel_id)\n"
        "        return c1\n"
        "    else:\n"
        "        return c1\n"
        "else:\n"
        "    return c1"
    )


def test_in_a_string_is_refused_as_the_substring_test_it_is() -> None:
    with pytest.raises(ProgramError, match="line 2: `in` a string tests a substring"):
        read_program(
            "c1 = find_parcel(parcel_id=parcel_id)\nif c1.parcel.state in 'a, b':\n"
            "    return c1\nreturn c1\n"
        )


#: A tool returning an array of strings, a string and an object, each declared.
LISTING = {
    "g": read_contract(
        {
            "name": "g",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {
                    "xs": {"type": "array", "items": {"type": "string"}},
                    "s": {"type": "string"},
                    "o": {"type": "object", "properties": {"p": {"type": "string"}}},
                },
                "required": ["xs", "s", "o"],
            },
        }
    )
}
_KEYED = "test a key on an object alone: `in` an array is membership, and a loop reads one"
_READS = "reads (line 2)"
_LOOPED = "loop over an array alone: Python walks a string's characters and an object's keys"


@pytest.mark.parametrize(
    ("source", "refuted"),
    [
        (
            'r = g()\nif "p" in r.xs:\n    return r.s\nstop(r)\n',
            f"refuted: r.xs is an object, whose keys `in` {_READS}; [] lies outside; {_KEYED}",
        ),
        (
            'r = g()\nif "a" in r.s:\n    return r.s\nstop(r)\n',
            f"refuted: r.s is an object, whose keys `in` {_READS}; '' lies outside; {_KEYED}",
        ),
        (
            "r = g()\nfor ch in r.s:\n    return ch\nstop(r)\n",
            f"refuted: r.s is an array, whose items `for` {_READS}; '' lies outside; {_LOOPED}",
        ),
    ],
)
def test_a_test_python_reads_otherwise_is_refuted(source: str, refuted: str) -> None:
    # Python reads `"p" in ["p"]` and `"a" in "pa"` true and walks "pa"'s characters, where a
    # run reads a key and an array's items: the program means otherwise in its own language.
    task = read_task("a string", {}, {"type": "string"}, stops={"g": {}})
    checked = critique(source, LISTING, task)
    assert not checked.verification.verified
    assert refuted in checked.notes


@pytest.mark.parametrize(
    "source",
    [
        'r = g()\nif "p" in r.o:\n    return r.o.p\nstop(r)\n',
        "r = g()\nfor x in r.xs:\n    return x\nstop(r)\n",
    ],
)
def test_a_key_test_on_an_object_and_a_loop_on_an_array_are_proven(source: str) -> None:
    task = read_task("a string", {}, {"type": "string"}, stops={"g": {}})
    checked = critique(source, LISTING, task)
    assert checked.verification.verified, checked.notes


#: A tool taking any JSON value, and a task its result's count meets.
TAKING = {
    "f": read_contract(
        {
            "name": "f",
            "inputSchema": {"type": "object", "properties": {"x": {}}, "required": ["x"]},
            "outputSchema": {
                "type": "object",
                "properties": {"n": {"type": "integer"}, "v": {}},
                "required": ["n", "v"],
            },
        }
    )
}
COUNT = read_task("an n", {}, {"type": "integer"}, stops={"f": {}})


# The innermost value is 2, which no boolean equals: Python's equality and JSON's part on none
# of these tests.
def _arrays(depth: int) -> str:
    return "[" * depth + "2" + "]" * depth


def _objects(depth: int) -> str:
    return '{"a": ' * depth + "2" + "}" * depth


@pytest.mark.parametrize(
    ("written", "line"),
    [
        (lambda d: f"c1 = f(x={_arrays(d)})\nreturn c1.n\n", 1),
        (lambda d: f"c1 = f(x={_objects(d)})\nreturn c1.n\n", 1),
        (lambda d: f"c1 = f(x=1)\nif c1.v in ({_arrays(d)},):\n    return c1.n\nstop(c1)\n", 2),
        (lambda d: f"c1 = f(x=1)\nif c1.v in (2, {_objects(d)}):\n    return c1.n\nstop(c1)\n", 2),
    ],
)
def test_a_constant_nesting_past_the_bound_is_refused_at_its_line(
    written: Callable[[int], str], line: int
) -> None:
    # valgebra compiles no set past 128 levels, an array two a level: a 64-deep array argument
    # and a 126-deep object in a test escaped the critic as the compiler's own errors.
    assert critique(written(MAX_NESTING), TAKING, COUNT).verification.verified
    for depth in (MAX_NESTING + 1, 64, 126, 127):
        with pytest.raises(ProgramError, match=f"^line {line}: a constant nests {depth} levels"):
            read_program(written(depth))


def test_a_program_past_the_value_bound_is_refused_with_its_count() -> None:
    # A list of n items is n + 1 values: the list and each item.
    at = f"c1 = f(x={list(range(MAX_VALUES - 1))})\nreturn c1.n\n"
    assert critique(at, TAKING, COUNT).verification.verified
    past = f"c1 = f(x={list(range(MAX_VALUES))})\nreturn c1.n\n"
    with pytest.raises(
        ProgramError, match=f"constants hold {MAX_VALUES + 1} JSON values"
    ) as raised:
        read_program(past)
    assert str(raised.value).endswith(
        f"and keys, past {MAX_VALUES}: valgebra compiles each into the sets the verifier asks of"
    )


def test_repair_hands_a_constant_past_the_bound_back_and_goes_on() -> None:
    sources = iter([f"c1 = f(x={_objects(127)})\nreturn c1.n\n", "c1 = f(x=1)\nreturn c1.n\n"])
    repaired = repair(lambda _: next(sources), TAKING, COUNT)
    (_, first), (_, second) = repaired.rounds
    assert first == "line 1: a constant nests 127 levels, past 32"
    assert isinstance(second, critic.Critique)
    assert second.accepted


#: A tool of an input `x` and one of none, and a task starting from `x`.
NAMED = {
    "f": read_contract(
        {
            "name": "f",
            "inputSchema": {"type": "object", "properties": {"x": {}}, "required": ["x"]},
            "outputSchema": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
            },
        }
    ),
    "h": read_contract(
        {
            "name": "h",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
            },
        }
    ),
}
FROM_X = read_task("an n", {"x": {"type": "integer"}}, {"type": "integer"})


@pytest.mark.parametrize(
    ("source", "refused"),
    [
        (
            "@cache\ndef plan(x):\n    c1 = f(x=x)\n    return c1.n\n",
            "line 1: a program's function has no decorator: Python runs what it returns",
        ),
        (
            "f = h()\nc2 = f(x=1)\nreturn c2.n\n",
            "line 2: f is a name the program binds, so Python calls the value it holds",
        ),
        (
            "f = h()\nc2 = f(x=1)\nc3 = f(x=2)\nreturn c3.n\n",
            "line 2: f is a name the program binds, so Python calls the value it holds",
        ),
        (
            "f = h()\nif f.n in (1,):\n    c2 = f(x=1)\n    return c2.n\nreturn f.n\n",
            "line 3: f is a name the program binds, so Python calls the value it holds",
        ),
        (
            # A key test reads the value `f` holds, as Python does; the call is the refusal.
            'f = h()\nif "n" in f:\n    c2 = f(x=1)\n    return c2.n\nreturn f.n\n',
            "line 3: f is a name the program binds, so Python calls the value it holds",
        ),
        (
            # So does one of a field the value holds, by an attribute or a subscript.
            'f = h()\nif "n" in f.a:\n    c2 = f(x=1)\n    return c2.n\nreturn f.n\n',
            "line 3: f is a name the program binds, so Python calls the value it holds",
        ),
        (
            'f = h()\nif "n" in f["a"]:\n    c2 = f(x=1)\n    return c2.n\nreturn f.n\n',
            "line 3: f is a name the program binds, so Python calls the value it holds",
        ),
        (
            "f = h()\nif x not in f.x:\n    return x\nreturn x\n",
            "line 2: f is a name the program binds, so Python calls the value it holds",
        ),
        (
            'f = h()\nif x in f["x"]:\n    return x\nreturn x\n',
            "line 2: f is a name the program binds, so Python calls the value it holds",
        ),
        (
            'tools = h()\nif x not in tools.f["x"]:\n    return x\nreturn x\n',
            (
                "line 2: tools is a name the program binds, so Python reads each tool off the"
                " value it holds"
            ),
        ),
        (
            "tools = h()\nc2 = tools.f(x=1)\nreturn c2.n\n",
            (
                "line 2: tools is a name the program binds, so Python reads each tool off the"
                " value it holds"
            ),
        ),
        (
            "tools = h()\nif x in tools.f.x:\n    return x\nreturn x\n",
            (
                "line 2: tools is a name the program binds, so Python reads each tool off the"
                " value it holds"
            ),
        ),
        (
            "c1 = f(g(y=1))\nreturn c1.n\n",
            "line 1: a call passes every argument by name",
        ),
        (
            "def plan(x):\n    stop = f(x=x)\n    stop(stop)\n",
            "line 3: stop is a name the program binds, so Python calls the value it holds",
        ),
        (
            (
                "ToolError = h()\ntry:\n    c2 = f(x=1)\nexcept ToolError:\n    return x\n"
                "return c2.n\n"
            ),
            (
                "line 4: ToolError is a name the program binds, so Python tests the error against"
                " the value it holds"
            ),
        ),
        (
            (
                "def plan(x, ToolError):\n    try:\n        c1 = f(x=x)\n    except ToolError:\n"
                "        return x\n    return c1.n\n"
            ),
            (
                "line 4: ToolError is a name the program binds, so Python tests the error against"
                " the value it holds"
            ),
        ),
        (
            "try:\n    c1 = f(x=1)\nexcept ToolError as x:\n    return x\nreturn c1.n\n",
            "line 3: x is a task input, so Python binds the error to it and clears it",
        ),
        (
            "c0 = h()\ntry:\n    c1 = f(x=1)\nexcept ToolError as c0:\n    c2 = h()\nreturn c0.n\n",
            "line 4: c0 is a name the program binds, so Python binds the error to it and clears it",
        ),
        (
            (
                "c0 = h()\ntry:\n    c1 = f(x=1)\nexcept ToolError as c0:\n    return x\n"
                "try:\n    c2 = f(x=2)\nexcept ToolError as x:\n    return x\nreturn c0.n\n"
            ),
            "line 4: c0 is a name the program binds, so Python binds the error to it and clears it",
        ),
        (
            (
                "try:\n    c1 = f(x=1)\nexcept ToolError as f:\n    c2 = f(x=2)\n    return c2.n\n"
                "return c1.n\n"
            ),
            "line 3: f is a name the program reads, so Python binds the error to it and clears it",
        ),
        (
            "try:\n    c1 = f(x=1)\nexcept ToolError as e:\n    return e\nreturn c1.n\n",
            "line 3: e is a name the program reads, so Python binds the error to it and clears it",
        ),
        (
            (
                "try:\n    c1 = f(x=1)\nexcept ToolError as e:\n    if e.n == 1:\n"
                "        return x\n    return x\nreturn c1.n\n"
            ),
            "line 3: e is a name the program reads, so Python binds the error to it and clears it",
        ),
        (
            (
                "try:\n    c1 = f(x=1)\nexcept ToolError as e:\n    for i in e.ns:\n"
                "        c2 = f(x=i)\n    return x\nreturn c1.n\n"
            ),
            "line 3: e is a name the program reads, so Python binds the error to it and clears it",
        ),
        (
            "try:\n    c1 = tools.f(x=1)\nexcept ToolError as tools:\n    return x\nreturn c1.n\n",
            (
                "line 3: tools is a name the program reads, so Python binds the error to it and"
                " clears it"
            ),
        ),
        (
            # A key test of a field below a key's subscript reads no name off its holder.
            (
                'def plan(g):\n    c1 = g()\n    if "k" in c1["a b"].z:\n        return c1\n'
                "    stop(c1)\n"
            ),
            "line 2: g is a name the program binds, so Python calls the value it holds",
        ),
        (
            (
                "try:\n    c1 = f(x=1)\nexcept ToolError as ToolError:\n    return x\n"
                "try:\n    c2 = f(x=2)\nexcept ToolError:\n    return x\nreturn c2.n\n"
            ),
            (
                "line 3: ToolError is a name the program reads, so Python binds the error to it"
                " and clears it"
            ),
        ),
        (
            "def plan(x, y):\n    c1 = f(x=x)\n    return c1.n\n",
            "line 1: y is a parameter no input of the task names",
        ),
        (
            "def plan():\n    c1 = f(x=x)\n    return c1.n\n",
            "line 2: x is an input the function reads and takes no parameter of",
        ),
        (
            "def plan(x, **named):\n    c1 = f(x=x)\n    return c1.n\n",
            "line 1: a program's function takes the task's inputs by name, and no other",
        ),
    ],
)
def test_the_reader_refuses_what_python_would_run_otherwise(source: str, refused: str) -> None:
    # Python runs what `@cache` returns, calls the value `h` returned as `f`, passes a
    # function nothing beside its parameters, and finds no `x` a function does not take. It
    # tests an error against the value a handler's class names, and binds the error to the
    # handler's `as` name, which it clears at the handler's end (The Python Language Reference,
    # 3.15, §8.4.1).
    with pytest.raises(ProgramError, match=f"^{re.escape(refused)}$"):
        critique(source, NAMED, FROM_X)


@pytest.mark.parametrize(
    "source",
    [
        "def plan(x):\n    c1 = f(x=x)\n    return c1.n\n",
        "async def plan(*, x):\n    c1 = await f(x=x)\n    return c1.n\n",
        "c1 = f(x=x)\nreturn c1.n\n",
        "    c1 = f(x=x)\n    return c1.n\n",
        "c1 = h()\nc1 = f(x=c1.n)\nreturn c1.n\n",
        "try:\n    c1 = f(x=x)\nexcept ToolError as e:\n    return x\nreturn c1.n\n",
        "try:\n    c1 = f(x=x)\nexcept tools.ToolError:\n    return x\nreturn c1.n\n",
    ],
)
def test_a_function_taking_the_task_s_inputs_and_a_block_read_as_before(source: str) -> None:
    assert critique(source, NAMED, FROM_X).accepted


def test_the_text_is_walked_for_a_bound_name_only_where_one_is_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A program calling no name it binds is read off its calls, and its text is not walked; nor
    is one holding no handler walked for the name a handler binds the error to."""
    walked = []
    spelled = critic._spelled
    monkeypatch.setattr(critic, "_spelled", lambda module: walked.append(module) or spelled(module))
    handled = []
    cleared = critic._cleared
    monkeypatch.setattr(critic, "_cleared", lambda *read: handled.append(read) or cleared(*read))
    assert critique("def plan(x):\n    c1 = f(x=x)\n    return c1.n\n", NAMED, FROM_X).accepted
    assert walked == handled == []
    with pytest.raises(ProgramError, match=r"^line 2: f is a name the program binds"):
        critique("f = h()\nc2 = f(x=1)\nreturn c2.n\n", NAMED, FROM_X)
    assert len(walked) == 1
    guarded = "try:\n    c1 = f(x=x)\nexcept ToolError as e:\n    return x\nreturn c1.n\n"
    assert critique(guarded, NAMED, FROM_X).accepted
    assert (len(walked), len(handled)) == (1, 1)


@pytest.mark.parametrize(("tests", "read"), [(12, True), (13, False)])
def test_a_program_past_the_path_bound_is_refused_with_its_count(tests: int, *, read: bool) -> None:
    # Each `if` whose sides run on doubles the paths: twelve in a row are MAX_PATHS.
    source = "c1 = find_parcel(parcel_id=parcel_id)\n" + "".join(
        f"if c1.parcel.weight_g in ({i},):\n    c{i + 2} = notify(parcel_id=parcel_id)\n"
        for i in range(tests)
    )
    source += "return c1\n"
    if read:
        read_program(source)
    else:
        with pytest.raises(
            ProgramError, match=f"runs {2**tests} paths, past {MAX_PATHS}"
        ) as raised:
            read_program(source)
        assert str(raised.value).endswith(
            "each `if` in a row that runs on doubles them; end a side with a return or a stop"
        )


@pytest.mark.parametrize("field", [".a", '["a"]'], ids=["attribute", "subscript"])
def test_a_value_is_read_at_most_so_many_fields_below_a_variable(field: str) -> None:
    deepest = f"x{field * MAX_FIELDS}"
    for source in (f"return {deepest}\n", f"if {deepest} == 'y':\n    return x\nreturn x\n"):
        read_program(source)
        refused = f"^line 2: a value is read at most {MAX_FIELDS} fields below a variable$"
        with pytest.raises(ProgramError, match=refused):
            read_program("pass\n" + source.replace(deepest, deepest + field))


@pytest.mark.parametrize(("calls", "read"), [(MAX_CALLS, True), (MAX_CALLS + 1, False)])
def test_a_program_past_the_call_bound_is_refused_with_its_count(calls: int, *, read: bool) -> None:
    # A straight line, and a test whose sides share what follows it, which counts once.
    source = "c1 = find_parcel(parcel_id=parcel_id)\nif c1.parcel.weight_g in (1,):\n"
    source += "    c2 = notify(parcel_id=parcel_id)\n"
    source += "".join(f"c{i} = notify(parcel_id=parcel_id)\n" for i in range(3, calls + 1))
    source += "return c1\n"
    if read:
        read_program(source)
    else:
        with pytest.raises(ProgramError, match=f"writes {calls} calls, past {MAX_CALLS}") as raised:
            read_program(source)
        assert str(raised.value).endswith(
            "the verifier holds what a path returned at each call it walks, so its walk grows "
            "with the square of a path's calls"
        )


_STALE = (
    "c1 = estimate_pose(object_id=o)\nc2 = walk_to(object_id=o)\n"
    "c3 = grasp(object_id=o, distance_m=c1.distance_m)\nreturn c3.grasp_id\n"
)
_ELSEWHERE = (
    "c1 = estimate_pose(object_id=o)\n"
    "c3 = grasp(object_id=p, distance_m=c1.distance_m)\nreturn c3.grasp_id\n"
)


@pytest.mark.parametrize(
    ("source", "remedy"),
    [
        (
            _STALE,
            (
                "read estimate_pose again after the last call that may act before grasp, and "
                "pass that reading"
            ),
        ),
        (_ELSEWHERE, "read estimate_pose for the object_id grasp takes, and pass that reading"),
    ],
    ids=["stale", "another-object"],
)
def test_a_fresh_or_key_refutation_names_the_reading_to_make(source: str, remedy: str) -> None:
    """A value from the source the rule trusts was read at the wrong time or for the wrong key:
    the note names the source and when, or for what, to read it again."""
    robot = read_library(Path(__file__).parent.parent / "examples" / "robot-skills")
    problem = robot.problem("pick, measured")
    notes = critique(source, robot.tools, problem.task, flows=problem.flows).notes
    note = next(note for note in notes if note.startswith("refuted: flow"))
    assert note.endswith(f"; {remedy}")


def test_a_reading_leaves_nothing_shared_to_the_next() -> None:
    """The blocks a reading shares are its own, after one that ends in an error too."""
    running = 'if x in ("a",):\n    c1 = look(x=x)\nreturn x\n'
    read_program(running)
    assert critic._READ.get() is None
    with pytest.raises(ProgramError):
        read_program(running + "return (\n")
    with pytest.raises(ProgramError):
        read_program('if x in ("a",):\n    c1 = look(x=x)\nimport os\nreturn x\n')
    assert critic._READ.get() is None


@pytest.mark.parametrize(
    "step",
    [
        'if x.a{i} in ("p",):\n    c{i} = look(x=x)\n',
        "try:\n    c{i} = look(x=x)\nexcept ToolError:\n    d{i} = look(x=x)\n",
    ],
    ids=["if", "try"],
)
def test_what_follows_each_side_that_runs_on_is_read_once(
    step: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The paths double with each step, and the runs of statements read do not."""
    read = []
    statements = critic._statements
    monkeypatch.setattr(
        critic, "_statements", lambda *a, **k: read.append(a[0]) or statements(*a, **k)
    )
    steps = 11
    read_program("".join(step.format(i=i) for i in range(steps)) + "return x\n")
    assert len(read) <= 2 * steps + 1


def _spec(name: str, inputs: dict[str, Any], output: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
        "outputSchema": output,
    }


def test_a_remedy_tests_the_first_key_a_record_may_lack() -> None:
    # `amount` is required inside `refund`, which the order may lack: the key to test is `refund`,
    # and a test of `amount` inside it is refuted again.
    refund = {
        "type": "object",
        "properties": {"amount": {"type": "number"}},
        "required": ["amount"],
    }
    order = {"type": "object", "properties": {"refund": refund}}
    tools = {"get_order": read_contract(_spec("get_order", {}, order))}
    task = read_task("amount", {}, {"type": "number"})
    found = critique("r = get_order()\nreturn r.refund.amount\n", tools, task)
    remedy = 'test `if "refund" in r:` and read `r.refund.amount`'
    assert any(remedy in note for note in found.notes)


def test_a_remedy_offers_no_test_no_value_can_pass() -> None:
    # Every value of `arches` is an array and `arch` takes a string: no test narrows the array
    # into the argument, and its items may fill it.
    arches = {"type": "array", "items": {"enum": ["x86", "arm"]}}
    run = {"type": "object", "properties": {"arches": arches}, "required": ["arches"]}
    runs = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    tools = {
        "get_run": read_contract(_spec("get_run", {}, run)),
        "runs_on": read_contract(_spec("runs_on", {"arch": {"enum": ["x86", "arm"]}}, runs)),
    }
    source = "r = get_run()\nc = runs_on(arch=r.arches)\nreturn c.n\n"
    found = critique(source, tools, read_task("n", {}, {"type": "integer"}))
    remedy = (
        "no value r.arches may hold lies in runs_on.arch: pass another value, or pass an item, "
        "`for item in r.arches:`"
    )
    assert any(remedy in note for note in found.notes)
    assert not any("test `if r.arches in runs_on.arch:`" in note for note in found.notes)


def test_a_retry_of_a_tool_refusing_what_it_admits_is_told_to_handle_the_error() -> None:
    # A read-only tool refusing some arguments its contract admits refuses a retry again.
    spec = {**_spec("get_total", {"id": {"type": "string"}}, {"type": "number"})}
    spec["annotations"] = {"readOnlyHint": True}
    tools = {"get_total": read_contract(spec, refuses=True)}
    task = read_task("total", {"id": {"type": "string"}}, {"type": "number"})
    found = critique("e = retry(get_total(id=id))\nreturn e\n", tools, task)
    told = (
        "get_total refuses some arguments its contract admits, and refuses a retry of one again: "
        "give this call a `try:`/`except ToolError:` block for the error the attempts leave"
    )
    assert any(note.endswith(told) for note in found.notes), found.notes
    assert not any("retry only a read-only" in note for note in found.notes)


def test_a_retry_of_a_refusing_tool_following_its_remedy_is_accepted_weak() -> None:
    spec = _spec("get_total", {"id": {"type": "string"}}, {"type": "number"})
    spec["annotations"] = {"readOnlyHint": True}
    tools = {"get_total": read_contract(spec, refuses=True)}
    task = read_task("total", {"id": {"type": "string"}}, {"type": "number"}, stops={"id": {}})
    tried = "try:\n    e = retry(get_total(id=id))\nexcept ToolError:\n    stop(id)\nreturn e\n"
    found = critique(tried, tools, task)
    # Every link is proven, and the one stop is on the error, which the task tolerates.
    assert found.verified, found.notes
    assert found.weak


def _flag_tools() -> dict[str, Any]:
    def tool(name: str, args: dict[str, Any], out: dict[str, Any]) -> Any:
        listing = {
            "name": name,
            "inputSchema": {"type": "object", "properties": args, "required": [*args]},
            "outputSchema": {"type": "object", "properties": out, "required": [*out]},
        }
        return read_contract(listing)

    return {
        "f": tool("f", {"x": {"type": "integer"}}, {"f": {"type": "integer"}}),
        "h": tool("h", {}, {"k": {"type": "integer"}}),
    }


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("f = h()\nc2 = tools.f(x=1)\nreturn c2.f\n", None),
        ("f = h()\nc2 = f(x=1)\nreturn c2.f\n", 2),
        ("c1 = tools.f(x=1)\nf = h()\nc3 = f(x=2)\nreturn c3.f\n", 3),
        ("f = h()\nif f.k in f.x:\n    return f.k\nelse:\n    stop(f)\n", 2),
    ],
    ids=["the-module-s-attribute", "a-bare-call", "after-a-module-call", "a-tested-argument"],
)
def test_a_name_the_program_binds_is_refused_where_python_reads_it_as_the_tool(
    source: str, line: int | None
) -> None:
    # `tools.f` is read off the module, which no binding changes, so binding `f` refused nothing
    # Python would run otherwise; a refusal was placed at the first attribute named `f`.
    task = read_task("t", {}, {"type": "integer"})
    if line is None:
        assert critique(source, _flag_tools(), task).accepted
        return
    said = f"line {line}: f is a name the program binds, so Python calls the value it holds"
    with pytest.raises(ProgramError, match=f"^{said}$"):
        critique(source, _flag_tools(), task)


#: A label only a tool gives, so a task returning one calls a tool for it.
LABEL = {"type": "string", "pattern": "^lbl_[0-9]+$"}


def _a_b_tools(names: tuple[str, ...] = ("a.b", "h")) -> dict[str, Contract]:
    """Return tools `a.b`, called `a_b`, and `h`, each taking a string `c` and giving a label."""
    out = {"type": "object", "properties": {"o": LABEL}, "required": ["o"]}
    schema = {"type": "object", "properties": {"c": {"type": "string"}}, "required": ["c"]}
    return {
        name: read_contract({"name": name, "inputSchema": schema, "outputSchema": out})
        for name in names
    }


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("c1 = a_b(c=a_b)\nreturn c1.o\n", 1),
        ("c1 = h()\nc2 = a_b(c=c1.o)\nreturn c2.o\n", 2),
        ("c1 = h()\nif c1.o in a_b.c:\n    return c1.o\nstop(c1)\n", 2),
        ("c1 = h()\nif c1.o not in a_b.c:\n    stop(c1)\nreturn c1.o\n", 2),
        ("c1 = tools.a_b(c=a_b)\nreturn c1.o\n", None),
        ("c1 = h()\nif c1.o in tools.a_b.c:\n    return c1.o\nstop(c1)\n", None),
        ("def plan(a_b):\n    c1 = a_b(c=a_b)\n    return c1.o\n", 2),
        ("def plan():\n    c1 = a_b(c='g')\n    return c1.o\n", None),
    ],
    ids=[
        "read-too",
        "called-alone",
        "a-tested-argument",
        "a-tested-argument-under-not-in",
        "off-the-module",
        "tested-off-the-module",
        "a-parameter",
        "a-function-not-taking-it",
    ],
)
def test_a_call_by_a_task_input_s_name_is_refused_where_python_calls_the_input(
    source: str, line: int | None
) -> None:
    """The tool `a.b` is called `a_b`, the name of a task input: a block holds the input under
    it, and a function the input it takes as a parameter."""
    tools, task = _a_b_tools(), read_task("t", {"a_b": {"type": "string"}}, {"type": "string"})
    if line is None:
        critique(source, tools, task)
        return
    kind = "a name the program binds" if "def plan(a_b)" in source else "a task input"
    with pytest.raises(ProgramError) as refused:
        critique(source, tools, task)
    assert str(refused.value) == f"line {line}: a_b is {kind}, so Python calls the value it holds"


def test_the_planner_s_program_calls_a_tool_an_input_s_name_spells_off_the_tools_module() -> None:
    # The input `a_b` spells `a.b`'s alias, and the program reads it, so `render` writes the call
    # off the module, which reads back as the program verified; the bare call reads the input.
    tools, task = _a_b_tools(("a.b",)), read_task("t", {"a_b": {"type": "string"}}, LABEL)
    program = plan(tools, task).program
    assert program is not None
    text = render(program, held=task.held)
    assert text == render(program) == "c1 = tools.a_b(c=a_b)\nreturn c1.o"
    assert critique(text, tools, task).accepted
    with pytest.raises(ProgramError, match=r"^line 1: a_b is a task input"):
        critique(text.replace("tools.", ""), tools, task)


#: The capital U in mathematical Fraktur, which a name's NFKC form reads as `U`.
FRAKTUR_U = "\N{MATHEMATICAL FRAKTUR CAPITAL U}"


@pytest.mark.parametrize(
    ("name", "called", "refused"),
    [
        (FRAKTUR_U, "U", "U"),
        (FRAKTUR_U, FRAKTUR_U, "U"),
        (FRAKTUR_U, "V", None),
        ("U", "U", "U"),
    ],
    ids=["called-plain", "called-as-the-input-spells-it", "another-tool", "the-same-letters"],
)
def test_an_input_is_held_by_the_name_python_reads_it_by(
    name: str, called: str, refused: str | None
) -> None:
    """Python reads a name in its NFKC form, so an input in Fraktur holds the name `U` a tool's
    alias is: `read_task` refuses such an input, and the reader, handed one, folds it."""
    source = f"c1 = {called}()\nreturn c1.o\n"
    if refused is None:
        assert read_program(source, [name]) == read_program(source)
        return
    said = f"line 1: {refused} is a task input, so Python calls the value it holds"
    with pytest.raises(ProgramError, match=f"^{re.escape(said)}$"):
        read_program(source, [name])


@pytest.mark.parametrize(
    ("source", "said"),
    [
        ("c1 = tools.f(x=tools)\nreturn c1.n\n", "line 1: tools is a task input"),
        (
            "def plan(tools):\n    c1 = tools.f(x=tools)\n    return c1.n\n",
            "line 2: tools is a name the program binds",
        ),
        ("c1 = f(x=tools)\nreturn c1.n\n", None),
        (
            "try:\n    c1 = f(x=tools)\nexcept tools.ToolError:\n    return tools\nreturn c1.n\n",
            "line 3: tools is a task input",
        ),
    ],
    ids=["a-block", "a-function", "the-bare-name", "a-handler"],
)
def test_a_task_input_named_tools_holds_the_name_each_tool_is_read_off(
    source: str, said: str | None
) -> None:
    task = read_task("an n", {"tools": {"type": "integer"}}, {"type": "integer"})
    if said is None:
        assert critique(source, NAMED, task).accepted
        return
    with pytest.raises(ProgramError, match=f"^{re.escape(said)}, so Python reads each tool off"):
        critique(source, NAMED, task)


def test_an_input_handed_to_the_reader_as_toolerror_holds_the_class_a_handler_reads() -> None:
    """`read_task` holds no input so named, and the reader, handed one, reads the handler's class
    off it as Python does: a string, which `except` raises `TypeError` testing an error against."""
    source = "try:\n    c1 = f(x=q)\nexcept ToolError:\n    return q\nreturn c1.n\n"
    said = "line 3: ToolError is a task input, so Python tests the error against the value it holds"
    with pytest.raises(ProgramError, match=f"^{re.escape(said)}$"):
        read_program(source, ["ToolError", "q"])
    assert read_program(source, ["q"]) == read_program(source)


def test_a_claim_ending_as_a_held_value_s_is_no_read_of_a_field() -> None:
    # A policy may be named anything: its claim ending as a held value's names no reference the
    # program reads, and takes no key test, what breaks it being its note.
    named = Link("", "policy .a is a value the program holds", "undecided", ())
    read = Link("", "c1.a is a value the program holds", "undecided", ())
    assert critic._remedy(named, frozenset()) is None
    assert (
        critic._remedy(read, frozenset()) == 'test `if "a" in c1:` and read `c1.a` in that branch'
    )


def test_a_claim_ending_as_a_held_value_s_over_no_expression_offers_no_key_test() -> None:
    # The walk writes a held value's claim over a reference the program wrote, which Python
    # reads; a claim only ending alike may name none, as an undecided policy's named to end so.
    # The guard keeps such a claim from raising out of the remedy: it offers no key test.
    unparsed = Link("", "a b is a value the program holds", "undecided", ())
    named = Link("", "policy never twice is a value the program holds", "undecided", ())
    assert critic._keyed(unparsed) is None
    assert critic._keyed(named) is None
    assert critic._remedy(named, frozenset()) is None


@pytest.mark.parametrize(
    ("argument", "refused"),
    [
        ("(1, 2)", "a constant is a JSON value: no tuple, set, bytes or complex number"),
        ("{1, 2}", "a constant is a JSON value: no tuple, set, bytes or complex number"),
        ("1 + 2", "an argument is a value the program holds or a JSON constant"),
    ],
    ids=["tuple", "set", "expression"],
)
def test_an_argument_no_program_holds_and_no_json_writes_is_refused_by_its_line(
    argument: str, refused: str
) -> None:
    with pytest.raises(ProgramError) as raised:
        read_program(f"c1 = f(x={argument})\nreturn c1\n")
    assert str(raised.value) == f"line 1: {refused}"


@pytest.mark.parametrize(
    ("source", "inputs", "refused"),
    [
        (
            "retry = f()\nc1 = retry(g())\nreturn c1\n",
            None,
            "line 2: retry is a name the program binds, so Python calls the value it holds",
        ),
        ("retry = f()\nc1 = g()\nreturn c1\n", None, None),
        (
            "c1 = f()\nfor g in c1.xs:\n    c2 = g()\nreturn c1\n",
            None,
            "line 3: g is a name the program binds, so Python calls the value it holds",
        ),
        (
            "def program(x):\n    c1 = f(a=x)\n    return y\n",
            ["x", "y"],
            "line 3: y is an input the function reads and takes no parameter of",
        ),
        (
            "def program(x):\n    if y in (1,):\n        return x\n    return y\n",
            ["x", "y"],
            "line 2: y is an input the function reads and takes no parameter of",
        ),
    ],
    ids=[
        "retry-bound-and-called",
        "retry-bound-alone",
        "a-loop-s-item-called",
        "an-input-returned",
        "an-input-read-first-in-a-test",
    ],
)
def test_a_name_a_program_binds_calls_or_returns_is_read_as_python_reads_it(
    source: str, inputs: list[str] | None, refused: str | None
) -> None:
    if refused is None:
        read_program(source, inputs)
        return
    with pytest.raises(ProgramError) as raised:
        read_program(source, inputs)
    assert str(raised.value) == refused


_TESTED = "test `if {} in {}:` and make the call in that branch"
_APART = "no value c1.x may hold lies in t.a: pass another value"


#: The arguments of the tools ``t`` and ``send``, as a program writes them.
_PLACES = frozenset({"t.a", "t_b.c", 'send["from"]'})


@pytest.mark.parametrize(
    ("claim", "counterexample", "apart", "remedy"),
    [
        ("c1.x <= t.a", (), False, _TESTED.format("c1.x", "t.a")),
        ("c1.x <= t_b.c", (), False, _TESTED.format("c1.x", "t_b.c")),
        ('c1.x <= send["from"]', (), False, _TESTED.format("c1.x", 'send["from"]')),
        ('c1["a <= t.a"] <= t.a', (), False, _TESTED.format('c1["a <= t.a"]', "t.a")),
        ("X1.v <= t.a", (), False, _TESTED.format("X1.v", "t.a")),
        ("'v' <= t.a", (), False, "write a constant t.a admits"),
        ("True <= t.a", (), False, "write a constant t.a admits"),
        ("False <= t.a", (), False, "write a constant t.a admits"),
        ("None <= t.a", (), False, "write a constant t.a admits"),
        ("c1.x <= t.a", ([1],), True, _APART + ", or pass an item, `for item in c1.x:`"),
        ("c1.x <= t.a", (5,), True, _APART),
        ("c1.x <= t.a", (), True, _APART),
        ("return x <= goal", (), False, None),
        ("return c1.x <= t.a", (), False, None),
        ("c1.x <= goal", (), False, None),
        ("c1.x <= t.b", (), False, None),
        ("c1.x", (), False, None),
    ],
)
def test_a_binding_s_remedy_tests_it_in_writes_a_constant_or_passes_another_value(
    claim: str,
    counterexample: tuple[Any, ...],
    *,
    apart: bool,
    remedy: str | None,
) -> None:
    # A claim names an argument as the program writes it, one of `_PLACES`: no text is split, so
    # a subscripted argument and a key holding ` <= ` read as written.
    link = Link("then", claim, "refuted", counterexample)
    assert critic._guard(link, _PLACES, apart=apart) == remedy
    if not apart:
        assert critic._guard(link, _PLACES) == remedy
    assert critic._guard(link, frozenset()) is None


@pytest.mark.parametrize(
    ("source", "refused"),
    [
        (
            "c1 = f()\nfor a, b in c1.xs:\n    c2 = g()\nreturn c1\n",
            "line 2: a loop names one item and has no `else`",
        ),
        (
            "c1 = f()\nfor a in c1.xs:\n    c2 = g()\nelse:\n    c3 = g()\nreturn c1\n",
            "line 2: a loop names one item and has no `else`",
        ),
        ("c1 = f()\nreturn c1.x.y()\n", "line 2: a value is a variable and the fields below it"),
        ("c1 = f(**{'a': 1}, **x)\nreturn c1\n", "line 1: a call passes every argument by name"),
        ("c1 = f(*x)\nreturn c1\n", "line 1: a call passes every argument by name"),
        ("c1 = f(**{1: 2})\nreturn c1\n", "line 1: a call passes every argument by name"),
        (
            "c1 = f()\nreturn c1[0]\n",
            (
                "line 2: a field is read by its name, as `c1.items`, and an array's items by a "
                "loop, `for item in c1.items:`"
            ),
        ),
    ],
    ids=[
        "two-items",
        "an-else",
        "a-call-on-a-field",
        "an-unpacked-name",
        "a-starred-list",
        "a-key-no-name",
        "an-index",
    ],
)
def test_a_loop_a_value_or_a_call_python_would_read_otherwise_is_refused_at_its_line(
    source: str, refused: str
) -> None:
    with pytest.raises(ProgramError) as raised:
        read_program(source)
    assert str(raised.value) == refused


@pytest.mark.parametrize(
    ("value", "written"),
    [
        ("c1.object_id", "c1.object_id"),
        ("c1", "c1"),
        ("'obj_1'", "'obj_1'"),
        ('c1["from"]', "c1['from']"),
        ('{"a": [1, None]}', "{'a': [1, None]}"),
        ("retry(c1.object_id)", "c1.object_id"),
    ],
)
def test_an_assignment_of_no_call_is_answered_with_what_to_write_where_its_name_is_read(
    value: str, written: str
) -> None:
    told = f"line 2: an assignment binds a call's result alone: write `{written}` where `x` is read"
    with pytest.raises(ProgramError, match=f"^{re.escape(told)}$"):
        read_program(f"c1 = detect()\nx = {value}\nc2 = grasp(object_id=x)\nreturn c2\n")
    # Written where the name is read, the value reads: what the answer says to write is admitted.
    read_program(f"c1 = detect()\nc2 = grasp(object_id={written})\nreturn c2\n")


@pytest.mark.parametrize(
    ("line", "told"),
    [
        ("x = c1.object_id + 1", "line 2: an assignment binds a call's result alone"),
        ("x = 1e400", "line 2: an assignment binds a call's result alone"),
        ("c2 = grasp(c1.object_id)", "line 2: a call passes every argument by name"),
        ("__debug__ = c1.object_id", "line 2: cannot assign to __debug__"),
        ("__debug__ = grasp(object_id=c1.object_id)", "line 2: cannot assign to __debug__"),
    ],
    ids=["arithmetic", "no-json-value", "by-position", "debug-no-call", "debug-call"],
)
def test_an_assignment_no_argument_writes_is_told_the_rule_alone(line: str, told: str) -> None:
    # Python's compiler refuses binding `__debug__` before it reads the value bound.
    with pytest.raises(ProgramError, match=f"^{re.escape(told)}$"):
        read_program(f"c1 = detect()\n{line}\nreturn c1\n")


def test_a_critique_draws_its_witness_from_the_examples_given_and_names_the_top_level() -> None:
    """The witness a refuted link names is shrunk from the values tried, the examples given
    among them, so an example moves it; a stop at no branch is placed at the top."""
    looked = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    taking = {"type": "object", "properties": {"k": {"type": "integer", "maximum": 5}}}
    tools = {
        "look": read_contract(
            {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": looked}
        ),
        "take": read_contract({"name": "take", "inputSchema": taking | {"required": ["k"]}}),
    }
    task = read_task("t", {}, True)
    source = "c1 = look()\nc2 = take(k=c1.n)\nstop(c1)\n"
    remedy = "test `if c1.n in take.k:` and make the call in that branch"
    for examples, witness in ((None, 11), ({"c1.n": [77]}, 9)):
        assert critique(source, tools, task, examples=examples).notes == (
            f"refuted: c1.n <= take.k (line 2); {witness} lies outside; {remedy}",
            "uncovered: c1 (at top)",
        )


@pytest.mark.parametrize(
    ("source", "refused"),
    [
        (
            'c1 = f()\nif "" in c1:\n    return c1\nreturn c1\n',
            "line 2: a key is tested by its name, and an empty one is none",
        ),
        (
            "c1 = f()\nc2 = g()\nif c1.x == c2.y:\n    return c1\nreturn c1\n",
            f"line 3: a value is compared for equality with a constant, {_NOT_HELD}",
        ),
        ("c1 = f(1)\nreturn c1\n", "line 1: a call passes every argument by name"),
        (
            "try:\n    c1 = f()\n    c2 = g()\nexcept ToolError:\n    return x\nreturn c1\n",
            "line 1: a try holds one call and one `except ToolError:`",
        ),
        ("", _EMPTY),
        ("\ufeff# to write\n", _EMPTY),
        (
            'c1 = f(x={"a": (1, 2)})\nreturn c1\n',
            "line 1: a constant is a JSON value: no tuple, set, bytes or complex number",
        ),
        (
            "c1 = f(x={1: 2})\nreturn c1\n",
            "line 1: a constant is a JSON value: no tuple, set, bytes or complex number",
        ),
        (
            (
                "c0 = f()\nif c0.x in (1,):\n    try:\n        return c0\n    except ToolError:\n"
                "        return c0\nreturn c0\n"
            ),
            "line 3: a try holds one call and one `except ToolError:`",
        ),
    ],
    ids=[
        "an-empty-key",
        "two-values-compared",
        "a-positional-argument",
        "two-calls-tried",
        "empty",
        "a-comment-after-a-mark",
        "a-record-holding-a-tuple",
        "a-key-no-text",
        "a-try-returning-under-a-test",
    ],
)
def test_a_test_a_call_or_a_try_python_would_read_otherwise_is_refused_at_its_line(
    source: str, refused: str
) -> None:
    with pytest.raises(ProgramError) as raised:
        read_program(source)
    assert str(raised.value) == refused


def test_a_try_whose_call_answers_runs_on_into_what_follows_its_test() -> None:
    """The side's last statement is a try: its call answering, control runs out of it, so
    the return after the test is the side's too, whatever its handler does."""
    source = (
        "c0 = f()\nif c0.x in (1,):\n    try:\n        c1 = g()\n    except ToolError:\n"
        "        return c0\nreturn c1\n"
    )
    assert render(read_program(source)) == (
        "c0 = f()\nif c0.x in (1,):\n    try:\n        c1 = g()\n    except ToolError:\n"
        "        return c0\n    return c1\nelse:\n    return c1"
    )


@pytest.mark.parametrize(
    ("value", "levels"),
    [(5, 0), ([], 1), ({"a": [[1]], "b": [2]}, 3)],
    ids=["a-scalar", "an-empty-list", "the-deepest-sibling"],
)
def test_a_constant_nests_as_deep_as_its_deepest_item(value: Any, levels: int) -> None:
    assert critic._nesting(value) == levels


@pytest.mark.parametrize(
    ("source", "paths"),
    [
        (
            (
                "c1 = f()\ntry:\n    c2 = g()\nexcept ToolError:\n    stop(c1)\n"
                "for x in c1.xs:\n    c3 = h(v=x)\nif c1.y in (1,):\n    return c1\nreturn c2\n"
            ),
            4,
        ),
        (
            (
                "c1 = f()\nif c1.a in (1,):\n    c2 = g()\nif c1.b in (1,):\n    c3 = g()\n"
                "if c1.c in (1,):\n    c4 = g()\nreturn c1\n"
            ),
            8,
        ),
    ],
    ids=["an-error-block-a-loop-and-a-test", "three-tests-in-a-row"],
)
def test_a_program_runs_one_path_per_end_each_block_shared_counted_once(
    source: str, paths: int
) -> None:
    """An error block's ends add to the call's, a loop's body to what follows it, and a test's
    sides to each other; a block the reader shares is counted once, where it is."""
    assert critic._paths(read_program(source), {}) == paths


@pytest.mark.parametrize(
    ("claim", "sources", "remedy"),
    [
        (
            "c1.d from pose was returned after every call to walk_to before grasp",
            ["pose"],
            "read pose again after the last call to walk_to before grasp, and pass that reading",
        ),
        (
            "c1.d from pose was returned after every call before grasp that may act",
            ["pose"],
            "read pose again after the last call that may act before grasp, and pass that reading",
        ),
        (
            "d from d was returned after every call to walk_to before grasp",
            ["d", "pose"],
            (
                "d is the task's and is read once: pass what pose returns after the last call to "
                "walk_to, or call grasp before any call to walk_to"
            ),
        ),
        (
            "d from d was returned after every call to walk_to before grasp",
            ["d", "pose", "look"],
            (
                "d is the task's and is read once: pass what look or pose returns after the last "
                "call to walk_to, or call grasp before any call to walk_to"
            ),
        ),
        (
            "d from d was returned after every call before grasp that may act",
            ["d"],
            "d is the task's and is read once: call grasp before any call that may act",
        ),
    ],
    ids=[
        "calls-the-rule-names",
        "any-call-that-may-act",
        "an-input-a-tool-reads-too",
        "an-input-two-tools-read-too",
        "an-input-no-tool-reads",
    ],
)
def test_a_stale_reading_s_remedy_names_the_calls_it_must_follow(
    claim: str, sources: list[str], remedy: str
) -> None:
    """A task's input is read once, so no program reads it again: the remedy names a tool the
    rule takes a reading from, or the place of the call it is fresh for."""
    sink = {"tool": "grasp", "argument": "d"}
    flow = read_flow({"name": "measured", "sources": sources, "sink": sink, "only": True})
    assert critic._flowing(f"flow measured: {claim}", flow, {"pose", "look", "grasp"}) == remedy


@pytest.mark.parametrize(
    ("more", "remedy"),
    [
        ({}, "pass a value not from find or look"),
        ({"only": True}, "pass a value from find or look"),
        (
            {"cleanedBy": ["check", "ask"]},
            "pass a value not from find or look, or what ask or check returns for it",
        ),
        (
            {"only": True, "endorsed": {"type": "string"}},
            "pass a value from find or look, or test it into the rule's endorsed set first",
        ),
    ],
    ids=["sources", "only", "cleaned", "endorsed"],
)
def test_a_flow_s_remedy_names_each_edit_its_rule_lets_by(
    more: dict[str, Any], remedy: str
) -> None:
    sink = {"tool": "send", "argument": "to"}
    flow = read_flow({"name": "r", "sources": ["look", "find"], "sink": sink, **more})
    assert critic._flowing("flow r: c1.a from find reaches send.to", flow, {"find"}) == remedy


@pytest.mark.parametrize(
    "end",
    ["if c1.y in (1,):\n    return c1\nreturn c1\n", "for z in c1.zs:\n    c4 = k()\nreturn c1\n"],
    ids=["before-a-test", "before-a-loop"],
)
def test_a_binding_crossing_the_observed_types_in_an_error_block_is_noted(end: str) -> None:
    """The error block binds `c1.v`, which the observations type apart from `h.y`, and the
    block is read whatever the program ends in after it."""
    types = Types({("result", "f", ("v",)): 0, ("argument", "h", ("y",)): 1})
    source = "c1 = f()\ntry:\n    c2 = g()\nexcept ToolError:\n    c3 = h(y=c1.v)\n    return c3\n"
    notes = critic._crossed(read_program(source + end), {}, types, frozenset())
    assert notes == ["assumed: the observed calls show c1.v and h.y as two types"]


def test_a_link_s_remedy_reads_no_contracts_where_none_are_given() -> None:
    """With no contracts, no retried tool is read as refusing: its retry's remedy is the plain
    one."""
    link = Link("w", "c1.x <= t.y", "refuted")
    assert critic._remedy(link, frozenset({"t.y"})) == (
        "test `if c1.x in t.y:` and make the call in that branch"
    )
    for where in ("w", "error:find_parcel_again.then", "for:parcel"):
        retried = Link(where, "find_parcel may be retried", "refuted")
        assert critic._remedy(retried, frozenset()) == (
            "retry only a read-only or idempotent tool; give this call a "
            "`try:`/`except ToolError:` block"
        )


@pytest.mark.parametrize(
    ("argument", "refused"),
    [
        ("1e400", "a constant is a finite JSON number, and Python reads this one as inf"),
        ("-1e400", "a constant is a finite JSON number, and Python reads this one as -inf"),
        (
            "[1, {'a': 1e400}]",
            "a constant is a finite JSON number, and Python reads this one as inf",
        ),
        (
            "[1e400, [1]]",
            "a constant is a finite JSON number, and Python reads this one as inf",
        ),
        ("...", "a constant is a JSON value, and `...` is none"),
        ("[...]", "a constant is a JSON value, and `...` is none"),
    ],
    ids=[
        "infinite",
        "infinite-below",
        "infinite-inside",
        "infinite-beside-an-array",
        "an-ellipsis",
        "an-ellipsis-inside",
    ],
)
def test_a_constant_python_reads_as_no_json_value_is_refused_naming_it(
    argument: str, refused: str
) -> None:
    with pytest.raises(ProgramError) as raised:
        read_program(f"c1 = f(x={argument})\nreturn c1\n")
    assert str(raised.value) == f"line 1: {refused}"


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("pass\n", 1),
        ("\n\npass\npass\n", 3),
        ("def f():\n    pass\n", 1),
        ("def f():\n    'Nothing.'\n", 1),
        ("'Nothing.'\n", 1),
        ("c1 = f()\nif c1.n == 1:\n    pass\nelse:\n    return c1\n", 2),
    ],
    ids=[
        "a-pass",
        "after-blank-lines",
        "a-function-passing",
        "a-docstring",
        "a-bare-docstring",
        "a-side-passing",
    ],
)
def test_a_block_of_pass_alone_is_refused_at_the_statement_holding_it(
    source: str, line: int
) -> None:
    """A function's body is named by the function, a side by its test, and a program of no
    function by its first statement."""
    with pytest.raises(ProgramError) as refused:
        read_program(source)
    assert str(refused.value) == f"line {line}: a block ends in a return, a stop or a test"


def test_a_text_python_refuses_at_no_line_is_refused_as_at_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Python names no line for a null character, which the reader places itself (test_parsing);
    # a refusal of no line it does not place is refused at none.
    def unplaced(source: str) -> NoReturn:
        raise SyntaxError("refused " + source[:2])

    monkeypatch.setattr(critic, "_parse", unplaced)
    with pytest.raises(ProgramError) as refused:
        read_program("c1 = f()\n")
    assert str(refused.value) == "line ?: refused c1"


@pytest.mark.parametrize(
    ("source", "line"),
    [
        ("c1 = f()\nfor x in c1.xs:\n    c2 = g(v=x)\n", 2),
        ("c1 = f()\ntry:\n    c2 = g()\nexcept ToolError:\n    pass\n", 4),
    ],
    ids=["after-a-loop", "a-handler-passing"],
)
def test_a_block_holding_nothing_is_refused_at_the_statement_it_follows(
    source: str, line: int
) -> None:
    """Nothing follows the loop, and the handler holds a `pass` alone with nothing after it: the
    block that ends neither is named by the line of the statement it belongs to."""
    with pytest.raises(ProgramError) as refused:
        read_program(source)
    assert str(refused.value) == f"line {line}: a block ends in a return, a stop or a test"


def test_a_task_input_s_field_crossing_the_observed_types_is_noted() -> None:
    """The observations type the field `k` of the input `o` apart from `h.y`, which it fills."""
    types = Types({("input", "o", ("k",)): 0, ("argument", "h", ("y",)): 1})
    notes = critic._crossed(read_program("c1 = h(y=o.k)\nreturn c1\n"), {}, types, frozenset({"o"}))
    assert notes == ["assumed: the observed calls show o.k and h.y as two types"]


_ROW = {
    "type": "object",
    "properties": {"kind": {"enum": ["a", "b"]}, "id": {"type": "string"}},
    "required": ["kind", "id"],
    "additionalProperties": False,
}
_ONE = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
#: The note on a return past a call of `empty`, whose result valgebra proves holds no value.
_EMPTIED = (
    "unreached: return {} (at {}); valgebra proves no value is a result of empty, so no execution "
    "returns there"
)
_LEFT = "valgebra proves no value meets the tests of {} on the way, so no execution returns there"


def _emptied() -> dict[str, Contract]:
    """Return `one`, and `empty`, whose output schema admits a record of no value."""
    nothing = {
        "type": "object",
        "properties": {"id": {"type": "string"}, "m": False},
        "required": ["id", "m"],
    }
    return {
        "one": read_contract({"name": "one", "inputSchema": _ONE, "outputSchema": _ONE}),
        "empty": read_contract({"name": "empty", "inputSchema": _ONE, "outputSchema": nothing}),
    }


@pytest.mark.parametrize("errors", [False, True])
def test_a_return_past_a_call_no_value_is_a_result_of_is_noted_and_the_call_refuted(
    *, errors: bool
) -> None:
    """No execution goes on past `empty` but through its error: where none is read, the call is
    executable in no state (Cimatti et al. 2003, Def. 2.1), a link refuted with its remedy; where
    one is, the error ends the run, a gap."""
    task = read_task("a record", {"r": _ONE}, _ONE)
    checked = critique("c1 = empty(id=r.id)\nreturn c1", _emptied(), task, errors=errors)
    refuted = (
        "refuted: empty returns a value (line 1); valgebra proves no value is a result of the "
        "tool, so the call returns none: call another tool, or give the call a "
        "`try:`/`except ToolError:` block for the error it ends in"
    )
    ended = (
        "uncovered: an error of empty; give the call a `try:`/`except ToolError:` block; valgebra "
        "proves no value is a result of empty, so a retry returns none (at top)"
    )
    assert checked.notes == (ended if errors else refuted, _EMPTIED.format("c1", "top"))
    assert not checked.verification.returns
    assert not checked.verified ^ errors
    assert checked.verification.unreached[0].tool == "empty"


def test_each_return_past_a_call_no_value_is_a_result_of_is_noted_once() -> None:
    """Every return after the call, in a later call's error block as at the end, is left without
    an execution reaching it, each noted at the place the call stands, with no test on the way."""
    task = read_task("a record", {"r": _ONE}, _ONE)
    program = (
        "c1 = empty(id=r.id)\ntry:\n    c2 = one(id=r.id)\nexcept ToolError:\n    return r\n"
        "c3 = one(id=c2.id)\nreturn c3"
    )
    checked = critique(program, _emptied(), task, errors=True)
    assert checked.verification.unreached == (
        Unreached("", "r", (), "empty"),
        Unreached("", "c3", (), "empty"),
    )
    assert checked.notes[1:] == (_EMPTIED.format("r", "top"), _EMPTIED.format("c3", "top"))


def test_a_retried_call_no_value_is_a_result_of_is_refuted_on_the_reading_it_rests_on() -> None:
    """No attempt returns, so a retry reads no error; the set is empty read closed alone, an
    assumption the link names."""
    unnamed = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id", "x"]}
    spec = {"name": "empty", "inputSchema": _ONE, "outputSchema": unnamed}
    read_only = spec | {"annotations": {"readOnlyHint": True}}
    tools = {"empty": read_contract(read_only, closed_results=True)}
    task = read_task("a record", {"r": _ONE}, _ONE)
    checked = critique("c1 = retry(empty(id=r.id))\nreturn c1", tools, task, errors=True)
    [link] = [link for link in checked.verification.links if link.verdict == "refuted"]
    assert (link.claim, link.assumed) == (
        "empty returns a value",
        ("the output of empty read closed",),
    )
    assert not read_contract(spec).empty()


def test_a_call_no_value_is_a_result_of_goes_on_through_its_error_block_alone() -> None:
    """The block is the call's one outcome, whatever the errors flag says; under a test the call
    is refuted on the side it stands on."""
    task = read_task("a record", {"r": _ONE}, _ONE)
    handled = (
        "try:\n    c1 = empty(id=r.id)\nexcept ToolError:\n    c1 = one(id=r.id)\n"
        "    return c1\nreturn c1"
    )
    checked = critique(handled, _emptied(), task)
    assert checked.notes == (_EMPTIED.format("c1", "top"),)
    assert checked.verification.returns == ("error:empty",)
    assert checked.verification.proven
    tested = (
        'c1 = one(id=r.id)\nif c1.id in ("a",):\n    c2 = empty(id=r.id)\n    return c2\n'
        "else:\n    return c1"
    )
    checked = critique(tested, _emptied(), task)
    assert [link.where for link in checked.verification.links if link.verdict == "refuted"] == [
        "then"
    ]
    assert checked.verification.returns == ("else",)


@pytest.mark.parametrize(
    ("test", "noted"),
    [('row.kind in ("c",)', True), ('row.kind == "c"', True), ('row.kind in ("a",)', False)],
    ids=["listed", "equal", "met"],
)
def test_a_return_under_a_test_no_value_meets_is_noted_and_decides_nothing(
    test: str, *, noted: bool
) -> None:
    """The return holds its link of no value: a note names it, and the verdicts are as before."""
    rows = {"type": "object", "properties": {"rows": {"type": "array", "items": _ROW}}}
    contracts = {
        "rows": read_contract(
            {
                "name": "rows",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {**rows, "required": ["rows"], "additionalProperties": False},
            }
        ),
        "one": read_contract({"name": "one", "inputSchema": _ONE, "outputSchema": _ONE}),
    }
    task = read_task("the record of the first row of kind c", {}, _ONE)
    source = (
        "c1 = rows()\n"
        "for row in c1.rows:\n"
        f"    if {test}:\n"
        "        c2 = one(id=row.id)\n"
        "        return c2\n"
        "stop(c1)\n"
    )
    checked = critique(source, contracts, task)
    left = f"unreached: return c2 (at for:row.then); {_LEFT.format('row.kind')}"
    assert checked.notes == ("uncovered: c1 (at top)", *[left] * noted)
    assert (checked.verified, checked.weak, checked.verification.returns) == (
        True,
        False,
        () if noted else ("for:row.then",),
    )


def _listing(*members: str) -> dict[str, Contract]:
    """Return a tool of no argument whose `k` lists ``members``, beside a number `n`."""
    fields = {"k": {"enum": [*members]}, "n": {"type": "number"}}
    record = {"type": "object", "properties": fields, "required": ["k", "n"]}
    return {"look": read_contract(_spec("look", {}, record))}


@pytest.mark.parametrize(
    ("tests", "where"),
    [
        ("if c1.k in ('a', 'b'):\n    return c1.n\nstop(c1.k)\n", "else"),
        (
            (
                "if c1.k == 'a':\n    return c1.n\n"
                "elif c1.k == 'b':\n    return c1.n\nelse:\n    stop(c1.k)\n"
            ),
            "else.else",
        ),
    ],
    ids=["one test", "a chain"],
)
def test_a_stop_no_value_reaches_is_noted_where_every_value_meets_the_tests(
    tests: str, where: str
) -> None:
    task = read_task("a number", {}, {"type": "number"})
    checked = critique(f"c1 = look()\n{tests}", _listing("a", "b"), task)
    assert checked.accepted
    left = (
        "valgebra proves no value meets the tests of c1.k on the way, so no execution stops there"
    )
    assert checked.notes == (f"unreached: stop c1.k (at {where}); {left}",)
    # One value past the tests reaches the stop, and it is a gap.
    checked = critique(f"c1 = look()\n{tests}", _listing("a", "b", "c"), task)
    assert checked.notes == (f"uncovered: c1.k (at {where})",)


#: A side no case enters holding a return in an error block, in a loop's body and in a test's.
_NESTED = (
    "    try:\n        c2 = peek()\n    except ToolError:\n        return c1\n"
    "    for x in c2.xs:\n        return c2\n"
    "    if c2.k in ('a',):\n        return c1\n    stop(c2)\n"
)
#: A side no case enters holding a return in an error block beside a test holding another.
_BESIDE = (
    "    try:\n        c2 = peek()\n    except ToolError:\n        return c1\n"
    "    if c2.k in ('a',):\n        return c2\n    stop(c2)\n"
)


@pytest.mark.parametrize(
    ("listed", "side", "unreached"),
    [
        ('"a"', "    return c1\n", ()),
        ('"c"', "    return c1\n", (("case:c1:0.then", "c1", ("c1.k",)),)),
        (
            '"c"',
            _NESTED,
            (
                *(("case:c1:0.then", returned, ("c1.k",)) for returned in ("c1", "c2", "c1")),
                ("case:c1:0.then", "c2", ("c1.k",), "", True),
            ),
        ),
        (
            '"c"',
            _BESIDE,
            (
                *(("case:c1:0.then", returned, ("c1.k",)) for returned in ("c1", "c2")),
                ("case:c1:0.then", "c2", ("c1.k",), "", True),
            ),
        ),
    ],
    ids=["reached-in-one-case", "reached-in-none", "nested", "beside-a-test"],
)
def test_a_return_a_policy_case_reaches_is_noted_only_where_no_case_does(
    listed: str, side: str, unreached: tuple[tuple[Any, ...], ...]
) -> None:
    """A policy splitting the result walks each case: a return one case reaches is reached, and
    a side a case's value misses is not walked, its ends left at the side's place."""
    peek = read_contract(
        {
            "name": "peek",
            "inputSchema": {"type": "object"},
            "outputSchema": {
                "type": "object",
                "properties": {"k": {"enum": ["a", "b"]}, "xs": {"type": "array"}},
                "required": ["k", "xs"],
            },
        }
    )
    split = read_policy(
        {
            "name": "split at a",
            "initial": "s",
            "bad": [],
            "transitions": [
                {
                    "from": "s",
                    "tool": "peek",
                    "result": {"properties": {"k": {"const": "a"}}},
                    "to": "s",
                }
            ],
        }
    )
    source = f"c1 = peek()\nif c1.k in ({listed},):\n{side}stop(c1)\n"
    checked = critique(source, {"peek": peek}, read_task("t", {}, True), policies=[split])
    assert checked.verification.unreached == tuple(Unreached(*one) for one in unreached)
    notes = [note for note in checked.notes if note.startswith("unreached: ")]
    assert [(note.split(" ", 2)[1], *note.split(" ")[2:5:2]) for note in notes] == [
        ("stop" if end[3:] else "return", end[1], f"{end[0]});") for end in unreached
    ]


#: A kind and a record's total, which a program tests one inside the other before a return.
_KINDS = {
    "type": "object",
    "properties": {
        "kind": {"enum": ["a", "b"]},
        "at": {
            "type": "object",
            "properties": {"total": {"type": "integer"}},
            "required": ["total"],
        },
    },
    "required": ["kind", "at"],
}
_UNPROVEN = (
    "valgebra does not prove a value meets the tests of {} on the way, so no execution is proven "
    "to return there"
)


@pytest.mark.parametrize(
    ("answer", "left", "why"),
    [(("c1", None), "unreached", _LEFT), ((None, "c1"), "unproven", _UNPROVEN)],
    ids=["unreached", "unproven"],
)
def test_a_return_left_is_noted_at_its_place_with_each_value_tested_on_the_way(
    answer: tuple[str | None, str | None],
    left: str,
    why: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Where valgebra proves no value meets the tests on the way, or proves neither that some
    does nor that none does, the return is noted at its side, `top` at the top level, naming
    each reference a test narrowed."""
    monkeypatch.setattr(verifier._Walk, "reach", lambda *_: answer)
    look = read_contract(
        {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": _KINDS}
    )
    task = read_task("t", {}, True)
    tested = (
        'c1 = look()\nif c1.kind in ("a",):\n    if c1.at.total in (3,):\n        return c1\n'
        "    stop(c1)\nstop(c1)\n"
    )
    notes = critique(tested, {"look": look}, task).notes
    assert notes[-1] == f"{left}: return c1 (at then.then); {why.format('c1.at.total, c1.kind')}"
    (top,) = critique("c1 = look()\nreturn c1\n", {"look": look}, task).notes
    assert top.startswith(f"{left}: return c1 (at top); ")


_TAGGED = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "tag": {"type": "string"},
        "a": {"type": "object", "properties": {"b": {"type": "string"}}},
        "c": {"type": "object", "properties": {"d": {"type": "string"}}, "required": ["d"]},
    },
    "required": ["id"],
    "additionalProperties": False,
}
_LIMITED = {
    "rows": read_contract(
        {
            "name": "rows",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"rows": {"type": "array", "items": _TAGGED}},
                "required": ["rows"],
                "additionalProperties": False,
            },
        }
    ),
    "one": read_contract(
        {
            "name": "one",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "limit": {"type": "integer", "maximum": 50},
                },
                "required": ["id"],
            },
            "outputSchema": _ONE,
        }
    ),
}
_LIMIT = (
    "refuted: 500 <= one.limit (at for:r.then, line 4); 500 lies outside; write a constant "
    "one.limit admits"
)


@pytest.mark.parametrize(
    ("test", "read", "key", "after"),
    [
        ("r.tag in ('x',)", "r.tag", "tag", _LIMIT),
        ("r.a.b in ('x',)", "r.a.b", "a", _LIMIT),
        ("r.c.d in ('x',)", "r.c.d", "c", _LIMIT),
        ("'b' in r.a", "r.a", "a", _LIMIT),
        ("r.tag not in ('x',)", "r.tag", "tag", _LIMIT),
        ("r.tag in nowhere.x", "r.tag", "tag", "refuted: nowhere is a tool (at for:r, line 3)"),
        ("zz.tag in ('x',)", "zz.tag", "", ""),
    ],
    ids=[
        "a-field",
        "two-keys",
        "a-key-held-below-one-shown",
        "a-key-test",
        "negated",
        "a-tool-the-library-lacks",
        "unbound",
    ],
)
def test_a_test_on_a_field_the_program_may_not_hold_walks_its_sides_with_the_key_shown(
    test: str, read: str, key: str, after: str
) -> None:
    """A run reads the test's value before either side, so a side runs only where every key on
    the path is present: its notes come beside the read's, in one round, and its return is
    reached. A test reading no set, or a value bound to no name, walks neither side."""
    source = (
        "c1 = rows()\nfor r in c1.rows:\n"
        f"    if {test}:\n        c2 = one(id=r.id, limit=500)\n        return c2\nstop(c1)\n"
    )
    notes = critique(source, _LIMITED, read_task("t", {}, _ONE)).notes
    holds = f"refuted: {read} is a value the program holds (at for:r, line 3)"
    keyed = (
        f"; {{'id': ''}} lies outside; test `if \"{key}\" in r:` and read `{read}` in that branch"
    )
    assert notes == (
        holds + (keyed if key else ""),
        *[after] * bool(after),
        "uncovered: c1 (at top)",
    )


_READ_TWICE = "refuted: r.tag is a value the program holds (at for:r, lines 3, 4 and 5)"
_KEY_TAG = '; test `if "tag" in r:` and read `r.tag` in that branch'
_THRICE = "    c2 = one(id=r.tag)\n    c3 = one(id=r.tag)\n    c4 = one(id=r.tag)\n    return c4\n"
#: The call the field is passed to is asked of it as though it were there.
_LACKED = (
    "refuted: r.a.c <= one.limit (at for:r, line {line}); [] lies outside; test `if r.a.c in "
    "one.limit:` and make the call in that branch"
)
_TWO_PLACES = (
    "    if 'a' in r:\n        c2 = one(id=r.tag)\n        return c2\n"
    "    c3 = one(id=r.tag)\n    return c3\n"
)


@pytest.mark.parametrize(
    ("body", "notes"),
    [
        (_THRICE, (f"{_READ_TWICE}; {{'id': ''}} lies outside{_KEY_TAG}",)),
        (
            "    c2 = one(id=r.a.b)\n    c3 = one(id=r.a.b)\n    return c3\n",
            (
                (
                    "refuted: r.a.b is a value the program holds (at for:r, lines 3 and 4); "
                    "{'id': ''} lies outside; test `if \"a\" in r:` and read `r.a.b` in that branch"
                ),
            ),
        ),
        (
            _TWO_PLACES,
            (
                (
                    "refuted: r.tag is a value the program holds (at for:r.then, line 4); "
                    f"{{'id': '', 'a': {{}}}} lies outside{_KEY_TAG}"
                ),
                (
                    "refuted: r.tag is a value the program holds (at for:r.else, line 6); "
                    f"{{'id': ''}} lies outside{_KEY_TAG}"
                ),
            ),
        ),
        (
            "    c2 = one(id=r.a.b)\n    c3 = one(id=r.id, limit=r.a.c)\n    return c3\n",
            (
                (
                    "refuted: r.a.b and r.a.c are values the program holds (at for:r, lines 3 "
                    "and 4); {'id': ''} lies outside; test `if \"a\" in r:` and read `r.a.b` and "
                    "`r.a.c` in that branch"
                ),
                _LACKED.format(line=4),
            ),
        ),
        (
            "    c2 = one(id=r.a.b, limit=r.a.c)\n    return c2\n",
            (
                (
                    "refuted: r.a.b and r.a.c are values the program holds (at for:r, line 3); "
                    "{'id': ''} lies outside; test `if \"a\" in r:` and read `r.a.b` and `r.a.c` "
                    "in that branch"
                ),
                _LACKED.format(line=3),
            ),
        ),
        (
            (
                "    try:\n        c2 = one(id=r.tag)\n    except ToolError:\n        stop(r)\n"
                "    return c2\n"
            ),
            (
                (
                    "refuted: r.tag is a value the program holds (at for:r, line 4); {'id': ''} "
                    f"lies outside{_KEY_TAG}"
                ),
                "uncovered: r (at for:r.error:one)",
            ),
        ),
    ],
    ids=[
        "three-reads",
        "a-key-above",
        "two-places",
        "two-fields",
        "two-fields-one-line",
        "in-a-try",
    ],
)
def test_a_key_test_the_program_lacks_is_noted_once_a_place_with_each_line(
    body: str, notes: tuple[str, ...]
) -> None:
    """Each read of the field is a link, and one key test holds every read of it at one place:
    the reads take one note, naming each line reading them once. Another place takes its own."""
    source = f"c1 = rows()\nfor r in c1.rows:\n{body}stop(c1)\n"
    found = critique(source, _LIMITED, read_task("t", {}, _ONE)).notes
    assert found == (*notes, "uncovered: c1 (at top)")


def test_a_link_and_a_statement_carry_the_line_the_text_writes_them_on() -> None:
    """A text indented whole is read under a function the reader writes before it, and its
    lines are still the text's; a line is no part of what a link or a program says."""
    indented = (
        "    c1 = rows()\n    for r in c1.rows:\n        c2 = one(id=r.tag)\n        return c2\n"
        "    stop(c1)\n"
    )
    program = read_program(indented)
    assert program == read_program(indented.replace("    ", "", 1).replace("\n    ", "\n"))
    assert isinstance(program.end, For)
    assert (program.calls[0].line, program.end.line, program.end.body.calls[0].line) == (1, 2, 3)
    returned, stopped = program.end.body.end, program.end.after.end
    assert isinstance(returned, Return)
    assert isinstance(stopped, Stop)
    assert (returned.line, stopped.line) == (4, 5)
    checked = critique(indented, _LIMITED, read_task("t", {}, _ONE)).verification
    [read] = [link for link in checked.links if link.verdict != "proven"]
    assert (read.line, read) == (3, Link(read.where, read.claim, read.verdict, read.counterexample))


@pytest.mark.parametrize(
    ("key", "test"),
    [("a", '"a"'), ("\U0001f600", "'\U0001f600'"), ("a-\U0001f600", "'a-\U0001f600'")],
    ids=["plain", "past-the-plane", "a-name-holding-one"],
)
def test_a_key_test_s_hint_reads_back_as_the_key_the_reader_tests(key: str, test: str) -> None:
    # JSON escapes a character past the Basic Multilingual Plane as two surrogates, which a
    # Python literal reads as two characters: the hint writes the key as a program does, and the
    # program the hint asks for reads back with that key.
    subject = str(Ref("c1", ("n", key)))
    link = Link("", f"{subject} is a value the program holds", "refuted", ({},))
    assert critic._keyed(link) == f"test `if {test} in c1.n:` and read `{subject}` in that branch"
    end = read_program(f"c1 = f()\nif {test} in c1.n:\n    return {subject}\nstop(c1)\n").end
    assert isinstance(end, Branch)
    assert end.key == key


def test_no_hint_names_a_test_of_the_empty_key_which_the_reader_refuses() -> None:
    subject = str(Ref("c1", ("n", "")))
    link = Link("", f"{subject} is a value the program holds", "refuted", ({},))
    assert subject == 'c1.n[""]'
    assert critic._keyed(link) is None
    with pytest.raises(ProgramError, match="an empty one is none"):
        read_program(f'c1 = f()\nif "" in c1.n:\n    return {subject}\nstop(c1)\n')


def test_a_field_below_an_empty_key_a_record_may_lack_is_noted_with_no_key_test() -> None:
    """The key `c1` may lack is the empty one, which no test the reader reads shows: the note
    offers no test, where one of `x`, the key the read ends on, would leave the read refuted."""
    under = {"type": "object", "properties": {"x": {"type": "string"}}, "required": ["x"]}
    tools = {
        "look": read_contract(_spec("look", {}, {"type": "object", "properties": {"": under}})),
        "send": read_contract(_spec("send", {"m": {"type": "string"}}, {"type": "object"})),
    }
    found = critique(
        'c1 = look()\nc2 = send(m=c1[""].x)\nreturn c2\n', tools, read_task("t", {}, True)
    )
    assert found.verification.lacking == {0: ("",)}
    assert found.notes == (
        'refuted: c1[""].x is a value the program holds (line 2); {} lies outside',
    )


_BODY = (
    "line {}: the loop's body binds {}, which is read past the iteration binding it, where Python "
    "reads what the last iteration bound: give the body's binding a name of its own"
)
_ITEM = (
    "line {}: the loop's item {} is read past the loop, where Python reads the last item: give "
    "the item a name of its own"
)


def _lines(*lines: str) -> str:
    return "".join(f"{line}\n" for line in lines)


@pytest.mark.parametrize(
    ("source", "refused"),
    [
        (
            _lines(
                "c1 = f()", "c2 = g()", "for it in c2.items:", "    c1 = h(s=it)", "return c1.n"
            ),
            (_BODY, 3, "c1"),
        ),
        (
            _lines(
                "c1 = f()",
                "c2 = g()",
                "for it in c2.items:",
                "    c3 = u(k=c1.n)",
                "    c1 = h(s=it)",
                "return c2",
            ),
            (_BODY, 3, "c1"),
        ),
        (
            _lines("c1 = g()", "for it in c1.items:", "    c2 = h(s=it)", "return c2"),
            (_BODY, 2, "c2"),
        ),
        (
            _lines("c1 = g()", "for it in c1.items:", "    c2 = h(s=it)", "return it"),
            (_ITEM, 2, "it"),
        ),
        (
            _lines("c1 = g()", "for c1 in c1.items:", "    c2 = h(s=c1)", "stop(c1)"),
            (_ITEM, 2, "c1"),
        ),
        (
            _lines(
                "c1 = g()",
                "for it in c1.items:",
                "    if it.n in (1,):",
                "        c2 = h(s=it)",
                "    else:",
                "        c3 = u(k=c2.n)",
                "return c1",
            ),
            (_BODY, 2, "c2"),
        ),
        (
            _lines(
                "c1 = g()",
                "for it in c1.items:",
                "    try:",
                "        c2 = h(s=it)",
                "    except ToolError:",
                "        pass",
                "return c2",
            ),
            (_BODY, 2, "c2"),
        ),
        (
            _lines(
                "c1 = g()",
                "for it in c1.items:",
                "    for x in it.xs:",
                "        c2 = h(s=x)",
                "    c3 = u(k=it)",
                "return x",
            ),
            (_BODY, 2, "x"),
        ),
        (
            _lines(
                "c1 = g()",
                "c4 = g()",
                "for it in c1.items:",
                "    try:",
                "        c2 = h(s=it)",
                "    except ToolError:",
                "        c3 = u(k=c4.n)",
                "    c4 = h(s=it)",
                "return c1",
            ),
            (_BODY, 3, "c4"),
        ),
        (
            _lines(
                "c1 = g()",
                "for it in c1.items:",
                "    if it.n in (1,):",
                "        return it",
                "    c2 = h(s=it)",
                "return c2",
            ),
            (_BODY, 2, "c2"),
        ),
        (
            _lines(
                "c1 = g()",
                "c2 = g()",
                "for it in c1.items:",
                "    for x in it.xs:",
                "        c3 = u(k=c2.n)",
                "    c2 = h(s=it)",
                "return c1",
            ),
            (_BODY, 3, "c2"),
        ),
        (
            _lines(
                "c1 = g()",
                "c2 = g()",
                "for it in c1.items:",
                "    c3 = u(k=c2.n)",
                "    for x in it.xs:",
                "        c2 = h(s=x)",
                "return c1",
            ),
            (_BODY, 3, "c2"),
        ),
        (
            _lines(
                "c1 = g()",
                "c2 = g()",
                "for it in c1.items:",
                "    c3 = u(k=c2.n)",
                "    if it.n in (1,):",
                "        c2 = h(s=it)",
                "return c1",
            ),
            (_BODY, 3, "c2"),
        ),
        (
            _lines(
                "c1 = g()",
                "for it in c1.items:",
                "    if it.n in (1,):",
                "        c2 = h(s=it)",
                "    else:",
                "        return c1",
                "return it",
            ),
            (_ITEM, 2, "it"),
        ),
        (
            _lines(
                "c1 = scan(object_id=o)",
                "c2 = scan(object_id=p)",
                "for c1 in c2.items:",
                "    c3 = grasp(object_id=o, distance_m=c1.distance_m)",
                "return c1",
            ),
            (_ITEM, 3, "c1"),
        ),
        (
            _lines(
                "c2 = estimate_pose(object_id=p)",
                "c5 = scan(object_id=o)",
                "for it in c5.items:",
                "    c2 = estimate_pose(object_id=o)",
                "c3 = grasp(object_id=o, distance_m=c2.distance_m)",
                "return c3.grasp_id",
            ),
            (_BODY, 3, "c2"),
        ),
        (
            _lines(
                "c1 = g()",
                "for it in c1.items:",
                "    c2 = h(s=it)",
                "    c3 = u(k=c2.n)",
                "return c1",
            ),
            None,
        ),
        (
            _lines(
                "c1 = g()",
                "for it in c1.items:",
                "    c2 = h(s=it)",
                "for it in c1.items:",
                "    c2 = h(s=it)",
                "return c1",
            ),
            None,
        ),
        (
            _lines(
                "c1 = g()", "for it in c1.items:", "    c1 = h(s=it)", "    return c1", "stop(c1)"
            ),
            None,
        ),
        (
            _lines(
                "c1 = g()", "for it in c1.items:", "    c2 = h(s=it)", "c2 = h(s=c1)", "return c2"
            ),
            None,
        ),
    ],
    ids=[
        "rebound-and-read-after",
        "read-on-the-next-iteration",
        "bound-in-the-body-alone",
        "the-item-read-after",
        "the-item-named-as-its-holder",
        "bound-on-one-side-read-on-the-other",
        "bound-in-a-try-whose-handler-runs-on",
        "an-inner-loop-s-item",
        "read-in-a-handler-before-the-body-binds-it",
        "bound-where-the-test-s-other-side-runs-on",
        "read-in-an-inner-loop-before-the-body-binds-it",
        "read-before-an-inner-loop-binds-it",
        "read-before-a-test-binds-it",
        "the-item-read-after-where-the-test-s-side-runs-on",
        "robot-skills-the-same-loop-its-item-named-as-a-call-s-result",
        "robot-skills-a-loop-rebinds-the-reading-the-grasp-after-it-reads",
        "read-after-its-binding",
        "two-loops-naming-alike",
        "a-body-that-cannot-run-out",
        "bound-again-before-it-is-read",
    ],
)
def test_a_loop_binding_a_name_read_past_its_iteration_is_refused_naming_the_binder(
    source: str, refused: tuple[str, int, str] | None
) -> None:
    """Python scopes no name to an iteration (The Python Language Reference, 3.15, §8.3): a name
    the loop binds that its body reads before binding it, or the program reads past the loop,
    holds what an earlier iteration bound, where the walk reads it as before the loop. A body
    that cannot run out leaves the loop in its first iteration, and past the loop only an empty
    array, which binds nothing."""
    if refused is None:
        read_program(source)
        return
    message, line, name = refused
    with pytest.raises(ProgramError) as raised:
        read_program(source)
    assert str(raised.value) == message.format(line, name)


def test_a_block_runs_on_where_its_error_block_alone_reaches_the_iteration_s_end() -> None:
    # A read handler carries what follows its `try`, so it runs on only where the call's path
    # does; a block built otherwise still runs on through its error block.
    program = read_program(
        _lines("c1 = g()", "for it in c1.items:", "    try:", "        c2 = h(s=it)")
        + _lines("    except ToolError:", "        pass", "return c1")
    )
    assert isinstance(program.end, For)
    body = replace(program.end.body, end=Return(Ref("c2")))
    assert critic._scope(body, {}) == (frozenset({"it"}), True)


def test_the_item_a_task_input_names_read_past_the_loop_is_refused() -> None:
    with pytest.raises(ProgramError) as raised:
        read_program("for c1 in c1.items:\n    pass\nreturn c1\n", ["c1"])
    assert str(raised.value) == _ITEM.format(1, "c1")


def test_loops_in_a_row_are_read_in_work_linear_in_their_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each loop asks what the program past it reads; one memo over the reading answers each
    # block once, where a memo for each loop asked the rest again, its square in all.
    asked = 0
    scope = critic._scope

    def counted(*args: Any) -> Any:
        nonlocal asked
        asked += 1
        return scope(*args)

    monkeypatch.setattr(critic, "_scope", counted)
    counts = []
    # 120 loops in a row nest 120 levels, inside MAX_DEPTH.
    for loops in (60, 120):
        asked = 0
        read_program(
            "c1 = g()\n" + "for it in c1.items:\n    c2 = h(s=it)\n" * loops + "return c1\n"
        )
        counts.append(asked)
    assert counts[1] <= 2 * counts[0] + 4


@pytest.mark.parametrize(
    ("right", "read"),
    [
        ("{'a': 1}", None),
        ("5", None),
        ("None", None),
        ("True", None),
        ("{1, 2}", None),
        ("{1, [2]}", None),
        ("-1", None),
        ("'ab'", "`in` a string tests a substring; list the members as a tuple"),
        ("(1,)", (1,)),
        ("[1, 2]", (1, 2)),
    ],
)
def test_in_is_read_against_a_tuple_or_a_list_display_alone(
    right: str, read: tuple[Any, ...] | str | None
) -> None:
    # Python tests `in` a dict by its keys and raises on a number, `None` or a boolean; a set
    # display hashes, and raises on a list among its items or a value tested that is one.
    source = f"c1 = g()\nif c1.x in {right}:\n    return c1\nstop(c1)\n"
    if isinstance(read, tuple):
        end = read_program(source).end
        assert isinstance(end, Branch)
        assert end.values == read
        return
    with pytest.raises(ProgramError) as raised:
        read_program(source)
    expected = read or "`in` tests a value against listed constants: list them, `in (1,)`"
    assert str(raised.value) == f"line 2: {expected}"


def _held(field: dict[str, Any]) -> dict[str, Contract]:
    return {
        "g": read_contract(
            {
                "name": "g",
                "inputSchema": {"type": "object"},
                "outputSchema": {
                    "type": "object",
                    "properties": {"x": field},
                    "required": ["x"],
                },
                "annotations": {"readOnlyHint": True},
            }
        )
    }


_PARTED = (
    "line 2: Python holds True equal to 1 and False to 0, where a run holds a boolean apart from "
    "every number, and c1.x may hold one where the test lists the other: list both, where both "
    "belong on one side"
)


@pytest.mark.parametrize(
    ("field", "test", "verdict"),
    [
        ({"enum": [True, 1]}, "c1.x == 1", "refused"),
        ({"enum": [True, 1]}, "c1.x in (1,)", "refused"),
        ({"enum": [True, 1]}, "c1.x != 1", "refused"),
        ({"enum": [True, 1]}, "c1.x not in (1,)", "refused"),
        ({"type": ["boolean", "integer"]}, "c1.x in (True,)", "refused"),
        pytest.param(
            {"type": "array", "contains": SPARSE},
            "c1.x in ([0, 'a'],)",
            "refused",
            marks=pytest.mark.left_open,
        ),
        ({"type": "object"}, "c1.x == 2", "read"),
        ({"type": "integer"}, "c1.x == 1", "read"),
        ({"type": "integer"}, "c1.x in (1,)", "read"),
        ({"enum": [True, 1]}, "c1.x in (True, 1)", "read"),
        ({"type": "boolean"}, "c1.x in (True,)", "read"),
        ({"type": "array", "items": {"type": "string"}}, "c1.x in ([1],)", "read"),
    ],
)
def test_a_test_python_s_equality_and_a_run_s_part_on_is_refused_at_its_line(
    field: dict[str, Any], test: str, verdict: str
) -> None:
    # JSON holds a boolean apart from every number (JSON Schema 2020-12 Core, §4.2.2), and
    # Python holds True equal to 1, at any depth: where the field may hold one where the test
    # lists the other, the text would run otherwise than it is read.
    task = read_task("an x", {}, {"type": "object"}, stops={"g": {}})
    source = f"c1 = g()\nif {test}:\n    return c1\nstop(c1)\n"
    if verdict == "read":
        assert critique(source, _held(field), task).verification.verified
        return
    with pytest.raises(ProgramError) as raised:
        critique(source, _held(field), task)
    assert str(raised.value) == _PARTED


def test_a_test_parts_only_where_the_walk_has_not_narrowed_the_other_kind_out() -> None:
    # A test on the way leaves `c1.x` an integer: the second test lists True of a value that can
    # no longer be 1.
    task = read_task("an x", {}, {"type": "object"}, stops={"g": {}})
    narrowed = (
        "c1 = g()\nif c1.x in (2, 3):\n    if c1.x == True:\n        return c1\n"
        "    stop(c1)\nstop(c1)\n"
    )
    assert critique(narrowed, _held({"enum": [True, 2, 3]}), task).verification.verified


@pytest.mark.parametrize("mark", ["", "\ufeff"], ids=["none", "a-byte-order-mark"])
def test_a_byte_order_mark_before_a_program_is_skipped_as_python_skips_it(mark: str) -> None:
    source = f"{_FOUND}return c1\n"
    assert read_program(mark + source) == read_program(source)
    # One past the first is a character of the text, as Python has it.
    with pytest.raises(ProgramError, match=r"^line 1: invalid non-printable character U\+FEFF$"):
        read_program(f"\ufeff\ufeff{source}")


def test_a_call_of_no_tool_left_unbound_is_told_so_where_the_tools_are_known() -> None:
    record = {"type": "object", "properties": {}}
    tools = {
        name: read_contract({"name": name, "inputSchema": record, "outputSchema": record})
        for name in ("find", "robot.wave")
    }
    task = read_task("find", {}, record)

    def told(line: str) -> str:
        with pytest.raises(ProgramError) as refused:
            critique(f"c1 = find()\n{line}\nreturn c1\n", tools, task)
        return str(refused.value)

    assert told("print(c1)") == (
        "line 2: print is no tool, and a program calls the library's tools alone: leave it out"
    )
    # A tool is known by the name Python spells it by, and a method has no name to look up.
    assert told("robot_wave()") == (
        "line 2: a call's result is bound to a name: `c2 = robot_wave(...)`"
    )
    assert told("c1.show()") == "line 2: a call's result is bound to a name: `c2 = tool(...)`"
    # Read with no library, a name is not known to be no tool.
    with pytest.raises(ProgramError, match=r"`c2 = print\(\.\.\.\)`$"):
        read_program("c1 = find()\nprint(c1)\nreturn c1\n")
