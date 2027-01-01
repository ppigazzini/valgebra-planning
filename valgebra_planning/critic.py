"""A program written elsewhere, read from Python, verified, and answered with a critique.

A language model proposes, a sound critic checks (Kambhampati et al. 2024, §3.1): the program's
every link is asked of valgebra by `valgebra_planning.verify.verify`, under the rules the task
is held to, and the answer names each link that is not proven, the value that refutes it where
one is found, and what the author can change: for an argument a value only overlaps, the test
that makes the call safe; for a rule, the order, the source or the error block it needs.

The reader takes the Python an agent writes against typed tool APIs: a function or a bare
block of statements; ``c1 = find_parcel(tracking=tracking)`` or ``tools.find_parcel(...)``,
awaited or not, an ``await`` in a block or an ``async def``; fields as attributes or as string
subscripts; ``return``; ``stop(ref)``; and an argument as a value the program holds or a JSON
constant (``state="delivered"``);
``if``/``elif``/``else`` testing a value against a tool's argument (``ref in tool.argument``),
against a set the library names (``ref in sets.within_reach``),
against a constant (``==``, ``!=``) or constants a tuple or a list lists (``in``, ``not in``),
the two read by JSON's equality and refused where Python's would part from it, or a key of a record
(``"field" in ref``), each test also negated by ``not``, as ``not ref in (...)``, which Python
reads as ``ref not in (...)``; ``retry(tool(...))``; and
``try:`` around one call with ``except ToolError:``; ``for item in ref:`` over an array, or
``for _ in range(10):`` a number of times, whose body ends each iteration where its statements run
out, and which binds no name read past the iteration binding it; and ``pass``. Anything
else is refused by line, never skipped, a statement no path reaches among it, and so is what
Python would run otherwise than it is read: a decorated function, a call to a name the program
binds, a function whose parameters are not the task's inputs, and a text Python's compiler
refuses.
"""

from __future__ import annotations

import ast
import json
import math
import re
import sys
import unicodedata
import warnings
from collections.abc import (
    Callable,
    Collection,
    Container,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from contextvars import ContextVar
from dataclasses import dataclass
from difflib import get_close_matches
from functools import partial
from typing import Any, Literal, NoReturn, overload

from valgebra_planning._alike import proven_as, unsaid
from valgebra_planning._instances import KEYS
from valgebra_planning._valgebra import compile_schema
from valgebra_planning.contracts import (
    Contract,
    Postcondition,
    Slot,
    Task,
    declared_slot,
    item_slots,
    meet,
)
from valgebra_planning.flows import Flow
from valgebra_planning.mining import SlotKey, Types
from valgebra_planning.policy import Policy
from valgebra_planning.program import (
    Block,
    Branch,
    Call,
    Const,
    For,
    Next,
    Ref,
    Return,
    Stop,
    alias,
    aliases,
    counting,
    named,
    quoted,
    slot,
)
from valgebra_planning.verify import Breach, Gap, Link, Sameness, Verification, WalkError, verify

__all__ = ["Critique", "ProgramError", "critique", "read_program"]


class ProgramError(ValueError):
    """A program the reader does not read, with the line that stops it."""


def _fail(node: ast.AST, what: str) -> ProgramError:
    """Return the refusal of ``node``, at the line of the text it stands on."""
    line = getattr(node, "lineno", None)
    return ProgramError(f"line {'?' if line is None else line - _ADDED.get()}: {what}")


#: The lines a reading's parse adds before the text: one where the text, indented whole, is
#: read as a function's body, under the `def` the reader writes before it.
_ADDED: ContextVar[int] = ContextVar("_ADDED", default=0)


def _line(statement: ast.stmt) -> int:
    """Return the line of the text ``statement`` stands on, 1 the first."""
    return statement.lineno - _ADDED.get()


#: The fields a value may be read below a variable. valgebra answers a question on a JSON value
#: nested 25 objects deep in some milliseconds and gives one nested 26 deep up after hundreds, and
#: the verifier asks several a field.
MAX_FIELDS = 24


def _ref(node: ast.expr) -> Ref:
    """Read a variable and the fields below it."""
    path: list[str] = []
    inner = node
    while isinstance(inner, ast.Attribute):
        path.append(inner.attr)
        inner = inner.value
    if isinstance(inner, ast.Name) and len(path) <= MAX_FIELDS:
        path.reverse()
        return Ref(inner.id, tuple(path))
    return _stepped(node)


def _stepped(whole: ast.expr) -> Ref:
    """Read a reference naming a field in brackets, or refuse at its step what is none."""
    path: list[str] = []
    node = whole
    while not isinstance(node, ast.Name):
        if len(path) == MAX_FIELDS:
            raise _fail(whole, f"a value is read at most {MAX_FIELDS} fields below a variable")
        if isinstance(node, ast.Attribute):
            path.append(node.attr)
        elif isinstance(node, ast.Subscript) and isinstance(node.slice, ast.Constant):
            if not isinstance(node.slice.value, str):
                raise _fail(
                    node,
                    "a field is read by its name, as `c1.items`, and an array's items by a loop, "
                    "`for item in c1.items:`",
                )
            path.append(_text(node, node.slice.value))
        else:
            raise _fail(
                whole,
                _bound_inside(node)
                if isinstance(node, ast.NamedExpr)
                else "a value is a variable and the fields below it",
            )
        node = node.value
    return Ref(node.id, tuple(reversed(path)))


def _argument(node: ast.expr) -> Ref | Const:
    """Read an argument: a reference, or a JSON constant written in Python."""
    if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        return _ref(node)
    try:
        value = ast.literal_eval(node)
    except _UNEVALUATED:
        raise _fail(node, "an argument is a value the program holds or a JSON constant") from None
    if not _json(value):
        raise _fail(node, _unwritten(value))
    _deep(node, value)
    _writable(node, value)
    return Const.of(value)


def _unwritten(value: Any) -> str:
    """Return why a value Python reads off a literal is no JSON value, naming what it holds.

    Python reads ``1e400`` as infinity and ``...`` as `Ellipsis`, neither of which JSON writes;
    any other value no JSON value is is a container or a scalar of another type.
    """
    held = [value]
    while held:
        here = held.pop()
        if isinstance(here, float) and not math.isfinite(here):
            return f"a constant is a finite JSON number, and Python reads this one as {here!r}"
        if here is Ellipsis:
            return "a constant is a JSON value, and `...` is none"
        if isinstance(here, list):
            held += here
        elif isinstance(here, dict):
            held += here.values()
    return "a constant is a JSON value: no tuple, set, bytes or complex number"


def _json(value: Any) -> bool:
    """Return whether a Python value is a JSON value, in the types `json.loads` returns."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return not isinstance(value, float) or math.isfinite(value)
    if isinstance(value, list):
        return all(map(_json, value))
    if isinstance(value, dict):
        return all(isinstance(key, str) and _json(item) for key, item in value.items())
    return False


#: What `ast.literal_eval` raises on a literal it does not evaluate, as its documentation names
#: each: a list keying a dictionary or held in a set raises `TypeError`, as Python building the
#: display raises it.
_UNEVALUATED = (ValueError, TypeError, SyntaxError, MemoryError, RecursionError)


def _text(node: ast.AST, name: str, what: str = "a key") -> str:
    r"""Return ``name``, ``what`` a program writes, where it is Unicode text.

    A string literal's escape writes a lone surrogate, as `"\ud800"` in a text of ASCII alone,
    and no record JSON carries is keyed by one: such a name is refused at its line, where
    valgebra would refuse the record holding it. A text holding one is refused as a constant,
    since no request carries it: a call is sent in UTF-8, which writes no surrogate.
    """
    if not name.isascii():
        try:
            name.encode()
        except UnicodeEncodeError:
            what = f"{what} is Unicode text, and {name!r} holds a lone surrogate"
            raise _fail(node, what) from None
    return name


def _writable(node: ast.expr, value: Any) -> None:
    """Refuse at ``node`` a constant whose texts or integers JSON does not carry as written.

    A text or an object's key holding a lone surrogate is no Unicode text (`_text`). JSON writes
    an integer as its decimal digits, which Python writes up to `sys.get_int_max_str_digits`,
    4300 unless set otherwise: a decimal literal past it does not parse, but a hexadecimal one
    does, 3572 `f`s writing 4302 digits. A digit takes more than three bits, so an integer of no
    more bits than three a digit is written whatever it is.
    """
    limit = sys.get_int_max_str_digits()
    held = [value]
    while held:
        here = held.pop()
        if isinstance(here, dict):
            for key in here:
                _text(node, key)
            held += here.values()
        elif isinstance(here, list):
            held += here
        elif isinstance(here, str):
            _text(node, here, "a text constant")
        elif limit and isinstance(here, int) and here.bit_length() > 3 * limit:
            try:
                str(here)
            except ValueError:
                what = (
                    f"an integer constant takes more than {limit} digits, the most Python "
                    "converts to decimal text"
                )
                raise _fail(node, what) from None


def _tool(node: ast.expr) -> str:
    """Read the name a tool is called by: an identifier, its alias where the name is none.

    A typed tool API's namespace, ``tools.find_parcel``, is read as the name after it. Any
    other attribute is refused, where its last name was read: ``g1.grasp`` called ``grasp``,
    a tool of another name, while a tool named ``g1.grasp`` is called by its alias.
    """
    if isinstance(node, ast.Name):
        return node.id
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "tools"
    ):
        return node.attr
    raise _fail(node, "a tool is called by its name, or by its alias where the name has a dot")


def _named(node: ast.expr) -> str | None:
    return node.id if isinstance(node, ast.Name) else None


def _guarded_call(
    statement: ast.Try, rest: Sequence[ast.stmt] = (), *, looping: bool = False
) -> Call:
    """Read ``try: x = tool(...) except ToolError: <block>`` as a call with an error block.

    A handler that runs out runs on into what follows the `try`, as Python runs it.
    """
    if (
        len(statement.body) != 1
        or not isinstance(statement.body[0], ast.Assign)
        or len(statement.handlers) != 1
        or statement.orelse
        or statement.finalbody
    ):
        raise _fail(statement, "a try holds one call and one `except ToolError:`")
    handler = statement.handlers[0]
    if handler.type is None or _tool(handler.type) != "ToolError":
        raise _fail(statement, "a try catches `ToolError` alone")
    if handler.name is not None:
        _bindable(handler, handler.name)
        _CAUGHT.get()[handler.lineno, handler.col_offset] = handler
    call = _call(statement.body[0])
    handled = _block(_onto(handler.body, rest), handler, looping=looping)
    return Call(call.tool, call.bindings, call.result, call.retry, handled, call.line)


#: The handlers a read finds binding the error to a name, by their places in the text: Python
#: clears the name at the handler's end, which `_as_python` reads.
_CAUGHT: ContextVar[dict[tuple[int, int], ast.ExceptHandler]] = ContextVar("_CAUGHT")

#: Whether the program may await: a block, read with Python's top-level `await`, or a function
#: written `async def`. `read_program` sets it, and a plain `def` awaits nothing.
_AWAITS: ContextVar[bool] = ContextVar("_AWAITS", default=True)


def _awaited(value: ast.Await) -> ast.expr:
    """Return what ``value`` awaits; refuse an `await` where Python refuses it.

    Its callers ask whether a value is awaited before calling, a call each call the reader
    reads costing more than the test.
    """
    if not _AWAITS.get():
        raise _fail(value, "'await' outside async function")
    return value.value


def _bindable(node: ast.AST, name: str) -> str:
    """Return ``name``, which a statement binds or a keyword passes; refuse `__debug__`.

    Python's compiler refuses `__debug__` as a name bound, a parameter, a keyword argument and
    a handler's `as`, at the line of the node naming it; a dictionary unpacked into a call may
    hold it as a key. A call's result and its keywords, read at every call, are compared with
    `__debug__` where they stand and passed here where they are it.
    """
    if name == "__debug__":
        raise _fail(node, "cannot assign to __debug__")
    return name


def _call(statement: ast.Assign) -> Call:
    if len(statement.targets) != 1 or not isinstance(statement.targets[0], ast.Name):
        raise _fail(statement, "a call's result is bound to one name")
    # Python's compiler refuses the name before it reads the value.
    result = statement.targets[0].id
    if result == "__debug__":
        _bindable(statement, result)
    value = statement.value
    if isinstance(value, ast.Await):
        value = _awaited(value)
    retry = (
        isinstance(value, ast.Call)
        and _named(value.func) == "retry"
        and len(value.args) == 1
        and not value.keywords
    )
    if retry and isinstance(value, ast.Call):
        value = value.args[0]
        if isinstance(value, ast.Await):
            value = _awaited(value)
    if not isinstance(value, ast.Call):
        raise _fail(statement, _assigned(result, value))
    if value.args:
        raise _fail(statement, "a call passes every argument by name")
    return Call(_tool(value.func), _bindings(value), result, retry=retry, line=_line(statement))


def _assigned(name: str, value: ast.expr) -> str:
    """Return the rule a line binding ``name`` to ``value``, no call, breaks, and what to write.

    A name holds a call's result, so a value an argument may be, one the program holds, a field
    of one or a JSON constant, is written where the name is read, and the answer says so: a
    refusal naming what to write in place is what most helps a model repair its program, where
    the place and the value alone help little (Ray and Goyal 2026, §4.2).
    """
    rule = "an assignment binds a call's result alone"
    try:
        _argument(value)
    except ProgramError:
        return rule
    return f"{rule}: write `{ast.unparse(value)}` where `{name}` is read"


def _bindings(call: ast.Call) -> tuple[tuple[str, Ref | Const], ...]:
    """Read a call's arguments: each by keyword, or by name in a dictionary unpacked into it.

    ``**{"from": sender}`` passes an argument Python spells no keyword for, its key a string. An
    argument named twice is refused, as Python refuses the call.
    """
    bindings: dict[str, Ref | Const] = {}
    for keyword in call.keywords:
        if keyword.arg == "__debug__":
            _bindable(keyword, keyword.arg)
        if keyword.arg is not None and keyword.arg not in bindings:
            bindings[keyword.arg] = _argument(keyword.value)
            continue
        named = [(keyword.arg, keyword.value)] if keyword.arg else _unpacked(call, keyword.value)
        for name, value in named:
            if name in bindings:
                raise _fail(call, f"the argument {name!r} is passed twice")
            bindings[name] = _argument(value)
    return tuple(bindings.items())


def _unpacked(call: ast.Call, display: ast.expr) -> Iterator[tuple[str, ast.expr]]:
    """Yield each argument a dictionary unpacked into a call names, its key a string."""
    if not isinstance(display, ast.Dict):
        raise _fail(call, "a call passes every argument by name")
    for key, value in zip(display.keys, display.values, strict=True):
        if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
            raise _fail(call, "a call passes every argument by name")
        yield _text(key, key.value), value


def _constants(node: ast.expr) -> tuple[Any, ...]:
    """Return the constants a test lists, each the literal it writes.

    An item is read as `render` writes it, by `repr`, so ``-1``, ``-0.5``, ``[1, 2]`` and
    ``{"a": 1}`` read back as the planner wrote them; an item that is no JSON value, as
    ``b"obj_1"``, ``...`` or ``1j``, is refused at its line, since no tool's argument holds it.
    """
    items = node.elts if isinstance(node, (ast.Tuple, ast.List)) else [node]
    values = []
    for item in items:
        try:
            value = ast.literal_eval(item)
        except _UNEVALUATED:
            raise _fail(
                node, "a value is tested against a tool's argument or listed constants"
            ) from None
        if not _json(value):
            raise _fail(item, f"a test lists JSON values, and {value!r} is none")
        _deep(item, value)
        _writable(item, value)
        values.append(value)
    return tuple(values)


def _slot(node: ast.expr) -> tuple[str, str] | None:
    """Read a tool's argument as a test names it, ``send.to`` or ``send["from"]``, or None."""
    if isinstance(node, ast.Attribute):
        return _tool(node.value), node.attr
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
    ):
        return _tool(node.value), _text(node, node.slice.value)
    return None


def _negated(test: ast.expr) -> tuple[ast.expr, bool]:
    """Return the comparison a test negates by `not`, and whether an odd count of them does.

    Python reads `not x in y` as `x not in y` (The Python Language Reference, 3.15, §6.10.2,
    §6.11), and `not x == y` as `x != y` on JSON values, whose `!=` negates `==`: each `not`
    swaps the sides, as `not in` and `!=` do, and two read as none, as a negated guard compiles
    to the test of its negation and back (Castagna and Duboc 2024, Fig. 23, Fig. 24).
    """
    negated = False
    while isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        test, negated = test.operand, not negated
    return test, negated


def _comparison(statement: ast.If) -> tuple[ast.Compare, bool]:
    """Return the one comparison a test writes, and whether an odd count of `not` negates it."""
    test, negated = _negated(statement.test)
    if isinstance(test, ast.Compare):
        # Each operator is an instance of its class alone.
        if not _ADMITTED.issuperset(map(type, test.ops)):
            _unordered(statement, test)
        if len(test.ops) == 1:
            return test, negated
    elif isinstance(test, (ast.Name, ast.Attribute, ast.Subscript)):
        # Python reads a bare value by its truth, which `0`, `""` and `[]` lack beside `False`.
        wanted = f"{ast.unparse(test)} == {not negated}"
        raise _fail(
            statement, f"a test names the value it looks for: write `{wanted}` for a boolean"
        )
    elif isinstance(test, ast.BoolOp):
        for part in test.values:
            compared, _ = _negated(part)
            if isinstance(compared, ast.Compare) and not _ADMITTED.issuperset(
                map(type, compared.ops)
            ):
                _unordered(statement, compared)
        raise _fail(statement, _JOINED[type(test.op)])
    elif isinstance(test, ast.NamedExpr):
        raise _fail(statement, _bound_inside(test))
    raise _fail(statement, "a test compares one value once")


#: What a program writes for two tests Python joins in one.
_JOINED: dict[type[ast.boolop], str] = {
    ast.And: (
        "a test compares one value once: for `and`, write the second test inside the first, "
        "`if a:` and under it `if b:`"
    ),
    ast.Or: (
        "a test compares one value once: for `or`, write a test for each, `if a:` then `elif b:`, "
        "or list the constants one value may equal, `if value in (1, 2):`"
    ),
}


def _bound_inside(node: ast.NamedExpr) -> str:
    """Return what to write for a name bound inside an expression."""
    name = node.target.id
    return (
        f"a name is bound on a line of its own: write `{name} = {_short(node.value)}` before this "
        f"one, and read `{name}` here"
    )


def _short(value: ast.expr) -> str:
    """Return ``value`` as a hint writes it, a call by its tool's name alone."""
    if isinstance(value, ast.Await):
        return f"await {_short(value.value)}"
    if isinstance(value, ast.Call):
        return f"{_called(value.func) or 'tool'}(...)"
    return ast.unparse(value)


#: The operators a test is written with: each asks whether a value lies in a set.
_MEMBERSHIP = frozenset({ast.In, ast.NotIn})
_ADMITTED = _MEMBERSHIP | {ast.Eq, ast.NotEq}


def _unordered(statement: ast.If, test: ast.Compare) -> NoReturn:
    """Refuse a test that orders values, or tests an identity, saying what a program writes for it.

    A test takes a value into a set or out of it, and two values a program holds make a set of
    pairs, which no reference's own set is. A tool that compares them answers a value a test and a
    policy read.
    """
    if any(isinstance(op, (ast.Is, ast.IsNot)) for op in test.ops):
        raise _fail(statement, "`is` tests an identity, which no JSON value has: write `==`")
    held = [
        side
        for side in (test.left, *test.comparators)
        if any(isinstance(part, ast.Name) for part in ast.walk(side))
    ]
    if len(held) > 1:
        raise _fail(statement, f"a program orders no two values it holds: {_COMPARER}")
    raise _fail(
        statement,
        "a test orders no value: test it against a set the library names for the bound, "
        "`if value in sets.within_reach:`, or against the argument it is passed to",
    )


#: What a program writes in place of a test on two values it holds.
_COMPARER = "call a tool that compares them, and test its answer"


def _branch(statement: ast.If, *, looping: bool = False) -> Branch:
    test, negated = _comparison(statement)
    op, right = test.ops[0], test.comparators[0]
    then = _block(statement.body, statement, looping=looping)
    otherwise = _block(statement.orelse, statement, looping=looping)
    # The program's `if` body runs where the value lies outside the set: `then` is its `else`.
    negated = isinstance(op, (ast.NotIn, ast.NotEq)) != negated
    if negated:
        then, otherwise = otherwise, then
    left = test.left
    if isinstance(left, ast.Constant) and isinstance(left.value, str):
        if not isinstance(op, (ast.In, ast.NotIn)):
            raise _fail(statement, "a key is tested with `in` or `not in`")
        if not left.value:
            raise _fail(statement, "a key is tested by its name, and an empty one is none")
        line = _line(statement)
        key = _text(statement, left.value)
        return Branch(_ref(right), "", "", then, otherwise, key=key, negated=negated, line=line)
    ref = _ref(left)
    if isinstance(op, (ast.In, ast.NotIn)) and (tested := _slot(right)) is not None:
        return Branch(ref, *tested, then, otherwise, negated=negated, line=_line(statement))
    _tested(statement, op, right)
    values = _constants(right)
    return Branch(ref, "", "", then, otherwise, values, negated=negated, line=_line(statement))


def _tested(statement: ast.If, op: ast.cmpop, right: ast.expr) -> None:
    """Refuse a test but ``in`` a tuple or a list display and ``==`` a constant, by its operator.

    Python tests ``in`` a tuple or a list by ``==`` on each item (The Python Language Reference,
    3.15, §6.10.2), as a run reads an ``enum``. ``in`` a dict tests its keys, ``in`` a string a
    substring, and ``in`` a number, ``None`` or a boolean raises; a set display hashes each item,
    and raises on a list among them or on a value tested that is one. A number below zero is the
    ``-`` of one (The Python Language Reference, 3.15, §6.6), read beside ``==`` as `_constants`
    reads it among an ``in``'s items.
    """
    if isinstance(op, (ast.Eq, ast.NotEq)):
        if not isinstance(right.operand if isinstance(right, ast.UnaryOp) else right, ast.Constant):
            what = "a value is compared for equality with a constant, not with another it holds"
            raise _fail(statement, f"{what}: {_COMPARER}")
        return
    # `_unordered` refused every operator but these four, so `in` or `not in` is left.
    if isinstance(right, ast.Constant) and isinstance(right.value, (str, bytes)):
        raise _fail(statement, "`in` a string tests a substring; list the members as a tuple")
    if not isinstance(right, (ast.Tuple, ast.List)):
        raise _fail(statement, "`in` tests a value against listed constants: list them, `in (1,)`")


def _falling(statement: ast.If, rest: Sequence[ast.stmt]) -> ast.If:
    """Return ``statement`` with ``rest`` after each side of it that runs out."""
    return ast.If(
        test=statement.test,
        body=_onto(statement.body, rest),
        orelse=_onto(statement.orelse, rest),
        lineno=statement.lineno,
    )


def _onto(side: Sequence[ast.stmt], rest: Sequence[ast.stmt]) -> list[ast.stmt]:
    """Return ``side`` followed by ``rest`` where control runs out of it, as Python runs on."""
    if not rest or not _runs_out(side):
        return list(side)
    if _READ.get() is None:
        _READ.set({})
    return [*side, *rest]


def _runs_out(statements: Sequence[ast.stmt]) -> bool:
    """Return whether control may reach the end of ``statements``, as Python runs them.

    It does past every statement but a `return`, a `raise`, a `continue`, a `break` and a
    `stop`, and past an `if` or a `try` where one of its sides does.
    """
    body = [s for s in statements if not isinstance(s, ast.Pass)]
    if not body:
        return True
    last = body[-1]
    if isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
        return False
    if (
        isinstance(last, ast.Expr)
        and isinstance(last.value, ast.Call)
        and isinstance(last.value.func, ast.Name)
        and last.value.func.id == "stop"
    ):
        return False
    if isinstance(last, ast.If):
        return _runs_out(last.body) or _runs_out(last.orelse)
    if isinstance(last, ast.Try):
        return _runs_out(last.body) or any(_runs_out(h.body) for h in last.handlers)
    return True


def _loop(statement: ast.For, rest: Block) -> For:
    """Read a ``for`` as a loop whose body ends each iteration, then ``rest``.

    Each run of a loop is one of the finite conditional plans it unrolls to (Bertoli et al.
    2006, Def. 2.8), and the walk reads each copy of the body from the beliefs before the loop,
    so it scopes what the loop binds to its iteration. Python scopes no name to one (The
    Python Language Reference, 3.15, §8.3): where the body can run out, a name the loop binds
    that the body reads before binding it, or ``rest`` reads, holds what an earlier iteration
    left. Such a loop is refused at its line, naming the name and whether the item or the body
    binds it. A body that cannot run out ends the program in its first iteration, and ``rest``
    runs only over an empty array, which binds nothing.
    """
    if not isinstance(statement.target, ast.Name) or statement.orelse:
        raise _fail(statement, "a loop names one item and has no `else`")
    item = _bindable(statement, statement.target.id)
    body = _block(statement.body, statement, looping=True)
    memo = _SCOPES.get()
    read, runs = _scope(body, memo)
    if runs:
        bound: set[str] = set()
        _names(body, set(), (bound, set(), set()))
        if stale := (bound | {item}) & ((read - {item}) | _scope(rest, memo)[0]):
            name = min(stale)
            what = (
                f"the loop's body binds {name}, which is read past the iteration binding it, "
                "where Python reads what the last iteration bound: give the body's binding a "
                "name of its own"
                if name in bound
                else f"the loop's item {name} is read past the loop, where Python reads the "
                "last item: give the item a name of its own"
            )
            raise _fail(statement, what)
    return For(_iterated(statement.iter), item, body, rest, _line(statement))


def _iterated(node: ast.expr) -> Ref:
    """Read what a loop runs over: an array the program holds, or `range` of a whole number.

    A loop over `range` is the plan its iterations unroll to, no cycle among its states, so what
    returns on every path of it is a strong solution with no fairness assumed (Cimatti et al. 2003,
    Def. 2.10): a poll that ends unanswered goes on past the loop, where the program says what
    it does. The number stands in the text, so the text bounds every run of the program.
    """
    if isinstance(node, ast.Call) and _reads(node.func, 0) == ["range"]:
        count = node.args[0] if len(node.args) == 1 and not node.keywords else None
        times = count.value if isinstance(count, ast.Constant) else None
        if type(times) is not int or not 0 < times <= MAX_ROUNDS:
            what = f"`range` takes one whole number, written there, from 1 to {MAX_ROUNDS}"
            raise _fail(node, what)
        return counting(times)
    if not isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)):
        what = "a loop runs over an array the program holds, or a number of times, `range(10)`"
        raise _fail(node, what)
    return _ref(node)


#: Each block a reading has read, by its id, with what `_scope` found of it: one memo over the
#: reading, so loops in a row are read in time linear in their count. `read_program` sets it,
#: and a loop is read only there. The block is kept beside its answer, so no id is reused.
_SCOPES: ContextVar[dict[int, tuple[Block, frozenset[str], bool]]] = ContextVar("_SCOPES")


def _scope(
    block: Block, memo: dict[int, tuple[Block, frozenset[str], bool]]
) -> tuple[frozenset[str], bool]:
    """Return the names ``block`` reads on some path before binding them, and whether it runs on.

    A block runs on where some path of it reaches `Next`, the end of its loop's iteration: past
    an error block, a side of a test, or a loop inside it, whose item and body bind before what
    follows it reads.
    """
    if (known := memo.get(id(block))) is not None:
        return known[1], known[2]
    bound: set[str] = set()
    read: set[str] = set()
    runs = False
    for call in block.calls:
        read.update(
            ref.variable
            for _, ref in call.bindings
            if isinstance(ref, Ref) and ref.variable not in bound
        )
        if call.on_error is not None:
            handled, ran = _scope(call.on_error, memo)
            read |= handled - bound
            runs = runs or ran
        bound.add(call.result)
    end = block.end
    if isinstance(end, Next):
        runs = True
    elif end.ref.variable not in bound:
        read.add(end.ref.variable)
    if isinstance(end, Branch):
        (then, ran), (otherwise, other) = _scope(end.then, memo), _scope(end.otherwise, memo)
        read |= (then | otherwise) - bound
        runs = runs or ran or other
    elif isinstance(end, For):
        after, ran = _scope(end.after, memo)
        read |= ((_scope(end.body, memo)[0] - {end.item}) | after) - bound
        runs = runs or ran
    memo[id(block)] = (block, frozenset(read), runs)
    return memo[id(block)][1], runs


def _ending(last: ast.stmt, *, looping: bool) -> Return | Stop | Branch:
    """Read a block's last statement: a return, a stop, or a test with a block on each side.

    A `return` in a loop's body ends the program at the first item reaching it. Over a finite
    array each iteration takes the next item, so the program's structure stays acyclic and its
    terminal states are its returns and stops, each return in the goal where its link is
    proven: a strong solution's structure (Cimatti et al. 2003, Def. 2.10), no fairness assumed.
    A call returned or stopped on is a call left unbound, answered with the assignment to write.
    """
    if isinstance(last, ast.Return) and last.value is not None:
        _unbound(last, last.value, "return {}")
        return Return(_ref(last.value), _line(last))
    if isinstance(last, ast.If):
        return _branch(last, looping=looping)
    if (
        isinstance(last, ast.Expr)
        and isinstance(last.value, ast.Call)
        and _tool(last.value.func) == "stop"
        and len(last.value.args) == 1
    ):
        _unbound(last, last.value.args[0], "stop({})")
        return Stop(_ref(last.value.args[0]), _line(last))
    raise _fail(last, _unread(last) or "a block ends in a return, a stop or a test")


def _unbound(statement: ast.stmt, value: ast.expr, ending: str) -> None:
    """Raise `ProgramError` where ``value``, which ``statement`` ends on, is a tool's call.

    A call awaited or read a field of is one still: its result takes a name, and the name, with
    the fields read, is what the statement ends on. The assignment names the call written
    outermost, `retry` among them, so that the call it binds is the one written.
    """
    path: list[str] = []
    while isinstance(value, ast.Attribute | ast.Subscript):
        if isinstance(value, ast.Attribute):
            path.append(value.attr)
        elif isinstance(value.slice, ast.Constant) and isinstance(value.slice.value, str):
            path.append(value.slice.value)
        else:
            return
        value = value.value
    if isinstance(value, ast.Await):
        value = _awaited(value)
    if not isinstance(value, ast.Call) or (tool := _called(value.func)) in {None, "stop"}:
        return
    name = _fresh()
    ended = ending.format(Ref(name, tuple(reversed(path))))
    what = f"a call's result is bound to a name: `{name} = {tool}(...)`, then `{ended}`"
    raise _fail(statement, what)


def _unread(statement: ast.stmt) -> str | None:
    """Return why a program reads no ``statement`` of this form, wherever one stands, or None.

    No text says how often a `while` runs, and a loop's body ends each iteration where it ends. A
    `break` runs on into what follows its loop, which a program writes where the `break` stands.
    An annotation states a type no verifier reads.
    """
    if isinstance(statement, ast.While):
        return (
            "a program reads no `while`, whose text gives no bound: loop a number of times, "
            "`for _ in range(10):`, with a return under the test that ends it"
        )
    if isinstance(statement, ast.Continue):
        return "a program reads no `continue`: a loop's body ends each iteration where it ends"
    if isinstance(statement, ast.Break):
        return (
            "a program reads no `break`: write in its place what follows the loop, to its `return` "
            "or `stop`"
        )
    if isinstance(statement, ast.AnnAssign):
        if statement.value is None:
            return "a program states no type: leave this line out"
        bound = f"{ast.unparse(statement.target)} = {_short(statement.value)}"
        return f"an assignment states no type: write `{bound}`"
    return None


def _called(function: ast.expr) -> str | None:
    """Return the name a call is made by, bare or off ``tools``, as `tools.notify`; else None."""
    if isinstance(function, ast.Name):
        return function.id
    if (
        isinstance(function, ast.Attribute)
        and isinstance(function.value, ast.Name)
        and function.value.id == "tools"
    ):
        return function.attr
    return None


def _misplaced(statement: ast.stmt) -> str:
    """Return what a statement standing before a block's last one should be written as."""
    unread = _unread(statement)
    if unread is not None:
        return unread
    value = statement.value if isinstance(statement, ast.Expr) else None
    if isinstance(value, ast.Await):
        value = _awaited(value)
    if isinstance(value, ast.Call):
        called = value.func
        if isinstance(called, ast.Name) and called.id == "stop":
            return (
                "a `stop` ends its path: nothing after it runs, so it is a block's last statement"
            )
        name, tools = _called(called), _TOOLS.get()
        if name is not None and tools is not None and name not in map(alias, tools):
            return f"{name} is no tool, and a program calls the library's tools alone: leave it out"
        return f"a call's result is bound to a name: `{_fresh()} = {name or 'tool'}(...)`"
    if isinstance(statement, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef)):
        return "the tools are given: write the program alone, with no import, function or class"
    return (
        "before a block's last statement come calls, each bound to a name, a `try` around one, "
        "and loops"
    )


#: The library's tools, by name, where a critique reads a program: None where no library is given.
_TOOLS: ContextVar[Collection[str] | None] = ContextVar("_TOOLS", default=None)
#: The module a reading reads, where a hint names a call: None outside a reading.
_MODULE: ContextVar[ast.Module | None] = ContextVar("_MODULE", default=None)
#: A name of the form a call's result takes, `c` and a number.
_NUMBERED = re.compile(r"c([0-9]+)")


def _fresh() -> str:
    """Return a name for a call's result past every `c<n>` the module being read writes.

    A name the hint gives is then no name the program binds already, as `c1` inside a loop would
    be where the loop runs over `c1`'s result. A number of as many digits as `int` converts to
    text, as Python bounds them, or more, is passed by one digit more: the number after it may
    take a digit past the bound, as the one after 4300 nines does under the default.
    """
    module = _MODULE.get()
    written = (
        ()
        if module is None
        else (
            node.id if isinstance(node, ast.Name) else node.arg
            for node in ast.walk(module)
            if isinstance(node, ast.Name | ast.arg)
        )
    )
    numbers = [
        found[1].lstrip("0") or "0" for name in written if (found := _NUMBERED.fullmatch(name))
    ]
    largest = max(numbers, key=lambda number: (len(number), number), default="0")
    bound = sys.get_int_max_str_digits()
    if bound and len(largest) >= bound:
        return f"c1{'0' * len(largest)}"
    return f"c{int(largest) + 1}"


#: Each run of statements a reading has read, by the statements and whether a loop holds them,
#: so the rest after an `if`, which each side that runs out carries, is read once and shared.
#: None until a statement carries one: nothing is shared before.
_READ: ContextVar[dict[tuple[tuple[int, ...], bool], Block] | None] = ContextVar(
    "_READ", default=None
)


def _block(statements: Sequence[ast.stmt], parent: ast.AST, *, looping: bool = False) -> Block:
    """Read statements as a block; in a loop's body, running out of them ends the iteration."""
    statements = [s for s in statements if not isinstance(s, ast.Pass)]
    read = _READ.get()
    if read is None or not statements:
        return _statements(statements, parent, looping=looping)
    key = (tuple(map(id, statements)), looping)
    if key not in read:
        read[key] = _statements(statements, parent, looping=looping)
    return read[key]


def _statements(statements: Sequence[ast.stmt], parent: ast.AST, *, looping: bool) -> Block:
    """Read statements as a block, each `if` and handler running on into what follows it."""
    calls: list[Call] = []
    for at, statement in enumerate(statements):
        if isinstance(statement, ast.Assign):
            calls.append(_call(statement))
            continue
        rest = statements[at + 1 :]
        if isinstance(statement, ast.For):
            return Block(tuple(calls), _loop(statement, _block(rest, statement, looping=looping)))
        if isinstance(statement, ast.If) and rest:
            # Python runs what follows an `if` after each side that runs out, an absent
            # `else` among them: each such side carries the rest. Where none does, Python runs
            # none of it, and a statement is refused at its line, never skipped.
            if not _runs_out([statement]):
                what = "no path reaches this statement: each side of the test before it ends"
                raise _fail(rest[0], what)
            return Block(tuple(calls), _branch(_falling(statement, rest), looping=looping))
        if isinstance(statement, ast.Try):
            calls.append(_guarded_call(statement, rest, looping=looping))
        elif rest:
            raise _fail(statement, _misplaced(statement))
        else:
            return Block(tuple(calls), _ending(statement, looping=looping))
    if looping:
        return Block(tuple(calls), Next())
    what = "a block ends in a return, a stop or a test"
    if not statements and isinstance(parent, ast.If) and not parent.orelse:
        what += (
            ", and this one has no `else`: write one, or, where the tests before it leave no "
            "other value, write it as their `else`"
        )
    raise _fail(statements[-1] if statements else parent, what)


#: The byte order mark, which some editors write before a file's first line.
MARK = "\ufeff"
#: The file name every text the reader parses is given: Python names the module a warning of the
#: parse comes from after it, so a filter keyed on it drops the warnings of these parses and of
#: no other, in any thread, with no filter swapped (`_parse`).
_SOURCE = "<valgebra-planning program>"
#: The filters `_parse` puts first, as `warnings.filters` holds them.
_QUIET = [
    ("ignore", None, category, re.compile(re.escape(_SOURCE) + r"\Z"), 0)
    for category in (SyntaxWarning, DeprecationWarning)
]


@overload
def _parse(source: str) -> ast.Module: ...
@overload
def _parse(source: str, mode: Literal["eval"]) -> ast.Expression: ...
def _parse(source: str, mode: Literal["exec", "eval"] = "exec") -> ast.Module | ast.Expression:
    r"""Parse a text as Python reads it, dropping the warnings Python gives of it.

    Python warns of a text it reads as written, as an escape it does not know, `"\d"`, read as
    its two characters, and the reading is Python's: the warning is neither printed to the
    caller's stderr nor raised as an error under its `-W error`, which would make the reading
    hang on the caller's filters. The filter is put first before each parse, since a caller's
    filters put later would come before it, and it matches the warnings of these parses alone,
    so it suppresses nothing another thread is told.
    """
    # Changing the filters makes Python forget which warnings it showed once, in every module,
    # so they are put first only where they are not first already. Where warnings are
    # context-aware (`sys.flags.context_aware_warnings`, a free-threaded build's default), a
    # caller's `catch_warnings` holds the filters in force apart from `warnings.filters`, and
    # inside one they are put first again at each parse.
    if warnings.filters[: len(_QUIET)] != _QUIET:
        for category in (DeprecationWarning, SyntaxWarning):
            warnings.filterwarnings("ignore", category=category, module=re.escape(_SOURCE) + r"\Z")
    if mode == "eval":
        return ast.parse(source, filename=_SOURCE, mode="eval")
    return ast.parse(source, filename=_SOURCE)


def _parsed(source: str) -> tuple[ast.Module, bool]:
    """Parse a program's text, and say whether it was read as a function's body, indented whole.

    `compile`, which `ast.parse` calls, documents five classes (The Python Standard Library,
    3.15, Built-in Functions): `SyntaxError` for an invalid text, refused at the line Python
    names; `ValueError` for a lone surrogate, refused at its line before parsing; `MemoryError`
    or `RecursionError` for a text too complex; and `OverflowError` for one too large. The last
    three name no line, and are refused naming none. Python names no line for a null character
    either, and the reader names its line.
    """
    try:
        # A text of ASCII alone, which `isascii` answers without reading it, holds no surrogate.
        if not source.isascii():
            source.encode()
    except UnicodeEncodeError as unencoded:
        # Python parses a text as UTF-8, which holds no code point a surrogate pair's half takes.
        line = source.count("\n", 0, unencoded.start) + 1
        what = f"line {line}: a program is Unicode text, and a lone surrogate is none of it"
        raise ProgramError(what) from None
    null = source.find("\0")
    if null != -1:
        line = source.count("\n", 0, null) + 1
        what = f"line {line}: source code string cannot contain null bytes"
        raise ProgramError(what)
    try:
        try:
            return _parse(source), False
        except SyntaxError as unparsed:
            # A block indented whole, as one copied from inside a function is, parses as a
            # function's body; a bare `return` parses on its own.
            try:
                lines = "\n".join("    " + line for line in source.splitlines())
                return _parse("def plan():\n" + lines), True
            except SyntaxError:
                line = unparsed.lineno if unparsed.lineno is not None else "?"
                what = f"line {line}: {unparsed.msg}"
                raise ProgramError(what) from unparsed
    except ProgramError:
        raise
    except (RecursionError, MemoryError):
        # Python's parser overflows its stack on an expression nested deep enough, as a chain of
        # 100,000 signs, by `RecursionError` or by `MemoryError`.
        what = "the program's text nests too deep for Python to parse"
        raise ProgramError(what) from None
    except (ValueError, OverflowError) as unparsed:
        what = f"Python does not parse the program's text: {unparsed}"
        raise ProgramError(what) from None


def _depth(statements: Sequence[ast.stmt]) -> int:
    """Return the most tests, loops and handlers a path through ``statements`` takes, or more.

    Each side of a test and each handler that runs out runs on into what follows its statement,
    and a loop's body is read inside the loop, so each adds a level to the block it stands in.
    A body is indented, which Python's parser bounds at 100 levels; an `elif` is a test in the
    `else` before it, written unindented, so a chain of them is walked in a loop.
    """
    total = ended = 0
    for statement in statements:
        if isinstance(statement, ast.If):
            chain = [statement]
            while len(chain[-1].orelse) == 1 and isinstance(chain[-1].orelse[0], ast.If):
                chain.append(chain[-1].orelse[0])
            level = _depth(chain[-1].orelse)
            for test in reversed(chain):
                level = 1 + max(_depth(test.body), level)
            total += level
        elif isinstance(statement, ast.For):
            total += 1 + _depth(statement.body)
        elif isinstance(statement, ast.Try):
            level = 1 + max((_depth(handler.body) for handler in statement.handlers), default=0)
            # A handler that ends holds nothing after it: what follows is read in a row.
            if any(_runs_out(handler.body) for handler in statement.handlers):
                total += level
            else:
                ended = max(ended, total + level)
    return max(total, ended)


def _nested(statements: Sequence[ast.stmt], held: int = 0) -> None:
    """Refuse a loop or a handler standing inside `MAX_BLOCKS` others, at its line.

    A test holds no block of Python's compiler, and a chain of `elif`s is walked in a loop.
    """
    for statement in statements:
        test: ast.stmt | None = statement
        while isinstance(test, ast.If):
            _nested(test.body, held)
            chained = len(test.orelse) == 1 and isinstance(test.orelse[0], ast.If)
            if not chained:
                _nested(test.orelse, held)
            test = test.orelse[0] if chained else None
        if isinstance(statement, (ast.For, ast.Try)):
            if held == MAX_BLOCKS:
                what = (
                    f"a path nests at most {MAX_BLOCKS} loops and handlers one inside another, "
                    "below the limit past which Python's compiler refuses them as too many "
                    "statically nested blocks"
                )
                raise _fail(statement, what)
            if isinstance(statement, ast.For):
                _nested(statement.body, held + 1)
            for handler in statement.handlers if isinstance(statement, ast.Try) else ():
                _nested(handler.body, held + 1)


def read_program(source: str, inputs: Collection[str] | None = None) -> Block:
    """Read a program from Python source: one function, or a block of statements.

    A program is read as Python runs it, so the reader refuses what Python would run otherwise:
    a decorated function, which Python replaces by what the decorator returns; a call to a name
    the program binds, which Python makes the bound value's call, and a test of ``in`` or ``not
    in`` against that name's field; and a tool read off the tools module, ``tools.f``, where the
    program binds ``tools``. With ``inputs``, the task's, a block holds each input by its name,
    so it refuses the same of an input's name, compared in the NFKC form Python reads a name in;
    a function's parameters are some of the inputs, and it reads no other: Python passes a
    function nothing beside its parameters, and a name it reads and binds nowhere is none.

    The reader refuses what Python's compiler refuses of a text it parses, at the line Python
    names: an `await` in a function written `def`, a parameter named twice, a binding of
    `__debug__`, and blocks nested past the compiler's limit (`MAX_BLOCKS`). A block's `await`
    is read as Python reads it at a module's top level.

    Raises `ProgramError` naming the line of a construct it does not read, and the line of
    text Python cannot parse, as Python names it; a text Python's parser refuses naming no line,
    nested or long past what it holds, is refused naming none. It raises no other class.
    """
    # Python skips the mark an editor may write before a file's first line (The Python Language
    # Reference, 3.15, §2.1.4).
    module, wrapped = _parsed(source.removeprefix(MARK))
    if not module.body:
        what = "the program is empty: it ends in a `return` or a `stop`"
        raise ProgramError(what)
    # A value or a key is a character at least, so a shorter text writes fewer than the bound.
    values = _values(module) if len(source) > MAX_VALUES else 0
    if values > MAX_VALUES:
        what = (
            f"the program's constants hold {values} JSON values and keys, past {MAX_VALUES}: "
            "valgebra compiles each into the sets the verifier asks of"
        )
        raise ProgramError(what)
    body = module.body
    function = None
    if len(body) == 1 and isinstance(body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        function = None if wrapped else body[0]
        body = body[0].body
    # A program holding no statement but `pass` and a docstring is named by its function, or by
    # its first statement, as a block is by the statement holding it.
    first = function or body[0]
    body = [s for s in body if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant))]
    # A level is a statement of five characters at least, `if a:`, so a shorter text nests fewer.
    depth = _depth(body) if len(source) > 5 * MAX_DEPTH else 0
    if depth > MAX_DEPTH:
        what = (
            f"the program takes {depth} tests, loops and handlers on one path, past {MAX_DEPTH}: "
            "each in a row holds what follows it; test a value against its listed constants "
            "in one `in (...)`"
        )
        raise ProgramError(what)
    reading, added, scoped = _MODULE.set(module), _ADDED.set(int(wrapped)), _SCOPES.set({})
    caught = _CAUGHT.set({})
    # Python refuses `await` in a function written `def`, and reads it at a block's top level.
    awaits = _AWAITS.set(False) if isinstance(function, ast.FunctionDef) else None
    try:
        # A loop's header and a handler's end in a colon, so a text writing fewer nests fewer.
        if source.count(":") > MAX_BLOCKS:
            _nested(body)
        program = _block(body, first)
        _bounded(program, module, source, shared=_READ.get() is not None)
        _as_python(module, program, function, inputs)
    except RecursionError:
        # The bound leaves the caller most of Python's stack; one standing deep in its own
        # leaves the reader less.
        what = (
            "the program nests deeper than Python's stack holds where it is read: read it "
            "nearer the stack's base"
        )
        raise ProgramError(what) from None
    finally:
        _MODULE.reset(reading)
        _ADDED.reset(added)
        _SCOPES.reset(scoped)
        _CAUGHT.reset(caught)
        if awaits is not None:
            _AWAITS.reset(awaits)
        if _READ.get() is not None:
            _READ.set(None)
    return program


def _bounded(program: Block, module: ast.Module, source: str, *, shared: bool) -> None:
    """Refuse a program past `MAX_PATHS`, `MAX_ROUNDS` or `MAX_CALLS`.

    ``shared`` says a block is read twice.
    """
    # A program sharing nothing writes out the end of each path, so its text bounds them.
    paths = _paths(program, {}) if shared or len(source) > MAX_PATHS else 0
    if paths > MAX_PATHS:
        what = (
            f"the program runs {paths} paths, past {MAX_PATHS}: each `if` in a row that runs on "
            "doubles them; end a side with a return or a stop"
        )
        raise ProgramError(what)
    rounds = _rounds(program, {}) if "range" in source else 1
    if rounds > MAX_ROUNDS:
        what = (
            f"the program's loops over `range`, one inside another, run {rounds} times, past "
            f"{MAX_ROUNDS}: count fewer, or loop once"
        )
        raise ProgramError(what)
    # A call is five characters at least, `x=f()`, so a shorter text writes fewer than the bound.
    calls = _calls(module) if len(source) > 5 * MAX_CALLS else 0
    if calls > MAX_CALLS:
        what = (
            f"the program writes {calls} calls, past {MAX_CALLS}: the verifier holds what a path "
            "returned at each call it walks, so its walk grows with the square of a path's calls"
        )
        raise ProgramError(what)


def _names(block: Block, seen: set[int], names: tuple[set[str], set[str], set[str]]) -> None:
    """Add what ``block`` binds, calls as a tool or the language's name, and reads, to ``names``.

    A handler is read as a name Python reads where the program spells the language's own, the
    class it tests the error against, `ToolError`. A block the reader shares between sides is
    read once.
    """
    if id(block) in seen:
        return
    seen.add(id(block))
    bound, called, read = names
    for call in block.calls:
        bound.add(call.result)
        called.update((call.tool, "retry") if call.retry else (call.tool,))
        read.update([ref.variable for _, ref in call.bindings if isinstance(ref, Ref)])
        if call.on_error is not None:
            called.add("ToolError")
            _names(call.on_error, seen, names)
    end = block.end
    if isinstance(end, Branch):
        read.add(end.ref.variable)
        if end.tool:
            called.add(end.tool)
        _names(end.then, seen, names)
        _names(end.otherwise, seen, names)
    elif isinstance(end, For):
        bound.add(end.item)
        if end.times:
            called.add("range")
        else:
            read.add(end.ref.variable)
        _names(end.body, seen, names)
        _names(end.after, seen, names)
    elif not isinstance(end, Next):
        read.add(end.ref.variable)
        if isinstance(end, Stop):
            called.add("stop")


def _spelled(module: ast.Module) -> dict[str, ast.expr]:
    """Return each name Python reads as a callable or a tested argument's tool, at its first place.

    A bare name called, as `f(x=1)` or `retry(...)`, and the tool of `if v in f.x:`, `if v not in
    f.x:` or `if v in f["from"]:` are read off the name, so a value the program binds under it is
    what Python reads there. A tool read off the tools module, as `tools.f(x=1)` or `if v in
    tools.f.x:`, is read off the name `tools` in turn, which is a module only where the program
    holds no value under it. So is the class a handler tests the error against, `ToolError` in
    `except ToolError:` and `tools` in `except tools.ToolError:`. A key test, `if "n" in f.x:`,
    reads the value `f` holds, as Python does, and no tool.
    """
    found: dict[str, ast.expr] = {}
    for node in ast.walk(module):
        places: list[tuple[str, ast.expr]] = []
        if isinstance(node, ast.Call):
            places += [(name, node) for name in _reads(node.func, 0)]
        elif (
            isinstance(node, ast.Compare)
            and not isinstance(node.left, ast.Constant)
            and not _MEMBERSHIP.isdisjoint(map(type, node.ops))
        ):
            places += [(name, side) for side in node.comparators for name in _reads(side, 1)]
        elif isinstance(node, ast.ExceptHandler) and node.type is not None:
            places += [(name, node.type) for name in _reads(node.type, 0)]
        for name, place in places:
            first = found.get(name)
            if first is None or (place.lineno, place.col_offset) < (first.lineno, first.col_offset):
                found[name] = place
    return found


#: What Python reads a name for, where it is not called: `tools` holds each tool, and
#: `ToolError` the class a handler tests the error against.
_READ_AS = {"tools": "reads each tool off", "ToolError": "tests the error against"}


def _cleared(
    caught: Mapping[tuple[int, int], ast.ExceptHandler],
    bound: set[str],
    held: set[str],
    spoken: set[str],
) -> None:
    """Raise `ProgramError` where a handler ``caught`` binds the error to a name in ``spoken``.

    Python binds the error to a handler's `as` name and clears it at the handler's end (The
    Python Language Reference, 3.15, §8.4.1), so the name holds no value the program reads there
    or after; one only the handler binds is never read. ``caught`` holds the handlers binding the
    error, by their places in the text, ``bound`` the names the program binds, and ``held`` those
    and the task's inputs, which name the kind refused; the first in the text is refused.
    """
    named = {at: (node, node.name) for at, node in caught.items() if node.name in spoken}
    if not named:
        return
    handler, name = named[min(named)]
    if name in bound:
        kind = "a name the program binds"
    elif name in held:
        kind = "a task input"
    else:
        kind = "a name the program reads"
    raise _fail(handler, f"{name} is {kind}, so Python binds the error to it and clears it")


def _reads(node: ast.expr, fields: int) -> list[str]:
    """Return the name Python reads ``node`` off, past ``fields`` fields: its first name.

    `f` in `f(...)` and `f.x`, and `tools` in `tools.f(...)` and `tools.f.x`, read with no
    field past and with one. A field is an attribute or a subscript, as an argument no attribute
    names is tested: `f` in `f["from"]`.
    """
    for _ in range(fields):
        if not isinstance(node, (ast.Attribute, ast.Subscript)):
            return []
        node = node.value
    while isinstance(node, ast.Attribute):
        node = node.value
    return [node.id] if isinstance(node, ast.Name) else []


def _named_at(module: ast.Module, name: str) -> ast.AST:
    """Return the first place the program's text reads ``name`` as a name, else the module."""
    loads = (
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Name) and node.id == name and isinstance(node.ctx, ast.Load)
    )
    return min(loads, key=lambda node: (node.lineno, node.col_offset), default=module)


def _parameters(function: ast.FunctionDef | ast.AsyncFunctionDef) -> list[ast.arg]:
    """Return a program's function's parameters, refusing what Python refuses of them.

    The function takes the task's inputs by name and no other, and Python refuses a parameter
    named twice or named `__debug__`, at the function's line.
    """
    signature = function.args
    if signature.vararg is not None or signature.kwarg is not None:
        what = "a program's function takes the task's inputs by name, and no other"
        raise _fail(function, what)
    parameters = [*signature.posonlyargs, *signature.args, *signature.kwonlyargs]
    for at, parameter in enumerate(parameters):
        _bindable(parameter, parameter.arg)
        if any(other.arg == parameter.arg for other in parameters[:at]):
            what = f"duplicate parameter '{parameter.arg}' in function definition"
            raise _fail(parameter, what)
    return parameters


def _as_python(
    module: ast.Module,
    program: Block,
    function: ast.FunctionDef | ast.AsyncFunctionDef | None,
    inputs: Collection[str] | None,
) -> None:
    """Raise `ProgramError` where Python would run the program otherwise than it is read.

    A decorated function is replaced by what the decorator returns. A name bound anywhere in a
    function is the function's own throughout it, and a block's after its binding: either way
    Python calls what the name holds, where the reader calls the tool or the language's name it
    spells, or tests the error against it at a handler; and Python clears a handler's `as` name
    after it. A block of no function reads each of the task's ``inputs`` by its name, read in its
    NFKC form as Python reads a name (The Python Language Reference, 3.15, §2.3.4), so a call by an
    input's name, as a tool's alias may be, calls the input's value. Python passes a function
    nothing beside its parameters, so with the task's ``inputs`` each parameter is one of them
    and each input the function reads is a parameter.
    The names are read off the program, and the text is walked only to place a refusal.
    """
    bound: set[str] = set()
    called: set[str] = set()
    read: set[str] = set()
    _names(program, set(), (bound, called, read))
    parameters: list[ast.arg] = []
    if function is not None:
        if function.decorator_list:
            what = "a program's function has no decorator: Python runs what it returns"
            raise _fail(function.decorator_list[0], what)
        parameters = _parameters(function)
        bound.update(parameter.arg for parameter in parameters)
    # A block of no function holds the task's inputs by their names, in the NFKC form Python
    # reads an identifier in, as a function its parameters, which `bound` holds.
    held = bound
    if function is None and inputs is not None:
        held = bound | {unicodedata.normalize("NFKC", name) for name in inputs}
    # Most programs call no name they hold, so the places Python reads one are walked for none.
    # A tool called off the tools module is read off the name `tools`, which the program's
    # calls do not record.
    clashing = (called | {"tools"}) & held
    spelled = _spelled(module) if clashing else {}
    for name in sorted(clashing & spelled.keys()):
        kind = "a name the program binds" if name in bound else "a task input"
        reads = _READ_AS.get(name, "calls")
        what = f"{name} is {kind}, so Python {reads} the value it holds"
        raise _fail(spelled[name], what)
    caught = _CAUGHT.get()
    if caught:
        _cleared(caught, bound, held, held | called | read | {"tools"})
    if function is None or inputs is None:
        return
    for parameter in parameters:
        if parameter.arg not in inputs:
            raise _fail(parameter, f"{parameter.arg} is a parameter no input of the task names")
    for name in sorted((read - bound) & set(inputs)):
        what = f"{name} is an input the function reads and takes no parameter of"
        raise _fail(_named_at(module, name), what)


#: The paths a program may take: each `if` whose sides run on into what follows doubles them,
#: and the verifier walks each.
MAX_PATHS = 4096
#: The tests, loops and handlers a path through a program may take, each in a row holding what
#: follows it. The reader reads each block inside the one holding it, and reading and verifying
#: take at most about four of Python's frames a level: 128 take about 530 of Python's default
#: recursion limit, 1000, and leave the rest to the caller.
MAX_DEPTH = 128
#: The loops and handlers a path may nest one inside another. Python's compiler refuses blocks
#: nested past a limit of its own, "too many statically nested blocks", and documents none:
#: CPython 3.11 to 3.16 compile 20 loops nested in a function, and 10 handlers, each holding two
#: of its blocks. Eight handlers hold 16, an `async def` one more.
MAX_BLOCKS = 8
#: How often loops over `range` run a call, at most, one inside another multiplied: the count a
#: text writes is all that bounds how long a run of it goes on. One a second is a quarter hour.
MAX_ROUNDS = 1_000
#: The calls a program's text may write: the verifier copies what a path holds at each call it
#: walks, so a path's walk grows with the square of its calls, which its text bounds.
MAX_CALLS = 1024
#: The levels a constant may nest. valgebra compiles a set at most 128 levels deep
#: (`MAX_SCHEMA_DEPTH`), an array two levels a level, and the verifier meets a constant with
#: the set of the value it is tested against, a few levels more, so 32 leave half the depth to
#: that value's own set.
MAX_NESTING = 32
#: The JSON values and keys a program's constants may hold together. valgebra compiles a set
#: of at most 100,000 nodes (`MAX_SCHEMA_NODES`), a value two or three, and the verifier joins a
#: call's constants into one record, so 10,000 leave three quarters to the sets they meet.
MAX_VALUES = 10_000


def _nesting(value: Any) -> int:
    """Return the levels a JSON value nests: a scalar none, a container one past its items."""
    deepest, level = 0, [(value, 0)]
    while level:
        here, depth = level.pop()
        if isinstance(here, list | dict):
            deepest = max(deepest, depth + 1)
            level += [
                (item, depth + 1) for item in (here.values() if isinstance(here, dict) else here)
            ]
    return deepest


def _deep(node: ast.expr, value: Any) -> None:
    """Raise `ProgramError` at ``node`` for a constant nesting past `MAX_NESTING`."""
    if (depth := _nesting(value)) > MAX_NESTING:
        raise _fail(node, f"a constant nests {depth} levels, past {MAX_NESTING}")


def _values(module: ast.Module) -> int:
    """Return the JSON values and keys a program's constants write, each literal and container."""
    kinds = ast.Constant | ast.List | ast.Tuple | ast.Dict | ast.Set
    return sum(isinstance(node, kinds) for node in ast.walk(module))


def _calls(module: ast.Module) -> int:
    """Return the calls a program's text writes: each a statement binding a call's result."""
    return sum(
        isinstance(node, ast.Assign) and isinstance(node.value, ast.Call | ast.Await)
        for node in ast.walk(module)
    )


def _paths(block: Block, counted: dict[int, int]) -> int:
    """Return the paths ``block`` takes to its ends, each shared block counted once."""
    if id(block) in counted:
        return counted[id(block)]
    end = block.end
    if isinstance(end, Branch):
        total = _paths(end.then, counted) + _paths(end.otherwise, counted)
    elif isinstance(end, For):
        total = _paths(end.body, counted) + _paths(end.after, counted)
    else:
        total = 1
    total += sum(_paths(call.on_error, counted) for call in block.calls if call.on_error)
    counted[id(block)] = total
    return total


def _rounds(block: Block, counted: dict[int, int]) -> int:
    """Return how often loops over `range` run the call they run most, each shared block once.

    A loop over an array runs as often as its array holds items, which no text says.
    """
    if id(block) in counted:
        return counted[id(block)]
    end = block.end
    most = max([1, *(_rounds(call.on_error, counted) for call in block.calls if call.on_error)])
    if isinstance(end, Branch):
        most = max(most, _rounds(end.then, counted), _rounds(end.otherwise, counted))
    elif isinstance(end, For):
        inside = (end.times or 1) * _rounds(end.body, counted)
        most = max(most, inside, _rounds(end.after, counted))
    counted[id(block)] = most
    return most


@dataclass(frozen=True, slots=True)
class Critique:
    """A proposed program, its verification, and the critique to hand back to its author."""

    program: Block
    verification: Verification
    notes: tuple[str, ...]

    @property
    def accepted(self) -> bool:
        """Return whether every link is proven and no path stops."""
        return self.verification.proven

    @property
    def verified(self) -> bool:
        """Return whether every link is proven, whatever paths stop."""
        return self.verification.verified

    @property
    def weak(self) -> bool:
        """Return whether valgebra proves some path returns, and each stop the task tolerates."""
        return self.verification.weak


def _guard(link: Link, places: frozenset[str], *, apart: bool = False) -> str | None:
    """Return the test that narrows a binding's value into its argument, if the claim is one.

    ``places`` holds each argument as a program writes it (`valgebra_planning.program.slot`),
    as a claim ending in one names it, ``g1_grasp.width`` or ``send["from"]``: the claim is one
    where it ends in one of them, the longest, and no text of it is split, so a value or a key
    holding `` <= `` reads as written. Where valgebra proves no value the reference may hold
    lies in the argument, no test narrows it in: the remedy says so, and offers a loop where the
    value found is an array, whose items the argument may take.
    """
    claim = link.claim
    ending = (place for place in places if claim.endswith(f" <= {place}"))
    argument = max(ending, key=len, default=None)
    if argument is None or claim.startswith("return "):
        return None
    subject = claim.removesuffix(f" <= {argument}")
    if subject[0] in "'\"-0123456789[{" or subject in ("True", "False", "None"):
        return f"write a constant {argument} admits"
    if apart:
        found = link.counterexample[0] if link.counterexample else None
        loop = f", or pass an item, `for item in {subject}:`" if isinstance(found, list) else ""
        return f"no value {subject} may hold lies in {argument}: pass another value{loop}"
    return f"test `if {subject} in {argument}:` and make the call in that branch"


_IMPLICIT = "make the sink call outside the branch that tests the untrusted value"
_EMPTY = (
    "valgebra proves no value is a result of the tool, so the call returns none: call another "
    "tool, or give the call a `try:`/`except ToolError:` block for the error it ends in"
)
_RETRY = (
    "retry only a read-only or idempotent tool; give this call a `try:`/`except ToolError:` block"
)
_AGAIN = (
    "the call that failed may have acted on the same values: make this one under a test showing "
    "that one took another value, or after a read showing that it did not act"
)
#: What the gap of an error no block handles is named for.
_ERROR = "an error of "


#: The claim of a link reading a reference the program may not hold there.
_HELD = " is a value the program holds"
#: What a claim ending so takes: a retry, and the kind a key test or a loop reads as Python
#: does, the value of a key test an object and a loop's an array.
_ENDINGS = {
    " may be retried": _RETRY,
    " is an object, whose keys `in` reads": (
        "test a key on an object alone: `in` an array is membership, and a loop reads one"
    ),
    " is an array, whose items `for` reads": (
        "loop over an array alone: Python walks a string's characters and an object's keys"
    ),
}


def _witnessed(link: Link) -> str:
    """Return what a link's counterexample shows, as a note says it.

    A retry's is an array a loop reads, two iterations over which make the call on equal
    arguments; any other's is a value outside the set the claim names.
    """
    found = link.counterexample[0]
    if link.claim.endswith(" may be retried"):
        return f"two iterations over {found!r} make it on equal arguments"
    return f"{found!r} lies outside"


def _keyed(link: Link, lacking: tuple[str, ...] | None = None) -> str | None:
    """Return the key test that holds a field a link reads untested, if the link is one."""
    found = _key_test(link, lacking)
    if found is None:
        return None
    test, read, _ = found
    return f"test `{test}` and read `{read}` in that branch"


def _key_test(link: Link, lacking: tuple[str, ...] | None = None) -> tuple[str, str, Ref] | None:
    """Return the key test that holds a field a link reads untested, the read and the key's place.

    A record found lacking the key, or one whose key valgebra leaves undecided, holds the field
    under a test showing the key; an unbound variable or an absent record above it does not.
    The key is written as a program writes it (`valgebra_planning.program.quoted`), so the test
    reads back as that key: JSON's escape of a character past the Basic Multilingual Plane is
    two characters to Python. The reader refuses a test of the empty key, the key a branch
    without one holds (`valgebra_planning.program.Branch`), so none is offered for it: a test
    the reader refuses names no program its author can write.
    """
    subject = link.claim.removesuffix(_HELD)
    if subject == link.claim or not (link.counterexample or link.verdict == "undecided"):
        return None
    try:
        ref = _ref(_parse(subject, mode="eval").body)
    except (SyntaxError, ProgramError):
        return None
    # A claim the walk writes names the reference as the program does; another only ends alike.
    if not ref.path or str(ref) != subject:
        return None
    # The key the record may lack is the first the read could not show present, not the last.
    path = lacking or ref.path
    if not path[-1]:
        return None
    record = Ref(ref.variable, path[:-1])
    return f"if {quoted(path[-1])} in {record}:", str(ref), Ref(ref.variable, path)


#: What a program's author meant by a key no schema of its record lists, and whether the record
#: may hold that key all the same.
_Meant = tuple[str, bool]


def _meant(missing: Ref, holders: Mapping[str, Slot | None]) -> _Meant | None:
    """Return what to read for a key its record's schema does not list, or None where it does.

    The nearest listed name is the one a misspelling likely meant. Python reads an attribute in
    the normal form NFKC (The Python Language Reference, 3.15, §2.3.4), so `force_µN` written with
    the micro sign is read with the Greek letter, and only a subscript names that field.
    """
    *above, key = missing.path
    held = Ref(missing.variable, tuple(above))
    record = _slot_at(held, holders)
    if record is None or key in (listed := record.declared()) or not listed:
        return None
    holding = compile_schema({"required": [key]})
    may_hold = meet(record.values, holding) != "subset"
    alike = [name for name in listed if unicodedata.normalize("NFKC", name) == key]
    near = alike or get_close_matches(key, listed, 1)
    if not near:
        if may_hold:
            return None
        return f"{held} holds no {quoted(key)}, and lists {_and([*map(quoted, listed)])}", False
    read = f"`{Ref(held.variable, (*above, near[0]))}`"
    why = ", since Python reads an attribute's name in its normal form" if alike else ""
    return f"{held} lists no {quoted(key)}: read {read} for it{why}", may_hold


def _holders(block: Block, contracts: Mapping[str, Contract], task: Task) -> dict[str, Slot | None]:
    """Return the slot of the value each name holds, none for one that holds two at two places."""
    found: dict[str, Slot | None] = {name: slots[0] for name, slots in task.held.items()}

    def bind(name: str, value: Slot | None) -> None:
        found[name] = value if found.get(name, value) is value else None

    def walk(block: Block) -> None:
        for call in block.calls:
            if call.on_error is not None:
                walk(call.on_error)
            contract = contracts.get(call.tool)
            returns = contract is not None and contract.returns is not None
            bind(call.result, contract.result() if contract is not None and returns else None)
        end = block.end
        if isinstance(end, Branch):
            walk(end.then)
            walk(end.otherwise)
        elif isinstance(end, For):
            array = _slot_at(end.ref, found)
            bind(end.item, next(iter(() if array is None else item_slots(array)), None))
            walk(end.body)
            walk(end.after)

    walk(block)
    return found


def _slot_at(ref: Ref, holders: Mapping[str, Slot | None]) -> Slot | None:
    """Return the slot of ``ref``, or None where a step to it is one no schema lists."""
    slot = holders.get(ref.variable)
    for key in ref.path:
        if slot is None or key not in slot.declared():
            return None
        slot = declared_slot(slot, key)
    return slot


def _and(items: Sequence[str]) -> str:
    """Return ``items`` as a sentence lists them: `a`, `a and b`, `a, b and c`."""
    return ", ".join(items[:-1]) + " and " + items[-1] if len(items) > 1 else items[0]


def _key_note(
    link: Link, test: str, reads: list[str], lines: list[int], meant: _Meant | None = None
) -> str:
    """Return the one note for a key test that holds each read of ``reads`` at one place.

    ``link`` is the first such read's, whose value lacking the key the note shows; ``lines``
    are the lines of the statements reading them, one at least, since `critique` reads a text and
    each statement of it stands on a line.
    """
    held = (
        f"{reads[0]}{_HELD}" if len(reads) == 1 else f"{_and(reads)} are values the program holds"
    )
    placed = _placed(link.where, lines)
    shown = f"; {_witnessed(link)}" if link.counterexample else ""
    reading = _and([f"`{read}`" for read in reads])
    remedy = f"test `{test}` and read {reading} in that branch"
    if meant is not None:
        named, may_hold = meant
        remedy = f"{named}, or {remedy}" if may_hold else named
    return f"{link.verdict}: {held}{placed}{shown}; {remedy}"


#: A fresh rule's claim on a source's value, and a keyed rule's: the source, the calls, the sink.
_FRESH = re.compile(
    r"^flow .+?: \S+ from (?P<source>\S+) was returned after every call (?:to (?P<named>.+) )?"
    r"before (?P<sink>\S+)(?: that may act)?$"
)
_KEY = re.compile(
    r"^flow .+?: \S+ from (?P<source>\S+) was returned for the (?P<key>\S+) (?P<sink>\S+) takes$"
)


def _reread(claim: str, flow: Flow, tools: Container[str]) -> str | None:
    """Return the reading a fresh or keyed rule's refuted claim asks for, if the claim is one.

    The value came from a source the rule trusts, so passing another from it is no remedy: it
    is read again where the rule asks, after the last call that may act, or that the rule
    names, before the sink, or for the key the sink's call takes. A task's input is read once,
    so another source is read, or the sink is called while the input holds.
    """
    if (fresh := _FRESH.match(claim)) is not None:
        named, source, sink = fresh["named"], fresh["source"], fresh["sink"]
        acting = f"call to {named}" if named else "call that may act"
        if source in tools:
            return (
                f"read {source} again after the last {acting} before {sink}, and pass that reading"
            )
        read = " or ".join(sorted(name for name in flow.sources if name in tools))
        reading = f"pass what {read} returns after the last {acting}, or " if read else ""
        return f"{source} is the task's and is read once: {reading}call {sink} before any {acting}"
    if (keyed := _KEY.match(claim)) is not None:
        source, key, sink = keyed["source"], keyed["key"], keyed["sink"]
        return f"read {source} for the {key} {sink} takes, and pass that reading"
    return None


def _flowing(claim: str, flow: Flow, tools: Container[str]) -> str:
    """Return what keeps a value's flow whose claim is not proven, each edit the rule lets by.

    It names the tools the rule reads: a note's gain is the edit it names (Ray and Goyal 2026,
    §4.2).
    """
    if " runs under a test on " in claim:
        return _IMPLICIT
    if (reading := _reread(claim, flow, tools)) is not None:
        return reading
    sources = " or ".join(sorted(flow.sources))
    edits = [f"pass a value from {sources}" if flow.only else f"pass a value not from {sources}"]
    if flow.cleaned_by:
        edits.append(f"what {' or '.join(sorted(flow.cleaned_by))} returns for it")
    if flow.endorsed is not None:
        edits.append("test it into the rule's endorsed set first")
    return ", or ".join(edits)


#: What the walk adds to a link a remedy reads: the path to the key a record may lack, whether
#: no value of the reference lies in the argument, and the values a policy's link turns on. Most
#: links carry none.
_Hint = tuple[tuple[str, ...] | None, bool, Sameness | None]
_NO_HINT: _Hint = (None, False, None)


def _breach(verdict: str, breach: Breach, ends: Sequence[str]) -> str:
    """Return the note on a policy not kept at ``ends``: what breaks it, why, and the way on.

    Most of what a repair gains from a note is the edit it names, and the place and the value
    found alone gain little (Ray and Goyal 2026, §4.2): so the call that breaks the policy is
    named, its line, the state it reaches, the author's ``reason`` and each call that leads on.
    """
    policy, states, tool, line, of, ways, reason = breach
    sure, named = verdict == "refuted", " or ".join(states)
    if tool:
        said = f"{tool} {'reaches' if sure else 'may reach'} {named}"
    else:
        said = f"the path {'ends' if sure else 'may end'} in {named}, which is pending"
    said += f": {reason}" if reason else ""
    out = f"leave {tool} out" + (
        "" if sure else ", or test what the policy reads of it before the call"
    )
    on = [*ways] or ([out] if tool else [])
    about = f"{policy} for {of}" if of else policy
    # The top level is a place of no name, told only beside another: alone, the line is enough.
    at = _and([end or "the top level" for end in ends]) if len(ends) > 1 else ends[0]
    return "; ".join([f"{verdict}: policy {about}{_placed(at, [line])}: {said}", *on])


def _placed(where: str, lines: Iterable[int]) -> str:
    """Return where a note's link stands: its place in the tree, if it names one, and its lines."""
    read = [str(line) for line in lines]
    at = f"at {where}, " if where else ""
    return f" ({at}line{'s' * (len(read) > 1)} {_and(read)})"


def _kept(turned: Sameness) -> str:
    """Return what keeps a policy whose link turns on whether two values are one.

    The note names the two and what makes them one or two, and no call to make (Ray and Goyal
    2026, §4.2).
    """
    per, value, others, one, mint = turned
    if not others:
        return (
            f"the policy is read apart for {KEYS} values of {per} a path passes, and this path "
            "passes more: pass fewer, or loop over an array of them, each item read by itself"
        )
    note = (
        f"the policy is read for each {per}, and for {value} it is sure to hold only where "
        f"{value} is {'' if one else 'not '}the value {' or '.join(others)} holds, which the "
        "program does not show: "
    )
    if one:
        return (
            f"{note}where the calls are for one {per}, pass each the same value, and else make "
            f"the call it requires for {value} too"
        )
    note += "test them into sets with no value in common"
    if mint is None:
        return note
    tool, name = mint
    declared = json.dumps({"mints": {tool: [name]}})[1:-1]
    return (
        f"{note}, or, where {tool} returns a new one at each call, have the library say {declared}"
    )


def _remedy(
    link: Link,
    places: frozenset[str],
    contracts: Mapping[str, Contract] | None = None,
    hint: _Hint = _NO_HINT,
    flows: Sequence[Flow] = (),
) -> str | None:
    """Return what a program's author can change to prove a link, if the claim is one.

    A tool whose contract refuses some arguments it admits answers a retry of one with the same
    refusal, read-only or not, so its retry's remedy is a block taking the error the attempts
    leave, where the retry is accepted.
    """
    claim = link.claim
    retried = contracts is not None and claim.endswith(" may be retried")
    refusing = contracts.get(claim.removesuffix(" may be retried")) if retried else None
    if refusing is not None and refusing.refuses:
        return (
            f"{refusing.name} refuses some arguments its contract admits, and refuses a retry of "
            "one again: give this call a `try:`/`except ToolError:` block for the error the "
            "attempts leave"
        )
    lacking, apart, turned = hint
    keyed = _keyed(link, lacking)
    if keyed is not None:
        return keyed
    if turned is not None:
        return _kept(turned)
    if claim.endswith(" returns a value"):
        return _EMPTY
    flow = next((flow for flow in flows if claim.startswith(f"flow {flow.name}: ")), None)
    if flow is not None:
        return flow.refused(_flowing(claim, flow, contracts or {}))
    if f"error:{claim.removesuffix(' may be retried')}" in link.where.split("."):
        return _AGAIN
    ended = next((done for end, done in _ENDINGS.items() if claim.endswith(end)), None)
    return ended or _guard(link, places, apart=apart)


def _crossing(
    ref: Ref, call: Call, name: str, made: dict[str, str], types: Types, inputs: frozenset[str]
) -> str | None:
    """Return the note a binding of ``ref`` into the argument ``name`` of ``call`` takes.

    A binding takes one where it crosses the observed types.
    """
    source: SlotKey
    if ref.variable in made:
        source = ("result", made[ref.variable], ref.path)
    elif ref.variable in inputs:
        source = ("input", ref.variable, ref.path)
    else:
        return None
    target: SlotKey = ("argument", call.tool, (name,))
    if types.agree(source, target):
        return None
    if types.typed(source, target):
        return f"assumed: the observed calls show {ref} and {slot(call.tool, name)} as two types"
    return (
        f"assumed: the observed calls show {slot(call.tool, name)} taking a tool's result, and "
        f"{ref} is a task input they never show"
    )


def _crossed(block: Block, made: dict[str, str], types: Types, inputs: frozenset[str]) -> list[str]:
    """Return each binding whose value and argument the observed calls show as two types.

    A task input never observed is noted where it fills an argument a tool's result was seen in.
    """
    made = made | {call.result: call.tool for call in block.calls}
    notes = [
        note
        for call in block.calls
        for name, ref in call.bindings
        if isinstance(ref, Ref) and (note := _crossing(ref, call, name, made, types, inputs))
    ]
    nested = [call.on_error for call in block.calls if call.on_error is not None]
    if isinstance(block.end, Branch):
        nested += [block.end.then, block.end.otherwise]
    elif isinstance(block.end, For):
        nested += [block.end.body, block.end.after]
    for inner in nested:
        notes += _crossed(inner, made, types, inputs)
    return notes


def _gap(gap: Gap, contracts: Mapping[str, Contract]) -> str:
    """Return the note on what a path leaves uncovered, and for an error, what covers it.

    A block after an error stops only on a value the program holds there, and a bare retry of a
    tool that refuses is refused again, as the same arguments are, and one of a tool valgebra
    proves returns no value (`valgebra_planning.contracts.Contract.empty`) returns none, so the
    note offers each only where it can be written; a block calling on toward the goal always can.
    """
    if not gap.ref.startswith(_ERROR):
        return f"uncovered: {gap.ref}"
    tool = gap.ref.removeprefix(_ERROR)
    unretried = None
    if contracts[tool].refuses:
        unretried = f"{tool} refuses, so a bare retry is refused again"
    elif contracts[tool].empty():
        unretried = f"valgebra proves no value is a result of {tool}, so a retry returns none"
    if gap.held and unretried:
        cover = f"give the call a `try:`/`except ToolError:` block; {unretried}"
    elif gap.held:
        cover = (
            "give the call a `try:`/`except ToolError:` block, or `retry(...)` a read-only or "
            "idempotent tool"
        )
    elif unretried:
        cover = (
            f"no value is held there for a block to stop on, and {unretried}: only a block "
            "calling on toward the goal covers it"
        )
    else:
        cover = (
            "no value is held there for a block to stop on: `retry(...)` a read-only or "
            "idempotent tool, or give the call a block calling on toward the goal"
        )
    return f"uncovered: {gap.ref}; {cover}"


def _compared_alike(checked: Verification) -> None:
    """Refuse the first test Python's equality and a run's may part on, at its line.

    The walk narrows a belief by the test a run makes (Bertoli et al. 2006, Def. 3.4), under
    JSON's equality, and the text is Python, so a test is read only where the two answer alike
    on every value the belief holds.
    """
    if checked.parted:
        line, tested = checked.parted[0]
        what = (
            f"line {line}: Python holds True equal to 1 and False to 0, where a run holds a "
            f"boolean apart from every number, and {tested} may hold one where the test lists "
            "the other: list both, where both belong on one side"
        )
        raise ProgramError(what)


def _linked(
    program: Block,
    checked: Verification,
    contracts: Mapping[str, Contract],
    task: Task,
    flows: Sequence[Flow],
) -> list[str]:
    """Return a note for each link of ``program`` not proven, one for those a single edit proves."""
    unproven = [
        (place, link) for place, link in enumerate(checked.links) if link.verdict != "proven"
    ]
    if not unproven:
        return []
    places = frozenset(
        slot(contract.name, argument.path[0])
        for contract in contracts.values()
        for argument in contract.arguments
    )
    # Each read of a field a record may lack is a link, and one key test holds every read of it
    # at one place: such reads take one note, which names each line reading them. A call that
    # breaks a policy breaks it at each end past it, and takes one note naming them. Each is
    # written once the last read or end of it is known, where the first stands.
    notes: dict[object, Callable[[], str]] = {}
    keyed: dict[tuple[str, str, str], tuple[Link, list[str], list[int]]] = {}
    holders = _holders(program, contracts, task)
    broken: dict[tuple[str, Breach], list[str]] = {}
    for place, link in unproven:
        lacking = checked.lacking.get(place)
        if (breach := checked.broken.get(place)) is not None:
            ends = broken.setdefault((link.verdict, breach), [])
            ends.append(link.where)
            notes[link.verdict, breach] = partial(_breach, link.verdict, breach, ends)
        elif (found := _key_test(link, lacking)) is not None:
            test, read, missing = found
            at = link.verdict, link.where, test
            first, reads, lines = keyed.setdefault(at, (link, [], []))
            reads += [read] * (read not in reads)
            lines += [link.line] * (link.line not in lines)
            notes[at] = partial(_key_note, first, test, reads, lines, _meant(missing, holders))
        else:
            note = f"{link.verdict}: {link.claim}{_placed(link.where, [link.line])}"
            shown = [_witnessed(link)] if link.counterexample else []
            if not shown and link.verdict == "refuted" and " <= " in link.claim:
                shown = ["no JSON value tried lies outside"]
            hint = lacking, place in checked.apart, checked.sameness.get(place)
            remedy = _remedy(link, places, contracts, hint, flows)
            said = [note, *shown, *([] if remedy is None else [remedy])]
            notes[place] = partial("; ".join, said)
    return [written() for written in notes.values()]


def critique(
    source: str,
    contracts: Mapping[str, Contract],
    task: Task,
    *,
    examples: Mapping[str, Sequence[Any]] | None = None,
    errors: bool = False,
    policies: Sequence[Policy] = (),
    flows: Sequence[Flow] = (),
    types: Types | None = None,
    postconditions: Sequence[Postcondition] = (),
    sets: Mapping[str, Slot] | None = None,
) -> Critique:
    """Read, verify and critique a program proposed for ``task`` under the rules it is held to.

    ``errors``, ``policies``, ``flows``, ``postconditions`` and the library's ``sets`` are held as
    `valgebra_planning.verify.verify` holds them. Mined ``types`` decide nothing: a binding
    crossing two types the observed calls show is a note, and the program is accepted or not on
    its links alone. Raises `ProgramError` for a program the reader does not read or the verifier
    reads in more blocks than its bound or its stack holds (`valgebra_planning.verify.WalkError`),
    and at the line of a test against constants where Python's equality and a run's may part on the
    value tested (`valgebra_planning.verify.Parted`): the text would run otherwise than it is read.
    A tool whose name Python does not spell is called by its alias
    (`valgebra_planning.program.alias`).
    """
    given = _TOOLS.set(contracts)
    try:
        program = read_program(source, task.held)
    finally:
        _TOOLS.reset(given)
    if [*map(alias, contracts)] != [*contracts]:
        program = named(program, aliases(contracts))
    walked = partial(
        verify,
        contracts=contracts,
        task=task,
        examples=examples,
        errors=errors,
        policies=policies,
        flows=flows,
        postconditions=postconditions,
        sets=sets,
    )
    try:
        checked = walked(program)
    except WalkError as long:
        raise ProgramError(str(long)) from None
    _compared_alike(checked)
    notes = _linked(program, checked, contracts, task, flows)
    notes += [
        f"{_gap(gap, contracts)} (at {gap.where or 'top'})"
        + ("; the task tolerates it" * gap.tolerated)
        for gap in checked.gaps
    ]
    # An end no execution reaches holds its link vacuously: it is noted, and refutes nothing.
    notes += [
        f"unreached: {'stop' if left.stops else 'return'} {left.returned} "
        f"(at {left.where or 'top'}); valgebra proves "
        + (
            f"no value is a result of {left.tool}"
            if left.tool
            else f"no value meets the tests of {', '.join(left.tested)} on the way"
        )
        + f", so no execution {'stops' if left.stops else 'returns'} there"
        for left in checked.unreached
    ]
    # A return valgebra proves neither reached nor unreached counts toward no weak program.
    notes += [
        f"unproven: return {left.returned} (at {left.where or 'top'}); valgebra does not prove a "
        f"value meets the tests of {', '.join(left.tested)} on the way, so no execution is "
        "proven to return there"
        for left in checked.unproven
    ]
    notes += [f"assumed: {a}" for a in sorted({a for link in checked.links for a in link.assumed})]
    notes += [] if types is None else _crossed(program, {}, types, frozenset(task.held))
    if checked.verified:
        same = partial(proven_as, checked, walked)
        alike = unsaid(program, contracts, task, flows, policies, same, types)
        notes += [f"alike: {each}" for each in alike]
    return Critique(program, checked, tuple(notes))
