"""Typed tool stubs for a model to write a program against, and the loop that repairs it.

In code mode a model writes a program against typed tool APIs rather than calling tools one by
one. `stubs` gives those APIs as Python: one function a tool, every argument by name, its type
hint the kind its schema names or the `Literal` of the values it lists, and its docstring the
tool's own input and output JSON Schemas, since a pattern or a bound has no Python type and the
critic holds the program to the schemas.
`repair` is the loop of a model that proposes and a sound critic that checks, the critique
handed back as the next prompt (Kambhampati et al. 2024, §3.2): a program is critiqued, and its
critique handed back for the next proposal, until it is accepted or the rounds run out. The
model is any callable from the last critique to a program, so no model is part of this package.
"""

from __future__ import annotations

import json
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from valgebra_planning.contracts import Contract, Slot, Task, unshadowed
from valgebra_planning.critic import Critique, ProgramError, critique
from valgebra_planning.flows import Flow
from valgebra_planning.policy import Policy
from valgebra_planning.program import SETS, alias, aliases, place, quoted, spelled

__all__ = ["Repair", "feedback", "repair", "stub", "stubs"]

#: The Python a JSON Schema type is written as in a stub.
_HINTS = {
    "string": "str",
    "integer": "int",
    "number": "float",
    "boolean": "bool",
    "array": "list[Any]",
    "object": "dict[str, Any]",
    "null": "None",
}
#: A schema as a stub's docstring writes it.
_written = json.JSONEncoder(sort_keys=True).encode
#: What a stub's reader is told before the tools: the language the critic reads.
PREAMBLE = '''"""Tools to write a program against.

A program binds each call's result to a name and passes every argument by name: a value it
holds, a field of one, or a JSON constant. It tests a value with `if value in tool.argument:`,
`==`, `in (...)` or `"key" in value` on an object, each also negated, `not in` or `!=`, and
loops with `for item in value:` on an array, or `for _ in range(10):` a number of times, each name
the loop binds read in the iteration binding it. There is no `while`: a poll is a counted loop
returning under its test. It wraps a call to a read-only or idempotent tool in `retry(...)`, and
one call in `try:`/`except ToolError:`, the call alone in the `try` and no `else` or `finally`
after it.
It ends each path in `return value` or `stop(value)`.
Answer with the program alone, with no code fence and no text around it.
A program for another task reads:

    c1 = find_order(order_id=order_id)
    if c1.status in send_notice.status:
        c2 = send_notice(order_id=c1.order_id, status=c1.status)
        return c2.notice_id
    stop(c1.status)
"""

from typing import Any, Literal


class ToolError(Exception): ...


def retry(result: Any) -> Any: ...


def stop(value: Any) -> None: ...
'''


def _hint(schema: object) -> str:
    """Return the Python type a schema's `type` names, or that the first of its `allOf` does.

    Each branch of an `allOf` holds of every value, so the kind one names is every value's.
    """
    while isinstance(schema, dict):
        kind = schema.get("type")
        if isinstance(kind, str):
            return _HINTS.get(kind, "Any")
        branches = schema.get("allOf")
        if not isinstance(branches, list):
            break
        schema = next((one for one in branches if isinstance(one, dict) and "type" in one), None)
    return "Any"


def _literal(slot: Slot) -> str | None:
    """Return the `Literal` of the values an argument's schema lists, or None for no such list.

    `Slot.listed` holds the JSON values a schema with `enum` or `const` admits, the rest of the
    schema applied (JSON Schema 2020-12 Validation, §6.1.2, §6.1.3), an integral number in both
    of its spellings. A `Literal` holds a `str`, an `int`, a `bool` or `None` (PEP 586), so the
    float spelling of a listed integer is left out and a list holding a float that is no integer
    has none. `True` is equal to `1` in Python and not in JSON, so a value is kept by its type as
    well. A list naming both booleans, or `null` alone, is the set a kind's hint names, `bool`
    or `None`, and is written so.
    """
    listed = slot.listed()
    if not listed:
        return None
    kept: list[object] = []
    for value in listed:
        if isinstance(value, float):
            if value.is_integer():
                continue
            return None
        # The companion lists each member once by its kind and JSON value (`finite`), which for a
        # text, an integer, a boolean and null is its value: none is listed twice.
        kept.append(value)
    named = {(type(value), value) for value in kept}
    if named == {(bool, True), (bool, False)}:
        return "bool"
    if named == {(type(None), None)}:
        return "None"
    return f"Literal[{', '.join(map(repr, kept))}]"


def stub(contract: Contract) -> str:
    """Return a tool's stub: its signature, and its input and output schemas as its docstring.

    The docstring is raw, as PEP 257 asks of one holding a backslash, so the docstring Python
    builds is the text written (The Python Language Reference, 3.15, §2.5.6): each schema's JSON,
    as ``json.dumps`` writes it, escapes included, which ``json.loads`` reads back.
    """
    arguments = [
        f"{slot.path[0]}: {_literal(slot) or _hint(slot.schema)}"
        + ("" if slot.required else " = ...")
        for slot in sorted(contract.arguments, key=lambda slot: not slot.required)
        if spelled(slot.path[0])
    ]
    parameters = ["*", *arguments] if arguments else []
    unspelled: list[str] = []
    if len(arguments) < len(contract.arguments):
        names = {slot.path[0] for slot in contract.arguments}
        unspelled = sorted(name for name in names if not spelled(name))
        rest = "named"
        while rest in names:
            rest += "_"
        parameters.append(f"**{rest}: Any")
    inputs = contract.arguments[0].root if contract.arguments else {"type": "object"}
    returns = contract.result().schema if contract.results else None
    doc = [f"Arguments, as JSON Schema: {_written(inputs)}"]
    doc.append(
        "Returns no value a program can read."
        if returns is None
        else f"Returns, as JSON Schema: {_written(returns)}"
    )
    told = [_docstring(line) for line in (contract.title, contract.description) if line]
    said = [*told, *_kinds(contract)]
    if said:
        doc.insert(0, "\n\n    ".join(said))
    called = alias(contract.name)
    if called != contract.name:
        doc.insert(0, _unended(f"The tool {contract.name!r}, called by this name."))
    if unspelled:
        listed = ", ".join(map(quoted, unspelled))
        passed = f"Passed by name in a dictionary, as **{{{quoted(unspelled[0])}: x}}: {listed}."
        doc.insert(0, _unended(passed))
    body = "\n\n".join(f"    {line}" for line in doc)
    signature = f"def {called}({', '.join(parameters)})"
    return f'{signature} -> {_hint(returns)}:\n    r"""{body.strip()}\n    """\n    ...\n'


#: What a raw docstring cannot hold as it stands: three quotes, which end it, a line's end, after
#: which its indent is written, NUL, which no Python source holds, and a lone surrogate, which no
#: UTF-8 text encodes.
_UNWRITTEN = re.compile('[\r\n\x00\ud800-\udfff]|"""')

#: A line's end in Python source, LF, CR LF or CR, each read as LF even inside a string literal
#: (The Python Language Reference, 3.15, §2.1.2): `str.splitlines` splits on eight more.
_LINE_END = re.compile("\r\n|\r|\n")


def _docstring(text: str) -> str:
    r"""Return a listing's words as a stub's raw docstring holds them, each later line indented.

    A backslash stands as written. Three quotes would end the docstring, and Python compiles no
    source holding NUL or a lone surrogate: each is written as its escape, ``\"\"\"``,
    ``\u0000`` or ``\ud800``, which the docstring holds as written. A line ends where Python's
    source ends one, and a last line's end opens no line.
    """
    if text.isascii():
        # No ASCII text holds a lone surrogate, and substring tests cost less than a search.
        if "\r" not in text and "\n" not in text and "\x00" not in text and '"""' not in text:
            return text
    elif not _UNWRITTEN.search(text):
        return text
    escaped = re.sub("[\x00\ud800-\udfff]", lambda one: f"\\u{ord(one[0]):04x}", _unended(text))
    lines = _LINE_END.split(escaped)
    return "\n    ".join(line.rstrip() for line in lines[: -1 if lines[-1] == "" else None])


def _unended(line: str) -> str:
    """Return ``line``, a literal's text in a docstring, its three quotes each escaped.

    ``repr`` escapes NUL and a lone surrogate, and leaves three quotes, which end the docstring.
    """
    return line.replace('"""', '\\"\\"\\"')


def _kinds(contract: Contract) -> list[str]:
    """Return what a tool's hints say of calling it again: read-only or idempotent, or none.

    The preamble retries a read-only or idempotent tool alone, so a stub says which one is.
    """
    if "readOnlyHint" in contract.hints:
        return ["Read-only."]
    return ["Idempotent."] if "idempotentHint" in contract.hints else []


def _named(sets: Mapping[str, Slot]) -> str:
    """Return the stub of the sets a library names: how a program tests each, and its schema."""
    listed = (
        f"    `if value in {_unended(place(SETS, slot.path))}:`, as JSON Schema: "
        f"{_written(slot.schema)}"
        for _, slot in sorted(sets.items())
    )
    doc = "\n\n".join(["    Sets to test a value against, beside a tool's arguments.", *listed])
    return f'class {SETS}:\n    r"""{doc.strip()}\n    """\n'


def _ruled(rules: Sequence[Policy | Flow]) -> str:
    """Return what a program is held to beside the schemas: each rule's name, and why it holds.

    Each is a comment, whose line ends where Python's source ends one, so a name or a reason of
    several lines goes on in comments of its own.
    """
    told = [_docstring(rule.refused(rule.name)).split("\n    ") for rule in rules]
    listed = [f"# - {line}" for line in map("\n#   ".join, told)]
    return "\n".join(["# Rules a program is held to:", *listed, ""])


def stubs(
    contracts: Mapping[str, Contract],
    sets: Mapping[str, Slot] | None = None,
    *,
    policies: Sequence[Policy] = (),
    flows: Sequence[Flow] = (),
) -> str:
    """Return the stubs of every tool, after the preamble stating the language a program uses.

    The ``policies`` and ``flows`` a program is held to follow the preamble, each by its name and
    its ``reason``, so a model reads a rule before a refusal names it. The ``sets`` a library
    names come next, each with its JSON Schema and the test a program writes of it. Raises
    `ValueError` for two tools one alias spells, as `valgebra_planning.program.aliases` refuses
    them, and for a tool named ``sets`` beside sets the library names: the stubs would define one
    name twice.
    """
    unshadowed(contracts, sets or {})
    # Two aliases collide only where one differs from its tool's name.
    if any(alias(name) != name for name in contracts):
        aliases(contracts)
    rules = (*policies, *flows)
    told = [_ruled(rules)] if rules else []
    told += [_named(sets)] if sets else []
    return "\n\n".join([PREAMBLE, *told, *(stub(contracts[name]) for name in sorted(contracts))])


@dataclass(frozen=True, slots=True)
class Repair:
    """The rounds a program took: each source proposed and its critique, or why it was not read.

    ``accept`` is the mode the rounds ran in, `repair`'s.
    """

    rounds: tuple[tuple[str, Critique | str], ...]
    accept: Literal["strong", "weak"] = "strong"

    @property
    def accepted(self) -> bool:
        """Return whether the last program proposed was accepted: proven, stopping nowhere."""
        last = self.rounds[-1][1] if self.rounds else None
        return isinstance(last, Critique) and last.accepted

    @property
    def met(self) -> bool:
        """Return whether the last program proposed met the mode the rounds ran in.

        Under ``accept="weak"`` a program weak under its task's stops meets it, which ends the
        rounds though `accepted` reads false.
        """
        last = self.rounds[-1][1] if self.rounds else None
        if not isinstance(last, Critique):
            return False
        return last.accepted or (self.accept == "weak" and last.weak)


def feedback(checked: Critique | str) -> str:
    """Return a critique as the text handed back to the model: each note, a line."""
    if isinstance(checked, str):
        return f"the program is not read: {checked}"
    return "\n".join(checked.notes) if checked.notes else "accepted"


#: What opens and closes a code fence, at the start of a line.
_FENCES = "```", "~~~"


def _critiqued(
    source: str, contracts: Mapping[str, Contract], task: Task, rules: Mapping[str, Any]
) -> tuple[str, Critique | str]:
    """Return the program ``source`` holds, and its critique, or why it is not read.

    A model asked for code often answers with it between code fences: a text the critic does not
    read is read inside the one fence it is, each line of it where it stood, and a text around a
    fence is refused by name, which `invalid syntax` is not.
    """
    try:
        return source, critique(source, contracts, task, **rules)
    except ProgramError as error:
        told = str(error)
    lines = source.splitlines()
    fences = [at for at, line in enumerate(lines) if line.lstrip().startswith(_FENCES)]
    if not fences:
        return source, told
    first, *closing = fences
    last = fences[-1]
    if len(closing) != 1 or "".join([*lines[:first], *lines[last + 1 :]]).strip():
        alone = "send the program alone, with no fence and no text around it"
        return source, f"line {first + 1} opens a code fence: {alone}"
    inside = "\n".join([*[""] * (first + 1), *lines[first + 1 : last]])
    return _critiqued(textwrap.dedent(inside), contracts, task, rules)


def repair(
    propose: Callable[[str | None], str],
    contracts: Mapping[str, Contract],
    task: Task,
    *,
    rounds: int = 3,
    accept: Literal["strong", "weak"] = "strong",
    **rules: Any,
) -> Repair:
    """Propose, critique and hand the critique back, until a program is accepted or ``rounds`` end.

    ``propose`` takes the last critique as text, None the first time, and returns a program's
    source. The ``rules`` are those `valgebra_planning.critic.critique` holds a program to.
    With ``accept="weak"``, a program valgebra proves some path of which returns, and whose
    every stop the task tolerates, ends the rounds too: a task no program covers on every path,
    as an object a detector may not find, is met by one stopping only where the task says it
    may.
    """
    done: list[tuple[str, Critique | str]] = []
    told: str | None = None
    for _ in range(rounds):
        source, checked = _critiqued(propose(told), contracts, task, rules)
        done.append((source, checked))
        if isinstance(checked, Critique) and (
            checked.accepted or (accept == "weak" and checked.weak)
        ):
            break
        told = feedback(checked)
    return Repair(tuple(done), accept)
