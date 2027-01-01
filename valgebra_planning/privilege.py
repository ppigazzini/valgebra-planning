r"""Privilege policies in Progent's format, read as valgebra sets (Shi et al. 2025, §4.1).

A policy maps each tool to its rules, each a priority, an effect, a condition and a fallback
(Shi et al. 2025, Fig. 9), read here as the list Progent's code writes, ``[priority, effect,
condition, fallback]``, where the paper's figure names them in an object: effect 0 allows and 1
forbids, and the condition maps an argument to the JSON Schema its value must meet or to a
regular expression a string value must match from its start, which is refused where it is no
pattern alone. A condition checks only the arguments a call passes. Rules are tried by
priority, a forbidding rule before an allowing one of the same priority, and the first whose
condition holds decides; a call no rule matches, and a call to a tool the policy names no rule
for, is denied. Within one priority that is the order Progent applies a policy in (Shi et al.
2025, §4.2, Alg. 2), which reads no priority. A rule asking the user (fallback 2 in that code)
is read as denied, the reading that admits no call the user did not approve. Every regular
expression, a schema's ``pattern`` among them, is read in ECMA-262's dialect, as JSON Schema
2020-12 Validation, §6.3.3 has it, where Progent's code reads Python's: the two part at ``$``,
``.``, ``\d``, ``\w``, ``\s`` and ``\b``. A set, a note and a program held to a policy are
ECMA-262's; an update is read in both dialects (`updates`).

The calls a policy allows to a tool are then a set (Shi et al. 2025, §4.3): each allowing rule's
condition, minus the conditions of every rule tried before it, joined. Progent asks an SMT
solver whether an update narrows a policy, a tool at a time (Shi et al. 2025, §4.3); here the
question is an inclusion between two such sets, which valgebra decides, refutes with a call
that one policy allows and the other does not, or leaves undecided.

`notes` names, beside them, a call a policy allows that its author likely does not mean: one a
pattern matches only in part, as ``kitchen|hall`` matches ``kitchenx``, and one leaving out an
argument an allowing rule restricts, which the tool takes without it.
"""

from __future__ import annotations

import json
import random
import sys
from collections.abc import Generator, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import Any, Literal

from valgebra_planning._dialect import python_schema
from valgebra_planning._valgebra import (
    JSON,
    Sampler,
    Unsupported,
    Validator,
    anything,
    compile_schema,
    compile_with_fallbacks,
    complement,
    ecma,
    intersection,
    nothing,
    union,
)
from valgebra_planning.contracts import EDGES, FINITE, Contract
from valgebra_planning.policy import Policy, Transition
from valgebra_planning.vacuity import Finding

__all__ = [
    "Change",
    "Rule",
    "Update",
    "allowed",
    "as_policy",
    "describe",
    "notes",
    "read_privileges",
    "read_rules",
    "updates",
]

Change = Literal["narrowing", "expansion", "undecided"]


@dataclass(frozen=True, slots=True)
class Rule:
    """One rule of a tool: its priority, whether it allows, and the condition as a schema."""

    priority: int
    allows: bool
    condition: dict[str, Any]


def _restriction(restriction: object) -> object:
    """Return the schema an argument's restriction is: a schema, or a match from the start.

    A string restriction is read only where it is a pattern alone, and is `Unsupported`
    otherwise: wrapped to match from the start, ``a)|(b`` would read as ``^(?:a)|(b)``, which
    allows ``xb``, where neither dialect reads it as a pattern.
    """
    if isinstance(restriction, dict):
        return restriction
    if isinstance(restriction, str):
        ecma(restriction)
        return {"type": "string", "pattern": f"^(?:{restriction})"}
    # Progent's check raises on any other restriction, so its rule never matches.
    return False


#: What a rule holds in Progent's format, before the fallback its runtime reads.
_PARTS = 3


def read_rules(rules: Iterable[Sequence[Any]]) -> tuple[Rule, ...]:
    """Read a tool's rules in the order they are tried: by priority, forbidding first.

    Rules that are no list are a `TypeError`, and a rule of another shape a `ValueError`. A priority
    that is no integer and an effect that is neither 0, which allows, nor 1, which
    forbids, are a `ValueError`: 1.5 cut to 1 tries a rule before one it stands past, and a policy
    that allows more then reads as a narrowing.
    """
    if isinstance(rules, str | Mapping) or not isinstance(rules, Iterable):
        message = f"a tool's rules are a list, not {rules!r}"
        raise TypeError(message)
    rules = list(rules)
    for rule in rules:
        listed = isinstance(rule, list | tuple) and len(rule) >= _PARTS
        if not listed or not isinstance(rule[2], Mapping):
            message = (
                "a rule is a list of its priority, its effect and an object of its restrictions, "
                f"not {rule!r}"
            )
            raise ValueError(message)
        if type(rule[0]) is not int or type(rule[1]) is not int or rule[1] not in (0, 1):
            message = f"a rule's priority is an integer and its effect 0 or 1, not {rule[:2]!r}"
            raise ValueError(message)
    read = [
        Rule(
            rule[0],
            rule[1] == 0,
            {
                "type": "object",
                "properties": {name: _restriction(r) for name, r in rule[2].items()},
            },
        )
        for rule in rules
    ]
    return tuple(sorted(read, key=lambda rule: (rule.priority, rule.allows)))


def allowed(rules: Sequence[Rule]) -> Validator[Any]:
    """Return the argument records the rules allow: each allowing one's, minus those tried first."""
    allows, tried = nothing, nothing
    for rule in rules:
        matched = compile_schema(rule.condition)
        if rule.allows:
            allows = union(allows, intersection(matched, complement(tried)))
        tried = union(tried, matched)
    return allows


def read_privileges(policy: Mapping[str, Iterable[Sequence[Any]]]) -> dict[str, tuple[Rule, ...]]:
    """Read a policy in Progent's format: each tool's rules, in the order they are tried.

    A policy that is no object is a `TypeError`, and a tool's rules are refused as `read_rules`
    refuses them, naming the tool.
    """
    if not isinstance(policy, Mapping):
        message = f"a privilege policy is an object of each tool's rules, not {policy!r}"
        raise TypeError(message)
    read = {}
    for tool, rules in policy.items():
        with named(tool):
            read[tool] = read_rules(rules)
    return read


@contextmanager
def named(tool: str) -> Generator[None]:
    """Name ``tool`` in why its rules are refused."""
    try:
        yield
    except (TypeError, ValueError) as refused:
        refused.args = (f"tool {tool!r}: {refused}",)
        raise


@dataclass(frozen=True, slots=True)
class Update:
    """Whether a new policy narrows an old one for a tool, and the calls showing an expansion.

    The verdict holds where each pattern is read in ECMA-262's dialect, as valgebra-jsonschema
    and the proxy read it, and where it is read in Python's, as Progent's runtime does
    (`valgebra_planning._dialect`).
    """

    tool: str
    change: Change
    witness: tuple[Any, ...] = ()
    #: Whether the expansion shows only where each pattern is read in Python's dialect.
    python: bool = False
    #: The patterns of either policy Python's dialect reads apart from ECMA-262's where no
    #: pattern written in ECMA-262's carries its meaning: each leaves a narrowing undecided.
    unread: tuple[str, ...] = ()


def _stated(rule: Rule) -> Iterator[dict[str, Any]]:
    """Yield a call for each value ``rule`` states of an argument: a bound, or a member it lists.

    A limit raised allows its new bound, and a list made longer its new member.
    """
    for name, restriction in rule.condition["properties"].items():
        if isinstance(restriction, dict):
            yield from (
                {name: restriction[key]} for key in ("maximum", "minimum") if key in restriction
            )
            listed = restriction.get("enum")
            yield from ({name: value} for value in (listed if isinstance(listed, list) else ()))


def _drawn(rules: Sequence[Rule], restricted: Iterable[str]) -> list[Any]:
    """Return candidate calls: each value a rule states, edges for every argument, and draws.

    The draws use a fixed seed; the edges are one-argument records holding each edge value of
    the cells, for every argument a rule restricts. Each candidate comes again with a line feed
    after each string it holds, before which Python's ``$`` matches and ECMA-262's does not. None
    holds an infinity, which no JSON text of a call writes: the largest number one does comes last.
    """
    drawn: list[Any] = [call for rule in rules for call in _stated(rule)]
    drawn += [{name: edge} for name in sorted(restricted) for edge in EDGES]
    for rule in rules:
        try:
            drawn += Sampler(rule.condition, random.Random(0)).draw(rule.condition, 24)
        except (Unsupported, RecursionError):
            continue
    drawn += [{name: sys.float_info.max} for name in sorted(restricted)]
    written = [call for call in drawn if FINITE.is_valid(call)]
    return written + [
        {name: f"{value}\n" if isinstance(value, str) else value for name, value in call.items()}
        for call in written
    ]


def _verdict(
    before: Sequence[Rule], after: Sequence[Rule], calls: Iterable[Any]
) -> tuple[Change, tuple[Any, ...]]:
    """Return whether ``after``'s calls lie inside ``before``'s, and the calls refuting it.

    An update allowing no call the old policy refuses needs no approval (Shi et al. 2025, §4.3).
    Of ``calls`` that ``after`` allows and ``before`` does not, each comes down to the arguments
    that show it, and the first for each set of them is returned, so that a policy widened in two
    arguments is shown by a call for each, and a tool opened whole, to the call that passes
    nothing as well, by one; without one, valgebra decides the inclusion, over the
    values valgebra-jsonschema reads: an instance of a subclass of `int`, which no JSON call
    holds, lies in a range and in no `enum`, so a range of listed numbers in place of the list is
    no subset.
    """
    old, new = allowed(before), allowed(after)

    def widened(call: dict[str, Any]) -> bool:
        return new.is_valid(call) and not old.is_valid(call)

    opened = widened({})
    shown: dict[frozenset[str], dict[str, Any]] = {}
    for call in calls:
        if widened(call):
            if opened:
                return "expansion", (call,)
            least = call
            for name in call:
                fewer = {other: value for other, value in least.items() if other != name}
                if widened(fewer):
                    least = fewer
            shown.setdefault(frozenset(least), least)
    if shown:
        return "expansion", tuple(shown.values())
    answer = new.relation_to(old)
    if answer == "subset":
        return "narrowing", ()
    return ("expansion" if answer == "not_subset" else "undecided"), ()


def _in_python(rules: Sequence[Rule], unread: list[str]) -> tuple[Rule, ...]:
    """Return ``rules`` with each pattern as Python's `re` reads it, in ECMA-262's dialect."""
    return tuple(replace(rule, condition=python_schema(rule.condition, unread)) for rule in rules)


def _update(tool: str, before: tuple[Rule, ...], after: tuple[Rule, ...]) -> Update:
    """Return whether ``after`` narrows ``before`` in both dialects a pattern is read in."""
    restricted = {name for rule in (*before, *after) for name in rule.condition["properties"]}
    calls = _drawn(after, restricted)
    change, witness = _verdict(before, after, calls)
    if change == "expansion":
        return Update(tool, change, witness)
    unread: list[str] = []
    python = _in_python(before, unread), _in_python(after, unread)
    if unread:
        return Update(tool, "undecided", unread=tuple(dict.fromkeys(unread)))
    if python == (before, after):
        return Update(tool, change)
    # Read the same calls: each string comes with a line feed after it, which Python's `$`
    # matches before, and valgebra decides the rest, Python's `.` matching a carriage return.
    read, shown = _verdict(*python, calls)
    if read == "expansion":
        return Update(tool, read, shown, python=True)
    return Update(tool, "narrowing" if change == read == "narrowing" else "undecided")


def updates(old: Mapping[str, Sequence[Rule]], new: Mapping[str, Sequence[Rule]]) -> list[Update]:
    """Return, for each tool the new policy names, whether it narrows the old policy's calls.

    A narrowing is applied without asking, and an expansion needs approval, as Progent has it
    (Shi et al. 2025, §5). Progent's runtime reads a pattern in Python's dialect, and the proxy
    and valgebra-jsonschema in ECMA-262's (Shi et al. 2025, §7), so an update is a narrowing
    only where it is one in both: an expansion in either is one, and a pattern Python reads
    apart where no pattern written in ECMA-262's carries its meaning leaves it undecided.
    """
    return [
        _update(tool, tuple(old.get(tool, ())), tuple(rules)) for tool, rules in sorted(new.items())
    ]


def as_policy(name: str, privileges: Mapping[str, Sequence[Rule]], tools: Iterable[str]) -> Policy:
    """Return the privilege policy as an automaton the verifier, planner and runner read.

    A call outside a tool's allowed set reaches the bad state ``denied``; a tool the policy names
    no rule for is denied every call.
    """
    transitions = tuple(
        Transition(
            "allowed",
            tool,
            complement(allowed(privileges[tool])) if tool in privileges else anything,
            "denied",
        )
        for tool in sorted(set(tools) | set(privileges))
    )
    return Policy(name, "allowed", frozenset({"denied"}), transitions)


def describe(update: Update) -> str:
    """Return an update as a line: the tool, the change, and the calls showing an expansion.

    There is one for each argument, or set of them, the new policy widens, and the line says so
    where no call was found. It names Python's dialect where the expansion shows only there, and
    the patterns it reads apart where they leave the change undecided.
    """
    dialect = " in Python's dialect" if update.python else ""
    shown = ", no call found that shows it" if update.change == "expansion" else ""
    if update.witness:
        shown = f", allowing {' and '.join(map(json.dumps, update.witness))}"
    unread = f", Python's dialect reading {', '.join(update.unread)} apart" if update.unread else ""
    return f"{update.tool}: {update.change}{dialect}{shown}{unread}"


def notes(
    privileges: Mapping[str, Sequence[Rule]], tools: Mapping[str, Contract] | None = None
) -> list[Finding]:
    """Return, for each tool, calls its allowing rules allow that their author likely does not mean.

    Each note names a call the policy allows:

    - one whose argument an allowing rule's pattern matches only in part: a string restriction
      is matched from its start alone and a schema's ``pattern`` searches, so ``kitchen|hall``
      allows ``kitchenx``. The value is a string the pattern matches whole, with text after it;
    - with ``tools``, one leaving out an argument an allowing rule restricts, which the tool
      takes without it: a condition reads only the arguments a call passes, so a cap on a speed
      holds no call that leaves the speed to the tool.

    Each argument of a tool is noted once of each, for the first rule tried that shows it. A
    pattern valgebra cannot read whole is not noted, nor a rule the sampler runs out of stack
    on, as `updates` draws from none. A note decides nothing: `allowed` and `as_policy` read the
    policy as written.
    """
    found: list[Finding] = []
    for tool, rules in sorted(privileges.items()):
        policy = allowed(rules)
        contract = None if tools is None else tools.get(tool)
        shown: set[tuple[str, str]] = set()
        for rule in rules:
            if rule.allows:
                for name, kind, call in _noted(policy, rule, contract):
                    if (name, kind) not in shown:
                        shown.add((name, kind))
                        found.append(
                            Finding(tool, _NOTED[kind].format(json.dumps(call), name), "proven")
                        )
    return found


#: What each kind of note says of the call it names and the argument.
_NOTED = {
    "part": "allows {}, which the pattern of {} matches only in part",
    "left out": "allows {}, which leaves out {}, an argument an allowing rule restricts",
}


def _noted(
    policy: Validator[Any], rule: Rule, contract: Contract | None
) -> Iterable[tuple[str, str, dict[str, Any]]]:
    """Yield each argument of an allowing rule a note names, the note's kind, and its call."""
    matched = compile_schema(rule.condition)
    for name in rule.condition["properties"]:
        call = _in_part(policy, matched, rule, name)
        if call is not None:
            yield name, "part", call
        call = None if contract is None else _left_out(policy, contract, rule, name)
        if call is not None:
            yield name, "left out", call


#: What a note puts after a string a pattern matches whole, to show one it matches in part: a
#: letter, a word after a space, and a line after a break.
_PAST = ("x", " x", "\nx")

#: How many tries a note draws a value from a set in, to find the call it names.
_NOTE_DRAWS = 8


def _draws(root: object, schema: object) -> list[Any]:
    """Return the values a note draws from ``schema``, a reference in it read in ``root``."""
    return Sampler(root, random.Random(0)).draw(schema, _NOTE_DRAWS)


def _in_part(
    policy: Validator[Any], matched: Validator[Any], rule: Rule, name: str
) -> dict[str, Any] | None:
    """Return a call the policy allows whose ``name`` the rule's pattern matches only in part.

    ``matched`` holds the calls the rule's condition holds of. The pattern is read whole in the
    condition, where a reference in it resolves as `allowed` resolves it.
    """
    properties = rule.condition["properties"]
    restriction = properties[name]
    if not isinstance(restriction, dict) or not isinstance(restriction.get("pattern"), str):
        return None
    whole = {**restriction, "pattern": f"^(?:{restriction['pattern']})$"}
    condition = {**rule.condition, "properties": {**properties, name: whole}}
    try:
        within = compile_schema(condition)
        drawn = _draws(condition, whole)
    except (Unsupported, RecursionError):
        return None
    for text in drawn:
        for past in _PAST if isinstance(text, str) else ():
            call = {name: text + past}
            if matched.is_valid(call) and not within.is_valid(call) and policy.is_valid(call):
                return call
    return None


def _left_out(
    policy: Validator[Any], contract: Contract, rule: Rule, name: str
) -> dict[str, Any] | None:
    """Return a call the policy allows and the tool takes, leaving out ``rule``'s ``name``.

    The call is a record drawn from the tool's input schema with one drawn from the rule's
    condition laid over it, each read in its own document, and ``name`` dropped. A restriction
    every value meets restricts nothing a call could leave out.
    """
    _, restriction = compile_with_fallbacks(rule.condition, rule.condition["properties"][name])
    if JSON.relation_to(restriction) == "subset":
        return None
    inputs = contract.schemas[0]
    try:
        taken, met = _draws(inputs, inputs), _draws(rule.condition, rule.condition)
    except RecursionError:
        return None
    for record in taken:
        for over in met:
            call = {key: value for key, value in (record | over).items() if key != name}
            if contract.accepts.is_valid(call) and policy.is_valid(call):
                return call
    return None
