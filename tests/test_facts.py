"""A walk that reads paths holding equal facts once proves what one reading each path proves."""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import _facts
from valgebra_planning import verify as walks
from valgebra_planning._instances import Instances, Past, Placed
from valgebra_planning.contracts import (
    Contract,
    Task,
    read_contract,
    read_postcondition,
    read_task,
)
from valgebra_planning.critic import ProgramError, critique, read_program
from valgebra_planning.flows import Flow, read_flow
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import Const, Ref
from valgebra_planning.verify import Verification, WalkError, verify

DOOR = {"enum": ["a", "b", "c"]}
FLAG = {"type": "boolean"}


def _tool(
    name: str,
    inputs: dict[str, Any],
    results: dict[str, Any],
    *,
    reads: bool = False,
    mints: Sequence[str] = (),
) -> Contract:
    spec = {
        "name": name,
        "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
        "outputSchema": {"type": "object", "properties": results, "required": [*results]},
    }
    hints = {"annotations": {"readOnlyHint": True}} if reads else {}
    return read_contract(spec | hints, mints=mints)


TOOLS = {
    tool.name: tool
    for tool in (
        _tool("ask", {"door": DOOR}, {"yes": FLAG}),
        _tool("open", {"door": DOOR}, {"ok": FLAG, "door": DOOR}),
        _tool("look", {"door": DOOR}, {"door": DOOR, "ok": FLAG}),
        _tool("peek", {"door": DOOR}, {"ok": FLAG}, reads=True),
        _tool("enter", {"door": DOOR, "ok": {"const": True}}, {"ok": FLAG}),
        _tool("reset", {}, {"ok": FLAG}),
        _tool("issue", {}, {"key": {"type": "string"}}, mints=["key"]),
        _tool("spend", {"key": {"type": "string"}}, {"ok": FLAG}),
    )
}
DOORS = {"type": "array", "items": DOOR}
#: ``u`` holds no door twice, so an item of it read before is a past one.
INPUTS = {"x": DOOR, "y": DOOR, "z": DOOR, "n": DOORS, "u": DOORS | {"uniqueItems": True}}
TASK = read_task("t", INPUTS, True)


def _asked(name: str, *, per: bool = False, lapse: bool = False) -> Policy:
    """Return the rule that an open spends a yes, which a reset, and a minute, take back."""
    steps: list[dict[str, Any]] = [
        {"from": "no", "tool": "ask", "result": {"properties": {"yes": {"const": True}}}},
        {"from": "yes", "tool": "open", "to": "no"},
        {"from": "no", "tool": "open", "to": "bad"},
        {"from": "yes", "tool": "reset", "to": "no"},
    ]
    steps[0]["to"] = "yes"
    steps += [{"from": "yes", "after_s": 60, "to": "no"}] * lapse
    spec = {"name": name, "initial": "no", "bad": ["bad"], "transitions": steps}
    return read_policy(spec | ({"per": "door"} if per else {}))


ASKED, EACH = _asked("asked"), _asked("asked each", per=True)
LAPSING = _asked("asked a while", lapse=True)
CLOSED = read_policy(
    {
        "name": "closed",
        "initial": "idle",
        "bad": [],
        "pending": ["owed"],
        "transitions": [
            {
                "from": "idle",
                "tool": "look",
                "result": {"properties": {"ok": {"const": True}}},
                "to": "owed",
            },
            {"from": "owed", "tool": "reset", "to": "idle"},
        ],
    }
)


#: A key is spent once.
SPENT = read_policy(
    {
        "name": "spent",
        "per": "key",
        "initial": "new",
        "bad": ["twice"],
        "transitions": [
            {"from": "new", "tool": "spend", "to": "spent"},
            {"from": "spent", "tool": "spend", "to": "twice"},
        ],
    }
)
#: A rule that reads what a call changing nothing returned.
PEEKED = read_policy(
    {
        "name": "peeked",
        "initial": "idle",
        "bad": [],
        "transitions": [
            {
                "from": "idle",
                "tool": "peek",
                "result": {"properties": {"ok": {"const": True}}},
                "to": "seen",
            }
        ],
    }
)


def _flow(**more: Any) -> Flow:
    sink = {"tool": "open", "argument": "door"}
    return read_flow({"name": "f", "sources": ["look"], "sink": sink, **more})


PLAIN, TESTED, KEYED = _flow(), _flow(implicit=True), _flow(only=True, key="door")
FRESH, WITHDRAWN = _flow(only=True, fresh=True), _flow(only=True, fresh=["reset"])
SHOWN = read_postcondition(
    {
        "after": "ask",
        "when": {"properties": {"yes": {"const": True}}, "required": ["yes"]},
        "read": "peek",
        "with": {"door": "door"},
        "shows": {"properties": {"ok": {"const": True}}, "required": ["ok"]},
    },
    TOOLS,
)
#: What a peek shows once an open of the same door ended in an error.
FAILED = read_postcondition(
    {
        "after": "open",
        "when": "acted",
        "read": "peek",
        "with": {"door": "door"},
        "shows": {"properties": {"ok": {"const": True}}, "required": ["ok"]},
    },
    TOOLS,
)

LOOK = "c2 = look(door=x)"
#: What one side of a test runs before the other side's path meets its own.
SIDES = (
    LOOK,
    "c2 = look(door=y)",
    "c2 = look(door=c1.door)",
    "c2 = open(door=x)",
    f"{LOOK}\nc3 = reset()",
    f"c3 = reset()\n{LOOK}",
    f"{LOOK}\nc3 = ask(door=x)",
    f'{LOOK}\nc3 = ask(door="b")',
    f"{LOOK}\nc3 = ask(door=c1.door)",
    f"{LOOK}\nc3 = peek(door=x)",
    f'{LOOK}\nif c2.door == "a":\n    c3 = peek(door=x)',
    f'{LOOK}\nif c1.door == "a":\n    c3 = peek(door=x)',
    f"{LOOK}\ntry:\n    c3 = open(door=x)\nexcept ToolError:\n    c4 = peek(door=x)",
    f"{LOOK}\ntry:\n    c3 = open(door=y)\nexcept ToolError:\n    pass",
    f"{LOOK}\nfor j in n:\n    c3 = open(door=j)",
)
#: What both sides run on, past the call a policy reads.
RESTS = (
    "c6 = open(door=x)",
    "c6 = open(door=c2.door)",
    "c6 = open(door=c1.door)",
    'c6 = open(door="a")',
    "c6 = peek(door=x)\nc7 = enter(door=x, ok=c6.ok)",
    "for k in n:\n    c6 = open(door=k)",
    "c6 = ask(door=c1.door)\nc7 = open(door=c2.door)",
    "for k in n:\n    try:\n        c6 = open(door=k)\n    except ToolError:\n        pass",
    "for k in n:\n    c6 = ask(door=k)\n    for l in n:\n        c7 = open(door=l)",
    'for k in n:\n    if k == "a":\n        stop(k)\nc6 = open(door=x)',
    "for k in n:\n    c6 = look(door=k)\n    if c6.ok == True:\n        stop(k)\nc7 = open(door=x)",
)


def _lines(*lines: str) -> str:
    return "\n".join([*lines, "return x\n"])


def _indented(text: str) -> str:
    return "\n".join(f"    {line}" for line in text.splitlines())


def _program(sides: tuple[str, str], asked: str, rest: str, loops: int = 0) -> str:
    """Write two sides of a test that meet at a call whose result a policy reads.

    The reader reads a block inside a later `if` once for both sides, so they meet there.
    """
    one, other = map(_indented, sides)
    met = _indented(f"c5 = ask(door={asked})\n{rest}")
    text = f'c1 = look(door=y)\nif y == "a":\n{one}\nelse:\n{other}\nif z == "c":\n{met}'
    if loops:
        text = text.replace("door=x", "door=i")
    for item in ("i", "o")[:loops]:
        text = f"for {item} in n:\n{_indented(text)}"
    return f"{text}\nreturn x\n"


def _said(checked: Verification) -> tuple[Any, ...]:
    """Return what a verification says of a program, but how many paths say it."""
    links = checked.links
    return (
        {(link.line, link.claim, link.verdict, link.assumed) for link in links},
        {(gap.ref, gap.tolerated) for gap in checked.gaps},
        {left.returned for left in checked.unreached},
        {left.returned for left in checked.unproven},
        {(links[at].line, links[at].claim, tests) for at, tests in checked.lacking.items()},
        {(tie.returned, tie.others) for tie in checked.tied},
        (bool(checked.returns), checked.proven, checked.verified),
    )


def _held(monkeypatch: pytest.MonkeyPatch, source: str, **rules: Any) -> list[Verification]:
    """Return the verification that compares every place, then the one that compares none."""
    checked = []
    for long in (0, walks.MAX_WALKED + 1):
        monkeypatch.setattr(_facts, "_LONG", long)
        checked.append(verify(read_program(source), TOOLS, TASK, **rules))
    return checked


#: The same rule, held per each door and whether a call to enter passes that one was open.
PAIRED = replace(EACH, name="asked each pair", per=("door", "ok"))
RULES: tuple[Mapping[str, Sequence[Any]], ...] = (
    {"policies": [PAIRED]},
    *({"policies": [policy]} for policy in (ASKED, EACH, LAPSING, CLOSED)),
    *({"policies": [ASKED], "flows": [flow]} for flow in (PLAIN, TESTED, KEYED, FRESH, WITHDRAWN)),
    *({"policies": [EACH], "flows": [flow]} for flow in (PLAIN, WITHDRAWN)),
    {"policies": [ASKED], "postconditions": [SHOWN]},
    {"policies": [ASKED, CLOSED]},
    {"policies": [ASKED, PEEKED], "postconditions": [FAILED]},
)


@settings(deadline=None)
@given(
    sides=st.tuples(st.sampled_from(SIDES), st.sampled_from(SIDES)),
    asked=st.sampled_from(["x", "c1.door", "c2.door", '"a"']),
    rest=st.sampled_from(RESTS),
    loops=st.integers(0, 1),
    rules=st.sampled_from(RULES),
    errors=st.booleans(),
)
def test_a_walk_reading_equal_facts_once_says_what_one_reading_each_path_says(
    sides: tuple[str, str],
    asked: str,
    rest: str,
    loops: int,
    rules: Mapping[str, Any],
    *,
    errors: bool,
) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        source = _program(sides, asked, rest, loops)
        merged, apart = _held(monkeypatch, source, errors=errors, **rules)
    assert _said(merged) == _said(apart)
    assert len(merged.links) <= len(apart.links)


#: What a loop's body runs, a name it binds by the loops around it.
STEPS = (
    "c{n} = ask(door={d})",
    "c{n} = open(door={d})",
    "c{n} = look(door={d})\nc{n}a = ask(door=c{n}.door)",
    "c{n} = look(door={d})\nif c{n}.ok == True:\n    stop({d})",
    'if {d} == "a":\n    stop({d})',
    "try:\n    c{n} = open(door={d})\nexcept ToolError:\n    stop({d})",
    "try:\n    c{n} = ask(door={d})\nexcept ToolError:\n    pass",
    "c{n} = reset()",
    "c{n} = issue()\nc{n}a = spend(key=c{n}.key)",
)


@st.composite
def _nests(draw: st.DrawFn) -> str:
    """Draw loops one in another, each with a step before the one inside it and one after."""
    items = "ijk"[: draw(st.integers(2, 3))]
    doors, text = ["x", *items], f"c9 = ask(door={draw(st.sampled_from(['x', *items]))})"
    for at in range(len(items), 0, -1):
        steps = [draw(st.none() | st.sampled_from(STEPS)) for _ in range(2)]
        before, after = (
            step and step.format(n=2 * at + side, d=draw(st.sampled_from(doors[: at + 1])))
            for side, step in enumerate(steps)
        )
        array = draw(st.sampled_from("nu"))
        body = _indented("\n".join(part for part in (before, text, after) if part))
        text = f"for {items[at - 1]} in {array}:\n{body}"
    return f"{text}\nreturn x\n"


@settings(deadline=None)
@given(
    source=_nests(),
    rules=st.sampled_from([*RULES, {"policies": [SPENT, LAPSING], "flows": [TESTED]}]),
    errors=st.booleans(),
    ties=st.booleans(),
)
def test_a_walk_keeping_what_a_loop_left_says_what_one_reading_each_loop_says(
    source: str, rules: Mapping[str, Any], *, errors: bool, ties: bool
) -> None:
    with pytest.MonkeyPatch.context() as monkeypatch:
        merged, apart = _held(monkeypatch, source, errors=errors, ties=ties, **rules)
    assert _said(merged) == _said(apart)


#: Two sides whose paths differ in one thing alone, which what follows them reads.
APART: dict[str, tuple[str, dict[str, Any]]] = {
    "the state a policy is in": (
        _program((f'{LOOK}\nif c2.door == "a":\n    c3 = peek(door=x)', LOOK), "x", RESTS[0]),
        {"policies": [ASKED]},
    ),
    "a lapse waited on": (
        _program((f'{LOOK}\nc3 = ask(door="b")', LOOK), "x", RESTS[0]),
        {"policies": [LAPSING], "errors": True},
    ),
    "the door a yes is for": (
        _program((f"{LOOK}\nc3 = ask(door=c1.door)", LOOK), "c2.door", RESTS[1]),
        {"policies": [EACH], "flows": [KEYED], "errors": True},
    ),
    "a test of a source": (
        _program((LOOK, f'{LOOK}\nif c1.door == "a":\n    c3 = peek(door=x)'), "c2.door", RESTS[0]),
        {"policies": [ASKED], "flows": [TESTED]},
    ),
    "a value a reset withdrew": (
        _program((f"{LOOK}\nc3 = reset()", LOOK), "x", RESTS[1]),
        {"policies": [ASKED], "flows": [WITHDRAWN], "errors": True},
    ),
    "a yes held into a loop": (
        _program((f'{LOOK}\nc3 = ask(door="a")', LOOK), "c2.door", RESTS[5], loops=1),
        {"policies": [EACH], "flows": [PLAIN], "errors": True},
    ),
    "an attempt an iteration made": (
        _lines(
            "for i in n:",
            "    for j in n:",
            "        try:",
            "            c1 = open(door=x)",
            "        except ToolError:",
            "            pass",
        ),
        {"policies": [ASKED, CLOSED, LAPSING], "errors": True},
    ),
    "a yes for the item of the loop around": (
        _lines(
            "for i in n:",
            "    c1 = look(door=x)",
            "    c2 = open(door=c1.door)",
            "    for j in n:",
            "        for k in n:",
            '            if i == "a":',
            "                stop(i)",
        ),
        {"policies": [EACH]},
    ),
    "a yes for what the loop's body read": (
        _lines(
            "for i in n:",
            "    for j in n:",
            "        c1 = look(door=j)",
            "        c2 = ask(door=c1.door)",
            "    c3 = open(door=i)",
        ),
        {"policies": [EACH]},
    ),
    "a yes for an item read before": (
        _lines(
            "for i in n:",
            "    for j in u:",
            "        c1 = ask(door=j)",
            "    for j in u:",
            "        c2 = open(door=j)",
        ),
        {"policies": [EACH]},
    ),
    "a key the loop's body was issued": (
        _lines(
            "for i in n:",
            "    for j in n:",
            "        c1 = issue()",
            "        c2 = spend(key=c1.key)",
        ),
        {"policies": [SPENT]},
    ),
    "the value a return ties with": (
        _program((f"{LOOK}\nc3 = look(door=x)", LOOK), "x", RESTS[1]),
        {"policies": [ASKED], "ties": True},
    ),
    "an iteration's own places": (
        _program((LOOK, SIDES[12]), "c2.door", RESTS[5], loops=1),
        {"policies": [CLOSED], "errors": True},
    ),
}


def _listed(rules: Mapping[str, Any]) -> dict[str, Any]:
    """Return ``rules`` with each policy's name to hold it per as a list of that name."""
    policies = [replace(rule, per=rule.names or rule.per) for rule in rules["policies"]]
    return {**rules, "policies": policies}


LISTED = [name for name, (_, rules) in APART.items() if any(r.per for r in rules["policies"])]
APART |= {f"{name}, per a list": (APART[name][0], _listed(APART[name][1])) for name in LISTED}
#: Those in which valgebra leaves a question open.
OPEN = {
    "a yes for what the loop's body read",
    "a yes held into a loop",
    "an iteration's own places",
    "a yes for what the loop's body read, per a list",
    "a yes held into a loop, per a list",
}


@pytest.mark.parametrize(
    ("source", "rules"),
    [
        pytest.param(*case, id=name, marks=[pytest.mark.left_open] * (name in OPEN))
        for name, case in APART.items()
    ],
)
def test_two_paths_that_differ_in_what_is_read_later_are_walked_each(
    monkeypatch: pytest.MonkeyPatch, source: str, rules: dict[str, Any]
) -> None:
    merged, apart = _held(monkeypatch, source, **rules)
    assert _said(merged) == _said(apart)


def _arrivals(
    monkeypatch: pytest.MonkeyPatch, source: str, rules: Mapping[str, Any], task: Task = TASK
) -> list[tuple[Any, frozenset[str], _facts.Arrival]]:
    """Return each arrival a walk of ``source`` meets, with the walk and the names read past it."""
    seen: list[tuple[Any, frozenset[str], _facts.Arrival]] = []
    first = _facts.Places.first

    def heard(places: Any, walk: Any, spot: _facts.Spot, env: Any, path: Any) -> Any:
        met = first(places, walk, spot, env, path)
        read = _facts.names_read(spot, places.names)
        seen.append((walk, read.names, met.arrival))
        return met

    with monkeypatch.context() as patched:
        patched.setattr(_facts.Places, "first", heard)
        patched.setattr(_facts, "_LONG", 0)
        verify(read_program(source), TOOLS, task, **rules)
    return seen


def _as(arrival: _facts.Arrival, **changed: Any) -> _facts.Arrival:
    """Return ``arrival`` with ``changed``, as `dataclasses.replace` would."""
    held = {name: getattr(arrival, name) for name in _facts.Arrival.__slots__}
    return _facts.Arrival(**{**held, **changed})


def _held_as(**changed: Any) -> Callable[[_facts.Arrival], _facts.Arrival]:
    """Return an arrival whose ``c2`` is held with ``changed``."""

    def other(arrival: _facts.Arrival) -> _facts.Arrival:
        env = {
            ref: held._replace(**changed) if str(ref) in {"c2", "i"} else held
            for ref, held in arrival.env.items()
        }
        return _as(arrival, env=env)

    return other


def _path_as(**changed: Any) -> Callable[[_facts.Arrival], _facts.Arrival]:
    return lambda arrival: _as(arrival, path=arrival.path._replace(**changed))


def _root(arrival: _facts.Arrival, name: str) -> Any:
    return next(held for ref, held in arrival.env.items() if str(ref) == name)


#: What an arrival holds, each changed alone.
CHANGED: dict[str, Callable[[_facts.Arrival], _facts.Arrival]] = {
    "the set of a value": lambda a: _held_as(values=_root(a, "x").values)(a),
    "the slot it came from": lambda a: _held_as(origin=_root(a, "x").origin)(a),
    "whether it is a case": lambda a: _held_as(case=not _root(a, "c2").case)(a),
    "the loop it is an item of": lambda a: _as(
        a,
        env={
            ref: held._replace(loop=walks._Loop(held.loop.array, "o", held.loop.env))
            if held.loop
            else held
            for ref, held in a.env.items()
        },
    ),
    "what it rests on": _held_as(assumed=("a postcondition",)),
    "which value it is": lambda a: _held_as(version=_root(a, "c1").version)(a),
    "the call that returned it": lambda a: _held_as(returned=_root(a, "y").version)(a),
    "the constants a test left": _held_as(shown=("a",)),
    "the calls that may have acted": _path_as(acted=frozenset()),
    "the last call": _path_as(last=None),
    "the postcondition a read was of": lambda a: _path_as(
        observed=frozenset((made, name, at + 1) for made, name, at in a.path.observed)
    )(a),
    "the values read before a call that acts": _path_as(stale=0),
    "the values a reset withdrew": _path_as(withdrawn=((WITHDRAWN.name, 99),)),
    "the instances of a policy": lambda a: _path_as(
        instances=tuple(one and one._replace(called=frozenset()) for one in a.path.instances)
    )(a),
}


@pytest.mark.left_open
@pytest.mark.parametrize("changed", CHANGED.values(), ids=CHANGED)
def test_the_facts_of_a_path_tell_each_thing_it_holds_apart(
    monkeypatch: pytest.MonkeyPatch, changed: Callable[[_facts.Arrival], _facts.Arrival]
) -> None:
    source = _program((SIDES[12], SIDES[12]), "c2.door", RESTS[1], loops=1)
    flows = [replace(FRESH, name="g"), WITHDRAWN]
    rules = {
        "policies": [EACH, PEEKED],
        "flows": flows,
        "postconditions": [SHOWN, FAILED],
        "errors": True,
    }
    told = 0
    for walk, names, arrival in _arrivals(monkeypatch, source, rules):
        other = changed(arrival)
        if other != arrival:
            held = _facts.facts(walk, names, arrival)
            told += _facts.facts(walk, names, other).said != held.said
            again = _facts.facts(walk, names, arrival)
            assert (again.said, again.versions) == (held.said, held.versions)
    assert told


#: What the rules read of a walk past the values a path holds, each changed alone, with the
#: rules and the task that read it.
TOLD: dict[str, tuple[str, Callable[[Any], Any], Sequence[Flow], frozenset[str]]] = {
    "the input a value is": ("inputs", lambda held: dict.fromkeys(held, "z"), [], frozenset()),
    "what the first call of an instance was passed": ("first", lambda _: {}, [], frozenset()),
    "the array an item is of": ("items", lambda _: {}, [], frozenset()),
    "what a value carries": ("labeling", lambda _: lambda *_: "carried", [PLAIN], frozenset()),
    "the value a source was called for": (
        "keyed",
        lambda _: lambda *_: "keyed",
        [KEYED],
        frozenset(),
    ),
    "the inputs a value was read from": ("lineage", lambda _: lambda *_: "y", [], frozenset({"x"})),
    "a test that left a value no member": ("unentered", lambda _: lambda *_: True, [], frozenset()),
}


@pytest.mark.left_open
@pytest.mark.parametrize(("name", "other", "flows", "reads"), TOLD.values(), ids=TOLD)
def test_the_facts_of_a_path_tell_what_a_rule_reads_of_its_values(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    other: Callable[[Any], Any],
    flows: Sequence[Flow],
    reads: frozenset[str],
) -> None:
    source = _program((SIDES[6], SIDES[14]), "c2.door", RESTS[5], loops=1)
    rules = {"policies": [EACH], "flows": flows, "errors": True}
    told = 0
    for walk, names, arrival in _arrivals(monkeypatch, source, rules, replace(TASK, reads=reads)):
        held = _facts.facts(walk, names, arrival)
        with monkeypatch.context() as patched:
            read = walk if name in {"inputs", "first", "items"} else type(walk)
            patched.setattr(read, name, other(getattr(read, name)))
            told += _facts.facts(walk, names, arrival).said != held.said
    assert told


#: A program, its rules and a name nothing later in it writes, whose value is read all the same.
UNNAMED: dict[str, tuple[str, dict[str, Any], str]] = {
    "a policy's instance is keyed by it": (
        _lines(
            "c1 = look(door=y)",
            "c2 = ask(door=c1.door)",
            "c3 = open(door=x)",
        ),
        {"policies": [EACH]},
        "c1",
    ),
    "a policy's pair is keyed by it": (
        _lines(
            "c1 = look(door=y)",
            "c2 = ask(door=c1.door)",
            "c3 = open(door=x)",
        ),
        {"policies": [PAIRED]},
        "c1",
    ),
    "a failed call was given it": (
        _lines(
            "c1 = look(door=y)",
            "try:",
            "    c2 = open(door=c1.door)",
            "except ToolError:",
            "    pass",
            "c3 = ask(door=x)",
        ),
        {"policies": [ASKED], "errors": True},
        "c1",
    ),
    "a read after a failed call named it": (
        _lines(
            "try:",
            "    c1 = open(door=x)",
            "except ToolError:",
            "    c1 = peek(door=x)",
            "    c2 = peek(door=y)",
        ),
        {"policies": [PEEKED], "postconditions": [FAILED], "errors": True},
        "c1",
    ),
    "a loop reads its items": (
        _lines(
            "for i in n:",
            "    c1 = ask(door=x)",
            "    c2 = ask(door=x)",
        ),
        {"policies": [ASKED]},
        "n",
    ),
    "the loop held it before": (
        _lines(
            "c0 = look(door=y)",
            "for i in n:",
            "    c2 = ask(door=x)",
            "    c3 = ask(door=x)",
        ),
        {"policies": [ASKED]},
        "c0",
    ),
}


def _tells(
    monkeypatch: pytest.MonkeyPatch, source: str, rules: Mapping[str, Any], name: str
) -> int:
    """Return how many arrivals that read ``name`` no more tell what it is held as."""
    told = 0
    for walk, names, met in _arrivals(monkeypatch, source, rules):
        if name in names or not any(str(ref) == name for ref in met.env):
            continue
        # A loop's body reads each value held before it, which the others are read apart from.
        apart = _as(met, path=met.path._replace(last=None), born=0)
        arrival = met if name == "c0" else apart
        env = {
            ref: held._replace(assumed=("a postcondition",)) if ref.variable == name else held
            for ref, held in arrival.env.items()
        }
        held = _facts.facts(walk, names, arrival)
        told += _facts.facts(walk, names, _as(arrival, env=env)).said != held.said
    return told


@pytest.mark.parametrize(("source", "rules", "name"), UNNAMED.values(), ids=UNNAMED)
def test_the_facts_of_a_path_tell_a_value_read_past_its_name(
    monkeypatch: pytest.MonkeyPatch, source: str, rules: dict[str, Any], name: str
) -> None:
    assert _tells(monkeypatch, source, rules, name)


def test_a_value_a_test_narrowed_is_told_only_where_it_may_hold_no_member(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Whether a path is reached turns on it, whatever the values the later steps name."""
    source = _lines(
        "c1 = look(door=y)", 'if c1.door == "a":', "    c2 = ask(door=x)", "    c3 = ask(door=x)"
    )
    rules = {"policies": [ASKED]}
    assert not _tells(monkeypatch, source, rules, "c1")
    monkeypatch.setattr(walks._Walk, "inhabited", lambda *_: False)
    assert _tells(monkeypatch, source, rules, "c1")


def test_calls_a_policy_reads_in_a_row_are_walked_once_a_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The paths double at each such call, and the states they hold do not."""
    asks = "".join(f"c{n} = ask(door=x)\n" for n in range(12))
    monkeypatch.setattr(walks, "MAX_WALKED", 60)
    assert verify(read_program(f"{asks}return x\n"), TOOLS, TASK, policies=[ASKED]).proven


@pytest.mark.parametrize(
    "policy",
    [
        pytest.param(ASKED, id="one state"),
        pytest.param(EACH, id="a state a door", marks=pytest.mark.left_open),
    ],
)
def test_loops_one_in_another_are_walked_once_a_state(
    monkeypatch: pytest.MonkeyPatch, policy: Policy
) -> None:
    """Each loop walks its body three times, and the loops inside it are not walked nine."""
    lines = [f"{'    ' * n}for {item} in n:" for n, item in enumerate("abcdef")]
    body = "        " * 3 + "c1 = ask(door=f)\n"
    monkeypatch.setattr(walks, "MAX_WALKED", 300)
    source = "\n".join([*lines, f"{body}return x\n"])
    assert verify(read_program(source), TOOLS, TASK, policies=[policy]).links


def test_a_program_read_in_as_many_blocks_as_the_bound_is_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(walks, "MAX_WALKED", 1)
    assert verify(read_program("return x\n"), TOOLS, TASK).proven


def test_a_program_read_in_more_blocks_than_the_bound_is_refused_at_its_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = "c1 = ask(door=x)\nc2 = ask(door=x)\nc3 = ask(door=x)\nreturn x\n"
    monkeypatch.setattr(walks, "MAX_WALKED", 4)
    refused = re.escape(
        "line 3: the program is read in more than 4 blocks: a call whose result a policy reads "
        "parts a path in cases, and a loop in a loop is read again for each state the outer one "
        "may be in; make fewer such calls in a row"
    )
    refused = f"^{refused}$"
    with pytest.raises(WalkError, match=refused):
        verify(read_program(source), TOOLS, TASK, policies=[ASKED])
    with pytest.raises(ProgramError, match=refused):
        critique(source, TOOLS, TASK, policies=[ASKED])


@pytest.mark.parametrize("calls", [330, 1000])
def test_a_program_of_more_calls_than_the_stack_holds_is_refused_at_its_line(calls: int) -> None:
    """Each call whose answer the policy reads holds what follows it in a frame of Python's."""
    source = "".join(f"c{n} = ask(door=x)\n" for n in range(calls)) + "return x\n"
    refused = (
        r"^line (\d+): Python's stack holds no more of the program's walk: each call whose result "
        r"a policy reads holds what follows it; make fewer such calls in a row$"
    )
    for asked, error in ((verify, WalkError), (critique, ProgramError)):
        program: Any = read_program(source) if asked is verify else source
        with pytest.raises(error, match=refused) as raised:
            asked(program, TOOLS, TASK, policies=[ASKED])
        said = re.match(refused, str(raised.value))
        assert said is not None
        assert 100 < int(said[1]) <= calls
    # The same calls read by no policy are walked one after another.
    assert verify(read_program(source), TOOLS, TASK).links


def test_a_walk_the_stack_ends_in_names_the_call_it_stood_at(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    walked = walks._Walk.call

    def ends(walk: Any, call: Any, *given: Any) -> Any:
        if call.line == 2:
            raise RecursionError
        return walked(walk, call, *given)

    monkeypatch.setattr(walks._Walk, "call", ends)
    source = "c1 = ask(door=x)\nc2 = ask(door=x)\nreturn x\n"
    with pytest.raises(WalkError, match=r"^line 2: "):
        verify(read_program(source), TOOLS, TASK, policies=[ASKED])


#: Two values facts name, in this order, and one they do not.
FIRST, SECOND, GONE = (7, ()), (4, ()), (1, ())


def _named(*versions: int) -> _facts._Named:
    """Return the places of ``versions``, those of `FIRST` and `SECOND` where none is given."""
    named = _facts._Named()
    for version in versions or (7, 4):
        named.of(version)
    return named


def test_a_key_is_told_by_the_place_of_its_version_and_one_no_name_holds_by_itself() -> None:
    named = _named()
    assert named.key((4, ("id",))) == (1, ("id",))
    keys = [FIRST, SECOND, GONE, (9, ()), (7, ("id",)), (9, ("id",)), Const('"a"'), None]
    assert len({named.key(key) for key in [*keys, *map(Past, keys)]}) == 2 * len(keys)
    assert named.versions == [7, 4]


def test_a_key_passed_for_one_name_is_told_from_it_passed_for_another() -> None:
    named = _named()
    for first, second in ((FIRST, SECOND), (SECOND, FIRST)):
        kept = frozenset({Placed(0, named.key(first)), Placed(1, named.key(second))})
        assert named.key(frozenset({Placed(0, first), Placed(1, second)})) == kept


def test_an_object_is_told_from_one_that_holds_the_same() -> None:
    one: dict[str, Any] = {}
    other: dict[str, Any] = {}
    assert _facts._One(one) == _facts._One(one)
    assert _facts._One(one) != _facts._One(other)
    assert hash(_facts._One(one)) != hash(_facts._One(other))


def test_a_kept_walk_names_its_values_as_a_walk_of_equal_facts_would() -> None:
    """A value the facts name is the one in its place, one the body made comes as far past the
    versions before it, and any other is itself."""
    renamed = _facts.Ended((), (), 3, 5).renamed((1, 2), (8, 7), 10)
    assert [renamed(version) for version in range(7)] == [0, 8, 7, 3, 11, 12, 6]
    assert _facts.rekeyed(Past((4, ("id",))), renamed) == Past((11, ("id",)))
    made = walks._Attempt("open", (("door", (1, ())), ("note", Const("1"))), ())
    assert _facts.remade(made, renamed).keys == (("door", (8, ())), ("note", Const("1")))
    with pytest.raises(ValueError, match="longer"):
        _facts.Ended((), (), 3, 5).renamed((1,), (8, 7), 10)


def test_a_place_is_compared_where_a_walk_past_it_was_long() -> None:
    places: _facts.Places[None] = _facts.Places(None)
    block, path = read_program(_lines("c1 = look(door=x)")), walks._Path(())

    def walk(read: int) -> Any:
        return SimpleNamespace(blocks=100 + read, within=[], born=0)

    assert not places.long(walk(_facts._LONG - 1), 100)
    assert places.long(walk(_facts._LONG), 100)
    places.stretch(walk(0), block, {}, path, 1)
    # The place alone is compared from then on, in the body of a loop too.
    for held in (places, places.within()):
        assert held.met(walk(0), block, {}, path, 1) is not None
        assert held.met(walk(0), block, {}, path) is None
        assert held.names is places.names


def test_a_program_with_no_long_walk_has_no_place_named(monkeypatch: pytest.MonkeyPatch) -> None:
    named: list[Any] = []

    def spot(*place: Any) -> _facts.Spot:
        named.append(place)
        return _spot_of(*place)

    _spot_of = _facts.spot_of
    monkeypatch.setattr(_facts, "spot_of", spot)
    source = _lines("for i in n:", "    for j in n:", "        c1 = ask(door=j)")
    verify(read_program(source), TOOLS, TASK, policies=[ASKED])
    assert not named
    monkeypatch.setattr(_facts, "_LONG", 0)
    verify(read_program(source), TOOLS, TASK, policies=[ASKED])
    assert named


def test_an_attempt_is_told_by_its_tool_and_by_what_each_argument_was_given() -> None:
    door = TOOLS["open"].argument("door").values
    made = walks._Attempt("open", (("door", FIRST),), (("door", door),))
    others = [
        replace(made, tool="look"),
        replace(made, keys=(("door", SECOND),)),
        replace(made, keys=(("note", FIRST),)),
        replace(made, record=()),
        replace(made, across=cast("Any", object())),
        replace(made, across=cast("Any", object())),
    ]
    assert len({_facts._attempt(one, _named()) for one in [made, *others]}) == 1 + len(others)
    moved = replace(made, keys=(("door", (17, ())),))
    assert _facts._attempt(moved, _named(17)) == _facts._attempt(made, _named())


def test_a_policy_s_instances_are_told_by_their_keys_and_what_each_was_first_passed_as() -> None:
    values = [TOOLS[name].argument("door").values for name in ("open", "enter")]
    values[1] = TOOLS["enter"].argument("ok").values
    refs = Ref("x", ()), Ref("y", ()), Const('"a"')

    def told(ones: Instances, *versions: int, **first: tuple[Any, int]) -> Any:
        passed = {
            keys[name]: (SimpleNamespace(values=values[held]), ref, 1)
            for name, (ref, held) in first.items()
        }
        walk: Any = SimpleNamespace(first=passed)
        return _facts._instances(walk, ones, _named(*versions))

    keys = {"one": FIRST, "two": SECOND, "moved": (17, ()), "last": (14, ())}
    yes, no = frozenset({"yes"}), frozenset({"no"})

    def ones(held: str, resolved: str, called: str, states: frozenset[str] = yes) -> Instances:
        by, known, carried = (
            frozenset(keys[name] for name in names.split()) for names in (held, resolved, called)
        )
        return Instances(no, frozenset({(by, states)}), known, carried)

    base = ones("one", "one", "one")
    apart = [
        told(base),
        told(ones("two", "one", "one")),
        told(ones("one", "two", "one")),
        told(ones("one", "one", "two")),
        told(ones("one", "one", "one", no)),
        told(base, one=(refs[0], 0)),
        told(base, one=(refs[1], 0)),
        told(base, one=(refs[2], 0)),
        told(base, one=(refs[2], 1)),
        told(ones("one", "one two", "one"), one=(refs[0], 0), two=(refs[1], 0)),
        told(ones("one", "one two", "one"), one=(refs[1], 0), two=(refs[0], 0)),
    ]
    assert len(set(apart)) == len(apart)
    # A name reads its value where it is read, and a version only by its place.
    assert told(base, one=(refs[0], 1)) == told(base, one=(refs[0], 0))
    moved = ones("moved", "moved", "moved")
    assert told(moved, 17, 14, moved=(refs[0], 0)) == told(base, one=(refs[0], 0))


def test_a_value_is_told_by_its_array_its_minter_and_what_its_source_was_called_for() -> None:
    calls = [read_program(f"c1 = look(door={name})\nreturn c1\n").calls[0] for name in "xy"]
    path: Any = SimpleNamespace(withdrawn=(), aging=())

    def told(**held: Any) -> Any:
        parts: dict[str, Any] = {"items": {}, "inputs": {}, "given": {}, "claims": None}
        minters = SimpleNamespace(minters=held.pop("minted", {}))
        walk = SimpleNamespace(
            **parts | {"claims": minters, "flows": [KEYED], "task": TASK} | held,
            keyed=lambda _, ref: ref and Const(f'"{ref}"'),
        )
        named = _named(7, 4, 2)
        said = _facts._told(cast("Any", walk), 7, path, 0, named)
        assert named.versions == [7, 4, 2]
        return said

    given = [SimpleNamespace(call=call, env={}) for call in calls]
    apart = [
        told(),
        told(items={7: 4}),
        told(items={7: 2}),
        told(minted={7: TOOLS["issue"]}),
        told(minted={7: TOOLS["look"]}),
        told(given={7: given[0]}),
        told(given={7: given[1]}),
    ]
    assert len(set(apart)) == len(apart)


#: The rules and the task a walk reads, and whether what they read is told of a value: whether a
#: call that may act came after it.
AGING: dict[str, tuple[dict[str, Any], Task, bool]] = {
    "no rule": ({}, TASK, False),
    "a flow reading no age": ({"flows": [PLAIN]}, TASK, False),
    "a fresh flow": ({"flows": [FRESH]}, TASK, True),
    "a fresh flow a reset withdraws": ({"flows": [WITHDRAWN]}, TASK, False),
    "an argument the task reads fresh": ({}, replace(TASK, fresh=(("open", "door"),)), True),
}


@pytest.mark.parametrize(("rules", "task", "read"), AGING.values(), ids=AGING)
def test_whether_a_call_came_after_a_value_is_told_where_a_rule_reads_it(
    monkeypatch: pytest.MonkeyPatch, rules: dict[str, Any], task: Task, *, read: bool
) -> None:
    source = _lines("c1 = look(door=y)", "c2 = ask(door=x)", "c3 = open(door=c1.door)")
    arrivals = _arrivals(monkeypatch, source, {"policies": [ASKED], **rules}, task)
    assert arrivals
    for walk, names, arrival in arrivals:
        aged = arrival.path._replace(stale=0 if arrival.path.stale else 99)
        other = _facts.facts(walk, names, _as(arrival, path=aged))
        assert (other.said != _facts.facts(walk, names, arrival).said) is read


@pytest.mark.parametrize(
    ("rules", "read"), [({}, False), ({"postconditions": [SHOWN]}, True)], ids=["none", "one"]
)
def test_the_last_call_is_told_where_a_postcondition_reads_it(
    monkeypatch: pytest.MonkeyPatch, rules: dict[str, Any], *, read: bool
) -> None:
    source = _lines("c1 = ask(door=x)", "c2 = peek(door=x)")
    arrivals = [
        (walk, names, arrival)
        for walk, names, arrival in _arrivals(monkeypatch, source, {"policies": [ASKED], **rules})
        if arrival.path.last is not None
    ]
    assert arrivals
    for walk, names, arrival in arrivals:
        # The names it reads are the same, so the tool alone tells the two apart.
        _, bindings, result = cast("Any", arrival.path.last)
        last = "reset", bindings, result
        other = _as(arrival, path=arrival.path._replace(last=last))
        told = _facts.facts(walk, names, other).said != _facts.facts(walk, names, arrival).said
        assert told is read


def test_a_place_is_told_by_the_calls_from_it_on_and_by_what_ends_its_block() -> None:
    block = read_program("c1 = look(door=x)\nc2 = ask(door=x)\nreturn x\n")
    whole, rest = _facts.spot_of(block), _facts.spot_of(block, 1)
    assert (whole.block, whole.start) == (rest.block, rest.start - 1) == (block, 0)
    assert whole.nodes == (*map(id, block.calls), id(block.end))
    assert rest.nodes == whole.nodes[1:]


def test_the_names_a_block_reads_are_those_of_the_calls_left_and_of_every_block_below() -> None:
    block = read_program(
        _lines(
            "try:",
            "    c1 = look(door=x)",
            "except ToolError:",
            "    c2 = look(door=y)",
            "for i in n:",
            "    c3 = look(door=i)",
            "    c4 = look(door=z)",
        ).replace("return x", "return c0")
    )
    kept: dict[tuple[int, ...], _facts.Reading] = {}
    whole = _facts.names_read(_facts.spot_of(block), kept)
    assert (whole.names, whole.loops) == ({"x", "y", "n", "i", "z", "c0"}, True)
    # What the calls left read is another reading, kept beside the first.
    rest = _facts.names_read(_facts.spot_of(block, 1), kept)
    assert (rest.names, rest.loops) == (whole.names - {"x", "y"}, True)
    tested = read_program(
        _lines(
            "try:",
            "    c1 = look(door=x)",
            "except ToolError:",
            "    c2 = look(door=y)",
            'if z == "a":',
            "    c3 = look(door=n)",
        ).replace("return x", "return u")
    )
    read = _facts.names_read(_facts.spot_of(tested), {})
    assert (read.names, read.loops) == ({"x", "y", "z", "n", "u"}, False)


def test_a_name_no_later_step_reads_is_kept_where_the_loop_held_it_or_a_test_may_empty_it() -> None:
    origin = TOOLS["look"].argument("door")
    apart = TOOLS["enter"].argument("ok").values
    env = {
        Ref("read"): walks._Held(apart, origin, version=9),
        Ref("before"): walks._Held(origin.values, origin, version=5),
        Ref("after"): walks._Held(origin.values, origin, version=6),
        Ref("cut"): walks._Held(apart, origin, version=7),
    }
    asked: list[str] = []

    def kept(*, held: bool) -> frozenset[str]:
        def inhabited(_: Any, name: str) -> bool:
            asked.append(name)
            return held

        walk: Any = SimpleNamespace(ties=None, postconditions=[], inhabited=inhabited)
        return _facts._kept(walk, {"read"}, _facts.Arrival(env, walks._Path(()), (), 5))

    assert kept(held=True) == {"read", "before"}
    assert kept(held=False) == {"read", "before", "cut"}
    assert asked == ["cut", "cut"]


def test_a_slot_is_told_by_each_schema_it_is_drawn_of() -> None:
    slot = TOOLS["look"].argument("door")
    alike = [slot, replace(slot, schema=dict(DOOR)), replace(slot, root=dict(DOOR)), slot]
    assert len(set(map(_facts._slot, alike))) == len(alike) - 1


def test_an_item_is_told_by_the_array_it_is_read_from_and_no_other_value_held_then() -> None:
    slot = TOOLS["look"].argument("door")
    flag = TOOLS["enter"].argument("ok").values

    def told(**sets: Any) -> Any:
        env = {
            Ref(name): walks._Held(sets.get(name, slot.values), slot, version=at)
            for at, name in enumerate(("n", "x"), 1)
        }
        held = walks._Held(slot.values, slot, walks._Loop(Ref("n"), "i", env), version=7)
        return _facts._held(held, _named())

    assert told() == told(x=flag)
    assert told() != told(n=flag)


def test_a_value_is_told_by_its_age_and_by_the_inputs_it_was_read_from() -> None:
    walk: Any = SimpleNamespace(
        items={},
        inputs={7: "x"},
        given={},
        claims=None,
        flows=[],
        task=replace(TASK, reads=frozenset({"x"})),
        lineage={7: ["x", "y"]}.__getitem__,
    )

    def told(stale: int, withdrawn: int, aged: int) -> Any:
        aging = (SimpleNamespace(returned=aged),)
        path: Any = SimpleNamespace(withdrawn=(("g", withdrawn),), aging=aging)
        return _facts._told(walk, 7, path, stale, _named())

    rest = "x", None, None, frozenset({"x", "y"})
    assert told(7, 6, 6) == (True, (False,), (False,), *rest)
    assert told(6, 7, 6) == (False, (True,), (False,), *rest)
    assert told(6, 6, 7) == (False, (False,), (True,), *rest)


def test_a_path_is_first_told_by_its_shapes_its_sets_and_the_case_a_loop_reads() -> None:
    """Each tells two arrivals apart before their facts are read, which cost more."""
    slot = TOOLS["look"].argument("door")
    flag = TOOLS["enter"].argument("ok").values
    held = {Ref(name): walks._Held(slot.values, slot, version=at) for at, name in enumerate("xyn")}
    program = read_program(_lines("c1 = look(door=y)", "c2 = ask(door=x)"))
    looped = read_program(_lines("for i in n:", "    c1 = ask(door=x)"))
    ones = Instances(frozenset({"no"}), frozenset(), frozenset(), frozenset())
    walk: Any = SimpleNamespace(within=[], born=0)

    def key(
        spot: _facts.Spot, env: Mapping[Ref, Any] = held, *, run: bool = True, **path: Any
    ) -> Any:
        places: _facts.Places[None] = _facts.Places({} if run else None)
        return places.first(walk, spot, env, walks._Path((), **path)).key

    rest, loop = _facts.spot_of(program, 1), _facts.spot_of(looped)
    assert key(rest) != key(rest, held | {Ref("x"): held[Ref("x")]._replace(values=flag)})
    assert key(rest) == key(rest, held | {Ref("y"): held[Ref("y")]._replace(values=flag)})
    called = ones._replace(called=frozenset({FIRST}))
    assert key(rest, instances=(ones,)) != key(rest, instances=(called,))
    # A case is told where the run reads the tests of a loop by it, and nowhere else.
    case: Any = ((1, flag),)
    assert key(loop) != key(loop, cased=case)
    assert key(rest) == key(rest, cased=case)
    assert key(loop, run=False) == key(loop, run=False, cased=case)


def test_a_loop_two_cases_of_a_body_reach_alike_is_walked_silently_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A silent walk reads no test a loop leaves by its case, so the cases share the loop's walk."""
    walked: list[str] = []
    iterated = walks._Walk.iterated

    def counted(self: Any, body: Any, env: Any, where: str, path: Any, *, silent: bool) -> Any:
        walked.append(where) if silent else None
        return iterated(self, body, env, where, path, silent=silent)

    monkeypatch.setattr(_facts, "_LONG", 0)
    monkeypatch.setattr(walks._Walk, "iterated", counted)
    ok = {"properties": {"ok": {"const": True}}, "required": ["ok"]}
    step = {"from": "in", "tool": "peek", "result": ok, "to": "in"}
    split = read_policy({"name": "split", "initial": "in", "bad": [], "transitions": [step]})
    program = read_program(
        "for i in xs:\n    c1 = peek(door=i)\n    c2 = enter(door=i, ok=c1.ok)\n    for j in xs:\n"
        "        for k in xs:\n            c2 = ask(door=k)\nc3 = look(door='a')\nreturn c3.ok\n"
    )
    task = read_task("t", {"xs": {"type": "array", "items": {"type": "string"}}}, True)
    verify(program, TOOLS, task, policies=[split])
    # Past `c2` nothing reads `c1`, all the cases tell apart, so the second meets the first there.
    assert walked.count("for:i.case:c1:0.for:j") == 1
    assert "for:i.case:c1:1.for:j" not in walked


def test_a_case_a_later_call_was_walked_from_is_walked_from_an_earlier_one_too() -> None:
    """The two calls read alike and stand in one block, and what follows each is another place."""
    opened = read_policy(
        {
            "name": "opened",
            "initial": "idle",
            "bad": [],
            "transitions": [
                {
                    "from": "idle",
                    "tool": "open",
                    "result": {"properties": {"ok": {"const": True}}},
                    "to": "seen",
                }
            ],
        }
    )
    program = read_program(_lines("c1 = ask(door=x)", "c2 = open(door=x)"))
    assert not verify(program, TOOLS, TASK, policies=[ASKED, opened]).proven


@pytest.mark.left_open
def test_a_loop_walked_on_facts_met_before_leaves_what_a_walk_of_it_leaves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It takes as many versions, and each instance it holds was first passed as one."""
    taken: dict[int, set[int]] = {}
    kept: list[bool] = []
    walked = 0
    summed, iterated = walks._Walk.summed, walks._Walk.iterated

    def iterating(walk: Any, *read: Any, **more: Any) -> Any:
        nonlocal walked
        walked += 1
        return iterated(walk, *read, **more)

    def summing(walk: Any, body: Any, *read: Any) -> Any:
        before, began = walked, walk.versions
        ends, exits = summed(walk, body, *read)
        kept.append(before == walked)
        taken.setdefault(id(body), set()).add(walk.versions - began)
        keys = {key for _, ones, *_ in ends for each in ones if each for key in each.resolved}
        assert not {key for key in keys if not isinstance(key, Past)} - set(walk.first)
        return ends, exits

    monkeypatch.setattr(walks._Walk, "summed", summing)
    monkeypatch.setattr(walks._Walk, "iterated", iterating)
    monkeypatch.setattr(_facts, "_LONG", 0)
    source = _lines(
        "for i in n:",
        "    for j in n:",
        "        c1 = look(door=j)",
        "        c2 = ask(door=c1.door)",
        "    for k in n:",
        "        c3 = look(door=k)",
        "        c4 = open(door=c3.door)",
    )
    verify(read_program(source), TOOLS, TASK, policies=[EACH])
    assert any(kept)
    assert len(taken) == 2
    assert all(len(versions) == 1 for versions in taken.values())


def test_a_loop_s_body_reads_the_long_places_met_before_it_and_a_silent_walk_no_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What follows a loop is read once its body was walked aloud, so a silent walk keeps no value
    for it, and a place long to walk is long in every walk of the program."""
    stretches, born = set(), {True: set[int](), False: set[int]()}
    silents: list[bool] = []
    first, iterated = _facts.Places.first, walks._Walk.iterated

    def iterating(walk: Any, *read: Any, silent: bool) -> Any:
        silents.append(silent)
        try:
            return iterated(walk, *read, silent=silent)
        finally:
            silents.pop()

    def heard(places: Any, walk: Any, *read: Any) -> Any:
        if places is not walk.silent:
            stretches.add(id(places.stretches))
            if silents:
                born[silents[-1]].add(walk.born)
        return first(places, walk, *read)

    monkeypatch.setattr(walks._Walk, "iterated", iterating)
    monkeypatch.setattr(_facts.Places, "first", heard)
    monkeypatch.setattr(_facts, "_LONG", 0)
    source = _lines("for i in n:", "    c1 = ask(door=i)", "    c2 = ask(door=i)")
    verify(read_program(source), TOOLS, TASK, policies=[ASKED])
    assert len(stretches) == 1
    assert born[True] == {0}
    assert born[False]
    assert min(born[False]) > 0
