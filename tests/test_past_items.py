"""A loop's item under a policy with ``per``: no past one where its array holds none twice."""

from __future__ import annotations

import itertools
from collections.abc import Iterator
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning._instances import Instances, Mint, Past, resolved
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import ProgramError, read_program
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.run import Run, run
from valgebra_planning.verify import verify

DOOR = {"type": "string"}
DOORS = {"type": "array", "items": DOOR}
KEYED = {
    "type": "array",
    "items": {"type": "object", "properties": {"door": DOOR}, "required": ["door"]},
    "uniqueItems": True,
}


def _tool(name: str) -> Any:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": {"door": DOOR}, "required": ["door"]},
            "outputSchema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
            },
        }
    )


TOOLS = {name: _tool(name) for name in ("open", "look", "ask")}
#: A door is opened once.
ONCE = read_policy(
    {
        "name": "a door opens once",
        "initial": "shut",
        "bad": ["violated"],
        "per": "door",
        "transitions": [
            {"from": "shut", "tool": "open", "to": "opened"},
            {"from": "opened", "tool": "open", "to": "violated"},
        ],
    }
)
#: One door is opened, whichever it is: a policy with no ``per``.
ONE = read_policy(
    {
        "name": "one door opens",
        "initial": "shut",
        "bad": ["violated"],
        "transitions": [
            {"from": "shut", "tool": "open", "to": "opened"},
            {"from": "opened", "tool": "open", "to": "violated"},
        ],
    }
)
INPUTS = {
    "x": DOOR,
    "each": {**DOORS, "uniqueItems": True},
    "any": DOORS,
    "one": {**DOORS, "maxItems": 1},
    "keyed": KEYED,
}
TASK = read_task("doors", INPUTS, True)
OPENED = "    c = open(door=r)\n"


def _verdicts(source: str, policy: Policy = ONCE) -> set[str]:
    checked = verify(read_program(source), TOOLS, TASK, policies=[policy])
    return {link.verdict for link in checked.links if link.claim.startswith("policy")}


def _runs(source: str, policy: Policy = ONCE) -> Iterator[Run]:
    """Yield the run of a program on inputs holding each shape an array may take."""
    program = read_program(source)
    tools = {name: lambda **_: {"ok": True} for name in TOOLS}
    each = ([], ["a"], ["a", "b"], ["b", "a"])
    worlds = itertools.product("ab", each, ([], ["a", "a"], ["b", "a"]), ([], ["a"], ["b"]))
    for x, unique, every, one in worlds:
        inputs = {"x": x, "each": unique, "any": every, "one": one, "keyed": [{"door": x}]}
        yield run(program, TOOLS, TASK, inputs, tools, policies=[policy])


def _breaks(source: str, policy: Policy = ONCE) -> bool:
    return any(ran.why is not None and ran.why.check == "policy" for ran in _runs(source, policy))


RIGHT = {
    "each item once": f"for r in each:\n{OPENED}return x\n",
    "each looked at first": f"for r in each:\n    d = look(door=r)\n{OPENED}return x\n",
    "some of the items": (
        'for r in each:\n    if r in ("a",):\n        d = look(door=r)\n'
        f"    else:\n    {OPENED}return x\n"
    ),
    "an array of one": f"for r in one:\n{OPENED}return x\n",
    "another value in an array of one": "for r in one:\n    c = open(door=x)\nreturn x\n",
    "leaving an array of one in the body": (
        'for r in one:\n    c = open(door=x)\n    if r in ("a",):\n        return x\nreturn x\n'
    ),
    "beside a door it is not": (
        'if x in ("a",):\n    c = open(door=x)\n    for r in each:\n'
        f'        if r in ("b", "c"):\n        {OPENED}return x\n'
    ),
    "past a loop that opens none": (
        f"for r in any:\n    d = look(door=r)\nfor r in each:\n{OPENED}return x\n"
    ),
}
WRONG = {
    "items that may be equal": f"for r in any:\n{OPENED}return x\n",
    "one item twice": f"for r in each:\n{OPENED}    d = open(door=r)\nreturn x\n",
    "the array twice": f"for r in each:\n{OPENED}for r in each:\n{OPENED}return x\n",
    "another array": f"for r in each:\n{OPENED}for s in one:\n    d = open(door=s)\nreturn x\n",
    "a door after it": f"for r in each:\n{OPENED}c = open(door=x)\nreturn x\n",
    "a door before it": f"c = open(door=x)\nfor r in each:\n{OPENED}return x\n",
    "the loop in a loop": f"for s in any:\n    for r in each:\n    {OPENED}return x\n",
    "a loop in the loop": (
        "for r in each:\n    for s in any:\n        c = open(door=r)\nreturn x\n"
    ),
    "another value": "for r in each:\n    c = open(door=x)\nreturn x\n",
}


@pytest.mark.parametrize("source", RIGHT.values(), ids=[*RIGHT])
def test_a_loop_over_items_that_differ_opens_each_once(source: str) -> None:
    assert not _breaks(source)
    assert _verdicts(source) == {"proven"}


@pytest.mark.parametrize("source", WRONG.values(), ids=[*WRONG])
def test_a_loop_that_may_open_a_door_twice_is_not_proven(source: str) -> None:
    assert _breaks(source)
    assert not _verdicts(source) <= {"proven"}


def test_a_field_of_items_that_differ_may_be_one_value() -> None:
    """Two records differ where some field of theirs does, so one door may be of two of them."""
    source = "for r in keyed:\n    c = open(door=r.door)\nreturn x\n"
    assert "undecided" in _verdicts(source)


def test_an_array_of_one_item_runs_no_second_iteration_under_any_policy() -> None:
    assert _verdicts(f"for r in one:\n{OPENED}return x\n", ONE) == {"proven"}
    assert _verdicts(f"for r in each:\n{OPENED}return x\n", ONE) != {"proven"}
    assert _verdicts(f"c = open(door=x)\nfor r in one:\n{OPENED}return x\n", ONE) != {"proven"}
    assert _verdicts(f"for r in one:\n{OPENED}c = open(door=x)\nreturn x\n", ONE) != {"proven"}


@st.composite
def _blocks(draw: st.DrawFn, names: tuple[str, ...], depth: int = 2) -> list[str]:
    """Draw the lines of a block: calls on the names it holds, tests of them, and loops."""
    lines: list[str] = []
    nested = ["if", "for", "for"] if depth else []
    for kind in draw(st.lists(st.sampled_from(["call", *nested]), min_size=1, max_size=2)):
        name = draw(st.sampled_from(names))
        if kind == "call":
            lines.append(f"c = {draw(st.sampled_from(['open', 'open', 'look']))}(door={name})")
        elif kind == "if":
            inner = draw(_blocks(names, depth - 1))
            lines += [f'if {name} in ("a",):', *(f"    {line}" for line in inner)]
        else:
            item = "rs"[depth - 1]
            inner = draw(_blocks((item, item, *names), depth - 1))
            array = draw(st.sampled_from(["each", "each", "any", "one"]))
            lines += [f"for {item} in {array}:", *(f"    {line}" for line in inner)]
    return lines


@settings(max_examples=300, deadline=None)
@given(drawn=_blocks(("x",)), policy=st.sampled_from([ONCE, ONCE, ONE]))
def test_a_drawn_program_of_loops_the_walk_proves_keeps_its_policy(
    drawn: list[str], policy: Policy
) -> None:
    source = "\n".join([*drawn, "return x"]) + "\n"
    try:
        proven = _verdicts(source, policy) == {"proven"}
    except ProgramError:
        return
    assert not (proven and _breaks(source, policy))


def _gone(key: object) -> bool:
    return key != "x"


class _Every:
    """Claims that name one mint for every key."""

    def mint(self, key: object) -> Mint:
        return Mint("find", (str(key),))


@pytest.mark.parametrize("rests", [frozenset(), None])
def test_an_item_past_is_named_and_every_other_key_of_the_iteration_forgotten(
    rests: frozenset[str] | None,
) -> None:
    opened, shut = frozenset({"opened"}), frozenset({"shut"})
    held = frozenset(
        {
            (frozenset({"r"}), opened),
            (frozenset({"x", "r"}), opened),
            (frozenset({"x", Past("r")}), shut),
            (frozenset({"c", Past("s")}), shut),
            (frozenset[Any]({"x"}), shut),
        }
    )
    ones = Instances(shut, held, frozenset({"x", "r", "c"}), rests=rests)
    past = ones.dropped(_gone, None, "r")
    assert past.held == {
        (frozenset({Past("r")}), opened),
        (frozenset({"x", Past("r")}), opened | shut),
        (frozenset[Any](), shut),
        (frozenset({"x"}), shut),
    }
    assert past.resolved == {"x"}
    # With no such item, each is what its claim names, where the instances read claims.
    named = {key for keys, _ in ones.dropped(_gone, _Every()).held for key in keys}
    assert not any(isinstance(key, Past) for key in named)
    assert (Mint("find", ("r",)) in named) is (rests is not None)


def test_a_key_holds_none_of_its_own_past_values_and_may_hold_another_s() -> None:
    opened, shut = frozenset({"opened"}), frozenset({"shut"})
    ones = Instances(shut, frozenset({(frozenset({Past("r")}), opened)}))

    def never(_one: object, _other: object) -> bool:
        return False

    assert {keys for keys, _ in resolved(ones, "r", never).held} == {
        frozenset({"r"}),
        frozenset({Past("r")}),
    }
    assert {keys for keys, _ in resolved(ones, "s", never).held} == {
        frozenset({"s"}),
        frozenset({Past("r")}),
        frozenset({Past("r"), "s"}),
    }
