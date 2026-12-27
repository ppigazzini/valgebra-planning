"""A policy with ``per`` reads two names apart by what the path in hand shows, and by no other."""

from __future__ import annotations

import itertools
from collections.abc import Iterator, Mapping
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import ProgramError, critique, read_program
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.run import Run, ToolError, run
from valgebra_planning.verify import verify

DOOR = {"enum": ["a", "b", "c"]}
BOOLEAN = {"type": "boolean"}


def _tool(
    name: str, takes: Mapping[str, Any], gives: Mapping[str, Any], **options: Any
) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
            "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
        },
        **options,
    )


TOOLS = {
    "open": _tool("open", {"door": DOOR}, {"ok": BOOLEAN}),
    "look": _tool("look", {"door": DOOR}, {"ok": BOOLEAN}),
    "find": _tool("find", {}, {"door": DOOR}),
}
#: A door is opened once: a second open of one door is refused.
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
TASK = read_task(
    "doors",
    {"x": DOOR, "y": {"enum": ["b", "c"]}, "n": {"type": "array", "items": BOOLEAN}},
    True,
)
#: Each way a test of one path reaches another on which the door is opened twice where `x` is `y`.
WAYS = {
    "the other side of the test": (
        'if x in ("a",):\n    c = open(door=x)\n    return c.ok\n'
        "d = open(door=x)\ne = open(door=y)\nreturn e.ok\n"
    ),
    "past a loop, the open before it": (
        'd = open(door=y)\nfor i in n:\n    if x in ("a",):\n        c = look(door=x)\n'
        "e = open(door=x)\nreturn e.ok\n"
    ),
    "past a loop, both opens after it": (
        'for i in n:\n    if x in ("a",):\n        c = look(door=x)\n'
        "d = open(door=y)\ne = open(door=x)\nreturn e.ok\n"
    ),
    "past a loop looking on both sides": (
        'd = open(door=y)\nfor i in n:\n    if x in ("a",):\n        c = look(door=x)\n'
        "    else:\n        g = look(door=x)\ne = open(door=x)\nreturn e.ok\n"
    ),
    "in the next iteration of the loop": (
        'd = open(door=y)\nfor i in n:\n    if x in ("a",):\n        c = look(door=x)\n'
        "    else:\n        e = open(door=x)\nreturn d.ok\n"
    ),
    "past an error a handler tests in": (
        "d = open(door=y)\ntry:\n    c = find()\nexcept ToolError:\n"
        '    if x in ("a",):\n        g = look(door=x)\ne = open(door=x)\nreturn e.ok\n'
    ),
    "past a name bound again on one side": (
        'c = find()\nif c.door in ("a",):\n    d = open(door=c.door)\n    c = find()\n'
        "    return d.ok\nd = open(door=c.door)\nc = find()\ne = open(door=y)\nreturn e.ok\n"
    ),
}


def _policed(source: str, contracts: Mapping[str, Contract] = TOOLS) -> dict[str, str]:
    checked = verify(read_program(source), contracts, TASK, policies=[ONCE])
    return {link.where: link.verdict for link in checked.links if link.claim.startswith("policy")}


def _runs(source: str) -> Iterator[Run]:
    """Yield the run of a program on every input, every door found and each tool failing or not."""
    program = read_program(source)
    for x, y, one, two in itertools.product("abc", "bc", "abc", "abc"):
        for n, failing in ((0, ""), (1, ""), (2, ""), (1, "find"), (1, "look")):
            found = iter((one, two) * 8)

            def answer(
                name: str, failing: str = failing, found: Iterator[str] = found, **_: Any
            ) -> dict[str, Any]:
                if name == failing:
                    raise ToolError(name)
                return {"door": next(found)} if name == "find" else {"ok": True}

            tools = {
                "open": lambda door, answer=answer: answer("open", door=door),
                "look": lambda door, answer=answer: answer("look", door=door),
                "find": lambda answer=answer: answer("find"),
            }
            yield run(
                program, TOOLS, TASK, {"x": x, "y": y, "n": [True] * n}, tools, policies=[ONCE]
            )


def _breaks(source: str) -> bool:
    """Return whether the policy refuses a call of some run of the program."""
    return any(ran.why is not None and ran.why.check == "policy" for ran in _runs(source))


@pytest.mark.parametrize("source", WAYS.values(), ids=[*WAYS])
def test_what_one_path_shows_two_names_hold_is_read_on_no_other(source: str) -> None:
    assert _breaks(source)
    assert "undecided" in _policed(source).values()
    assert not critique(source, TOOLS, TASK, policies=[ONCE]).accepted


#: Programs whose every run opens a door once, by what the path in hand shows of two names.
RIGHT = {
    "tested before both": (
        'if x in ("a",):\n    c = open(door=x)\n    d = open(door=y)\n    return d.ok\nreturn x\n'
    ),
    "tested between them": (
        'd = open(door=y)\nif x in ("a",):\n    c = open(door=x)\n    return c.ok\nreturn x\n'
    ),
    "tested after its own open": (
        'c = open(door=x)\nif x in ("a",):\n    d = open(door=y)\n    return d.ok\nreturn x\n'
    ),
    "each value of a name bound twice": (
        'c = find()\nif c.door in ("a",):\n    d = open(door=c.door)\n    c = find()\n'
        '    if c.door in ("b",):\n        e = open(door=c.door)\n        return e.ok\nreturn x\n'
    ),
    "a name a loop's item takes": (
        'c = find()\nif c.door in ("a",):\n    d = open(door=c.door)\n    for c in n:\n'
        "        e = open(door=y)\n        return e.ok\nreturn x\n"
    ),
    "met on one path of a loop's body": (
        'if x in ("a",):\n    d = open(door=y)\n    for i in n:\n        if y in ("b",):\n'
        "            c = look(door=x)\n    e = open(door=x)\n    return e.ok\nreturn x\n"
    ),
    "met in the iteration before": (
        'if x in ("a",):\n    d = open(door=y)\n    for i in n:\n        c = look(door=x)\n'
        '        if y in ("b",):\n            e = open(door=x)\n            return e.ok\nreturn x\n'
    ),
    "met first by a call that failed": (
        'if x in ("a",):\n    d = open(door=y)\n    try:\n        c = look(door=x)\n'
        "    except ToolError:\n        e = open(door=x)\n        return e.ok\nreturn x\n"
    ),
    "beside two doors found": (
        "c = find()\ne = find()\ng = look(door=c.door)\nh = look(door=e.door)\n"
        'if x in ("a",):\n    d = open(door=y)\n    f = open(door=x)\n    return f.ok\nreturn x\n'
    ),
}
#: The library, and the one saying each door `find` returns is a new one.
MINTING = {**TOOLS, "find": _tool("find", {}, {"door": DOOR}, mints=["door"])}
#: The rule as `ONCE` is, a door opened only by an open that answers so.
ANSWERED = read_policy(
    {
        "name": "a door opens once",
        "initial": "shut",
        "bad": ["violated"],
        "per": "door",
        "transitions": [
            {
                "from": "shut",
                "tool": "open",
                "result": {"properties": {"ok": {"const": True}}},
                "to": "opened",
            },
            {"from": "opened", "tool": "open", "to": "violated"},
        ],
    }
)


@pytest.mark.parametrize("policy", [ONCE, ANSWERED], ids=["", "by its answer"])
@pytest.mark.parametrize("contracts", [TOOLS, MINTING], ids=["", "minting"])
@pytest.mark.parametrize("source", RIGHT.values(), ids=[*RIGHT])
def test_two_names_the_path_shows_apart_are_two_doors(
    source: str, contracts: Mapping[str, Contract], policy: Policy
) -> None:
    """A test tells them apart, so no link rests on what the library says of a door it finds."""
    assert not _breaks(source)
    checked = verify(read_program(source), contracts, TASK, policies=[policy])
    held = [link for link in checked.links if link.claim.startswith("policy")]
    assert {(link.verdict, link.assumed) for link in held} == {("proven", ())}


def test_a_claim_tells_two_values_apart_on_the_path_that_reads_them() -> None:
    """Two doors one tool makes are two by its claim, and an input is told from one by its set."""
    asked = "c = find()\nd = find()\ne = open(door=c.door)\ng = open(door=d.door)\nreturn g.ok\n"
    assert set(_policed(asked, MINTING).values()) == {"proven"}
    assert "undecided" in _policed(WAYS["the other side of the test"], MINTING).values()


_CALLED = st.tuples(
    st.sampled_from(["open", "look"]), st.sampled_from(["x", "x", "y", "y", "c.door", '"a"'])
)


@st.composite
def _blocks(draw: st.DrawFn, depth: int = 2) -> list[str]:
    """Draw the lines of a block: calls, a name bound again, tests, loops and handlers."""
    lines: list[str] = []
    nested = ["if", "if", "for", "try"] if depth else []
    for kind in draw(
        st.lists(st.sampled_from(["call", "call", "find", *nested]), min_size=1, max_size=3)
    ):
        if kind == "call":
            tool, door = draw(_CALLED)
            lines.append(f"g = {tool}(door={door})")
            continue
        if kind == "find":
            lines.append("c = find()")
            continue
        inner = [f"    {line}" for line in draw(_blocks(depth - 1))]
        if kind == "if":
            name = draw(st.sampled_from(["x", "y", "c.door"]))
            lines += [f'if {name} in ("{"b" if name == "y" else "a"}",):', *inner]
            if draw(st.booleans()):
                # A side that ends keeps what its test shows from every line after it.
                lines.append("    return x")
        elif kind == "for":
            lines += ["for i in n:", *inner]
        else:
            tool = draw(st.sampled_from(["find()", "look(door=x)"]))
            lines += ["try:", f"    h = {tool}", "except ToolError:", *inner]
    return lines


@settings(max_examples=400, deadline=None)
@given(drawn=_blocks(), last=st.permutations(["x", "y"]))
def test_a_drawn_program_the_walk_proves_opens_no_door_twice(
    drawn: list[str], last: list[str]
) -> None:
    """On every path of tests, loops, handlers and names bound again, what is proven is so."""
    opens = [f"g = open(door={door})" for door in last]
    source = "\n".join(["c = find()", *drawn, *opens, "return x"]) + "\n"
    try:
        proven = set(_policed(source).values()) == {"proven"}
    except ProgramError:
        # The reader refuses a text, as one reading past a loop a name its body bound.
        return
    assert not (proven and _breaks(source))
