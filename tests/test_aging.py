"""A call in a loop makes stale what an iteration after it reads, and no iteration ends a run."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from itertools import count, product
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning.contracts import Contract, read_contract, read_postcondition, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.flows import Flow, read_flow
from valgebra_planning.policy import read_policy
from valgebra_planning.program import Block, For, Ref, Return
from valgebra_planning.run import ToolError, run
from valgebra_planning.verify import _going, _Walk, verify

TEXT, SHORT, K = {"type": "string"}, {"enum": ["a", "c"]}, {"enum": ["a", "b"]}


def _tool(name: str, takes: Mapping[str, Any], gives: Mapping[str, Any], **hints: Any) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
            "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
            "annotations": hints,
        }
    )


def _tools(most: int) -> dict[str, Contract]:
    ids = {"type": "array", "items": SHORT, "maxItems": most}
    return {
        "look": _tool("look", {}, {"ids": ids, "id": SHORT}, readOnlyHint=True),
        "see": _tool("see", {"id": TEXT}, {"ok": TEXT}, readOnlyHint=True),
        "pay": _tool("pay", {"id": TEXT}, {"ok": TEXT}),
        "say": _tool("say", {"id": TEXT}, {"ok": TEXT}),
    }


def _asked(sink: str, fresh: object) -> tuple[Any, list[Flow]]:
    """Return a task reading ``sink`` fresh, or one and the flow rule doing so."""
    if fresh == "task":
        return read_task("t", {"q": SHORT}, TEXT, fresh={sink: ["id"]}), []
    rule = {"name": "looked", "sources": ["look"], "sink": {"tool": sink, "argument": "id"}}
    flow = read_flow({**rule, "only": True, "fresh": fresh})
    return read_task("t", {"q": SHORT}, TEXT), [flow]


def _proven(source: str, sink: str, fresh: object, most: int = 2, **known: Any) -> list[bool]:
    """Return whether each argument read fresh is proven to be, in the program's order."""
    task, flows = _asked(sink, fresh)
    program = read_program(f"a = look()\n{source}\nreturn q\n", task.held)
    links = verify(program, _tools(most), task, flows=flows, **known).links
    said = ("flow looked", f"{sink}.id is read after")
    return [link.verdict == "proven" for link in links if link.claim.startswith(said)]


def _loop(*body: str, after: str = "b = pay(id=a.id)") -> str:
    return "\n".join(["for x in a.ids:", *(f"    {line}" for line in body), after])


#: What follows a loop, or its next item, is read after the calls of the iterations that go on.
PATHS = {
    "one that ends each run": (_loop("b = pay(id=x)", "return q"), [True, True]),
    "one that stops": (_loop("b = pay(id=x)", "stop(q)"), [True, True]),
    "a side that stops": (
        _loop("if x == 'a':", "    b = pay(id=x)", "    stop(q)"),
        [True, True],
    ),
    "a side that goes on": (
        _loop("if x == 'a':", "    b = pay(id=x)", "else:", "    return q"),
        [False, False],
    ),
    "a side no item takes": (_loop("if x == 'z':", "    b = pay(id=x)"), [True, True]),
    "a loop in it that goes on": (
        _loop("for y in a.ids:", "    b = pay(id=y)", "b = see(id=x)"),
        [False, False],
    ),
    "a loop in it that ends each run": (
        _loop("for y in a.ids:", "    b = pay(id=y)", "    return q", "b = see(id=x)"),
        [True, True],
    ),
    "a call whose error is answered by an action": (
        _loop(
            "try:",
            "    b = see(id=q)",
            "except ToolError:",
            "    b = say(id=q)",
            "if q == 'a':",
            "    return q",
        ),
        [False],
    ),
    "an action the run never goes on from": (
        _loop("b = say(id=x)", "b = pay(id=x)", "return q"),
        [False, True],
    ),
}


@pytest.mark.parametrize("fresh", ["task", True, ["pay", "say"]], ids=["task", "rule", "named"])
@pytest.mark.parametrize(("source", "proven"), PATHS.values(), ids=[*PATHS])
def test_what_an_iteration_leaves_stale_is_what_one_going_on_does(
    source: str, proven: list[bool], fresh: object
) -> None:
    assert _proven(source, "pay", fresh) == proven


#: Two sides of a test on a value held before the loop: no run takes one and then the other.
HELD = {
    "read on the other side": (
        _loop("if q == 'a':", "    b = see(id=a.id)", "else:", "    b = say(id=x)", after=""),
        [True],
    ),
    "read past the loop on the other side": (
        _loop("if q == 'a':", "    b = say(id=x)", after="if q == 'c':\n    b = see(id=a.id)"),
        [True],
    ),
    "read past the loop on the same side": (
        _loop("if q == 'a':", "    b = say(id=x)", after="if q == 'a':\n    b = see(id=a.id)"),
        [False],
    ),
    "read past the loop on any side": (
        _loop("if q == 'a':", "    b = say(id=x)", after="b = see(id=a.id)"),
        [False],
    ),
    "a test on the item": (
        _loop("if x == 'a':", "    b = see(id=a.id)", "else:", "    b = say(id=x)", after=""),
        [False],
    ),
    "a test on what the iteration read": (
        _loop(
            "c = look()", "if c.id == 'a':", "    b = see(id=a.id)", "else:", "    b = say(id=x)"
        ),
        [False],
    ),
    "in a loop inside another": (
        _loop(
            "for y in a.ids:",
            "    if q == 'a':",
            "        b = see(id=a.id)",
            "    else:",
            "        b = say(id=x)",
            after="",
        ),
        [True],
    ),
}


@pytest.mark.parametrize("fresh", ["task", True, ["say"]], ids=["task", "rule", "named"])
@pytest.mark.parametrize(("source", "proven"), HELD.values(), ids=[*HELD])
def test_a_side_reads_nothing_stale_by_an_iteration_on_the_other(
    source: str, proven: list[bool], fresh: object
) -> None:
    assert _proven(source, "see", fresh) == proven


@pytest.mark.parametrize(
    ("body", "covered"),
    [
        (["b = pay(id=x)", "return q"], True),
        (["b = see(id=x)"], True),
        # Whether an iteration acts at all is read off the text, whatever its tests.
        (["if q == 'a':", "    if q == 'c':", "        b = pay(id=x)"], False),
        (["if q == 'a':", "    b = pay(id=x)"], False),
        (["b = pay(id=x)"], False),
    ],
    ids=["ends the run", "reads", "acts on no side", "acts on a side", "acts"],
)
def test_a_read_past_a_loop_shows_what_the_last_action_that_went_on_left(
    body: list[str], *, covered: bool
) -> None:
    """The postcondition of `say` holds of a read after it, where no iteration going on acted.

    A rule naming a read as withdrawing it takes nothing from that.
    """
    tools = _tools(2)
    shown = {"properties": {"ok": {"const": "done"}}}
    said = {"after": "say", "read": "see", "with": {"id": "id"}, "when": True, "shows": shown}
    post = read_postcondition(said, tools)
    source = "\n".join(["a = look()", "s = say(id=q)", _loop(*body, after="t = see(id=q)")])
    task = read_task("t", {"q": SHORT}, {"const": "done"})
    program = read_program(f"{source}\nreturn t.ok\n".replace("return q", "stop(q)"), task.held)
    _, flows = _asked("pay", ["see"])
    links = verify(program, tools, task, flows=flows, postconditions=[post]).links
    assert [link.verdict == "proven" for link in links if link.claim == "return t.ok <= goal"] == [
        covered
    ]


@pytest.mark.parametrize(("most", "covered"), [(1, True), (2, False)])
def test_a_read_in_a_loop_shows_what_was_done_before_it_where_no_iteration_was(
    most: int, *, covered: bool
) -> None:
    tools = _tools(most)
    shown = {"properties": {"ok": {"const": "done"}}}
    said = {"after": "say", "read": "see", "with": {"id": "id"}, "when": True, "shows": shown}
    body = ["t = see(id=q)", "if q == 'a':", "    return t.ok", "b = pay(id=x)"]
    source = f"a = look()\ns = say(id=q)\n{_loop(*body, after='stop(q)')}\n"
    task = read_task("t", {"q": SHORT}, {"const": "done"}, fresh={"pay": ["id"]})
    program = read_program(source, task.held)
    links = verify(program, tools, task, postconditions=[read_postcondition(said, tools)]).links
    assert [link.verdict == "proven" for link in links if link.claim == "return t.ok <= goal"] == [
        covered
    ]


PAID = read_policy(
    {
        "name": "a payment is seen",
        "initial": "none",
        "bad": [],
        "transitions": [{"from": "none", "tool": "pay", "to": "paid"}],
    }
)


@pytest.mark.parametrize("fresh", ["task", True, ["pay"]], ids=["task", "rule", "named"])
@pytest.mark.parametrize("body", [["b = pay(id=x)"], ["if q == 'a':", "    b = pay(id=x)"]])
def test_what_follows_a_loop_no_iteration_ran_reads_what_was_held_before_it(
    body: list[str], fresh: object
) -> None:
    """A policy the body moves has the two sides of the loop walked apart."""
    task, flows = _asked("see", fresh)
    source = f"a = look()\n{_loop(*body, after='b = see(id=a.id)')}\nreturn q\n"
    program = read_program(source, task.held)
    links = verify(program, _tools(2), task, flows=flows, policies=[PAID]).links
    said = ("flow looked", "see.id is read after")
    assert [(link.where, link.verdict) for link in links if link.claim.startswith(said)] == [
        ("empty:x", "proven"),
        ("items:x", "refuted"),
    ]


def test_a_read_past_a_loop_no_iteration_ran_shows_what_was_done_before_it() -> None:
    tools, task = _tools(2), read_task("t", {"q": SHORT}, {"const": "done"})
    shown = {"properties": {"ok": {"const": "done"}}}
    said = {"after": "say", "read": "see", "with": {"id": "id"}, "when": True, "shows": shown}
    post = read_postcondition(said, tools)
    source = _loop("b = pay(id=x)", after="t = see(id=q)")
    program = read_program(f"a = look()\ns = say(id=q)\n{source}\nreturn t.ok\n", task.held)
    links = verify(program, tools, task, policies=[PAID], postconditions=[post]).links
    assert [
        (link.where, link.verdict) for link in links if link.claim == "return t.ok <= goal"
    ] == [
        ("empty:x", "proven"),
        ("items:x", "refuted"),
    ]


@pytest.mark.parametrize("fresh", ["task", True, ["say"]], ids=["task", "rule", "named"])
def test_a_policy_s_walk_of_a_loop_leaves_each_fresh_link_in_its_place(fresh: object) -> None:
    """The states a policy is in are read off walks of the body that say nothing."""
    task, flows = _asked("pay", fresh)
    source = f"a = look()\nb = pay(id=q)\n{_loop('b = say(id=x)', 'b = pay(id=a.id)')}\nreturn q\n"
    program = read_program(source, task.held)
    alone = verify(program, _tools(2), task, flows=flows).links
    beside = verify(program, _tools(2), task, flows=flows, policies=[PAID]).links
    told = [(link.claim, link.verdict, link.line) for link in alone]
    held = [link for link in beside if not link.claim.startswith("policy ")]
    assert {(link.claim, link.verdict, link.line) for link in held} == {*told}
    assert len([link for link in held if link.line == 4]) == len(
        [one for one in told if one[2] == 4]
    )


#: A payment tried again: no reading taken before the attempts holds past the first of them.
RETRIED = "b = retry(pay(id=a.id))"


@pytest.mark.parametrize("fresh", ["task", True, ["pay"]], ids=["task", "rule", "named"])
def test_an_attempt_reads_what_the_one_before_it_left(fresh: object) -> None:
    assert _proven(RETRIED, "pay", fresh) == [False]
    assert _proven(RETRIED, "pay", ["say"]) == [True]


@pytest.mark.parametrize(("acts", "covered"), [(False, True), (True, False)], ids=["reads", "acts"])
def test_a_read_made_again_shows_what_was_done_where_it_does_nothing(
    *, acts: bool, covered: bool
) -> None:
    """A read that may act leaves its next attempt another world to read."""
    tools, task = _tools(2), read_task("t", {"q": SHORT}, {"const": "done"})
    tools["see"] = _tool(
        "see", {"id": TEXT}, {"ok": TEXT}, readOnlyHint=not acts, idempotentHint=True
    )
    shown = {"properties": {"ok": {"const": "done"}}}
    said = {"after": "say", "read": "see", "with": {"id": "id"}, "when": True, "shows": shown}
    post = read_postcondition(said, tools)
    program = read_program("s = say(id=q)\nt = retry(see(id=q))\nreturn t.ok\n", task.held)
    links = verify(program, tools, task, postconditions=[post]).links
    assert [link.verdict == "proven" for link in links if link.claim == "return t.ok <= goal"] == [
        covered
    ]


def test_a_walk_whose_links_nothing_reads_asks_for_no_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A body is walked in silence for the states a policy is in, and for what its calls age."""
    asked: list[bool] = []

    def candidates(walk: _Walk, ref: Ref, held: Any) -> Any:
        asked.append(walk.quiet)
        return real(walk, ref, held)

    real = _Walk.candidates
    monkeypatch.setattr(_Walk, "candidates", candidates)
    tools = _tools(2)
    tools["pay"] = _tool("pay", {"id": {"const": "c"}}, {"ok": TEXT})
    task, flows = _asked("see", True)
    source = _loop("if x == 'a':", "    b = pay(id=x)", "    b = pay(id=q)")
    program = read_program(f"a = look()\n{source}\nreturn q\n", task.held)
    checked = verify(program, tools, task, flows=flows, policies=[PAID])
    assert asked == [False] * sum(link.verdict == "refuted" for link in checked.links)
    assert len(asked) == 4


#: Shapes a run is taken of at each input, list and failing call: a read of a value held before a
#: loop, and what the iterations and the calls around it made stale.
ON_A = ("if q == 'a':", "    b = say(id=x)")
ON_C = ("if q == 'c':", "    b = pay(id=x)")
SHAPES = {
    "after two loops, on the first one's side": _loop(
        *ON_A, after=_loop(*ON_C, after="if q == 'a':\n    b = see(id=a.id)")
    ),
    "after two loops, on the second one's side": _loop(
        *ON_C, after=_loop(*ON_A, after="if q == 'a':\n    b = see(id=a.id)")
    ),
    "held between two loops": "\n".join(
        [_loop(*ON_A, after="c = look()"), _loop(*ON_C, after="b = see(id=c.id)")]
    ),
    "held between two loops, on the first one's side": "\n".join(
        [
            _loop(*ON_A, after="c = look()"),
            _loop(*ON_C, after="if q == 'a':\n    b = see(id=c.id)"),
        ]
    ),
    "after a call no test parts": _loop(*ON_A, after="b = say(id=q)\nb = see(id=a.id)"),
    "between a loop and a call no test parts": _loop(
        *ON_A, after="c = look()\nb = say(id=q)\nb = see(id=c.id)"
    ),
    "in the iteration itself": _loop("c = look()", "b = see(id=c.id)", "b = say(id=x)"),
    "past a side that ends the run, its value bound again": "\n".join(
        [
            "c = look()",
            _loop(
                "for y in a.ids:",
                "    if c.id == 'a':",
                "        b = say(id=y)",
                "if c.id == 'a':",
                "    return q",
                after="c = look()\nb = see(id=a.id)",
            ),
        ]
    ),
    "held past a call before the loop": "\n".join(
        ["b = say(id=q)", "c = look()", _loop(*ON_A, after="if q == 'c':\n    b = see(id=c.id)")]
    ),
    "held before a call before the loop": "\n".join(
        ["b = say(id=q)", _loop(*ON_A, after="b = see(id=a.id)")]
    ),
    "past a loop in it on a side that ends the run": _loop(
        "for y in a.ids:",
        *(f"    {line}" for line in ON_A),
        "if q == 'a':",
        "    return q",
        after="b = see(id=a.id)",
    ),
    "past a loop in it on a side that goes on": _loop(
        "for y in a.ids:",
        *(f"    {line}" for line in ON_A),
        "if q == 'c':",
        "    return q",
        after="b = see(id=a.id)",
    ),
    "on an item a loop in it ends at": _loop(
        "for y in a.ids:",
        "    if y == 'a':",
        "        b = see(id=a.id)",
        "        return q",
        "b = say(id=x)",
        after="",
    ),
    "past a loop in it that ends at each item": _loop(
        "for y in a.ids:", "    return q", "b = say(id=x)", after="b = see(id=a.id)"
    ),
    "where the list held no item, each item acting": "\n".join(
        [_loop("b = say(id=x)", after=""), "for y in a.ids:", "    return q", "b = see(id=a.id)"]
    ),
    "where the list held no item, one side acting": "\n".join(
        [_loop(*ON_A, after=""), "for y in a.ids:", "    return q", "b = see(id=a.id)"]
    ),
    "past a side no item takes": _loop(
        "if x == 'z':", "    b = see(id=x)", "else:", "    b = say(id=x)", after="b = see(id=a.id)"
    ),
    "past an iteration the item and the list it is of leave to none": _loop(
        "b = see(id=a.id)",
        "b = say(id=x)",
        "for y in a.ids:",
        "    if y == 'c':",
        "        return q",
        "if x == 'a':",
        "    return q",
        after="",
    ),
    "past an iteration the item and the list leave to none, and one they leave": _loop(
        "for y in a.ids:",
        "    if y == 'c':",
        "        return q",
        "b = say(id=x)",
        "if x == 'c':",
        "    b = see(id=x)",
        after="b = see(id=a.id)",
    ),
    "past a side of a loop that counts": (
        "for i in range(2):\n    if q == 'a':\n        b = say(id=q)\nb = see(id=a.id)"
    ),
    "past the other side of a loop that counts": (
        "for i in range(2):\n    if q == 'a':\n        b = say(id=q)\n"
        "if q == 'c':\n    b = see(id=a.id)"
    ),
    "on a side no item takes": _loop(
        "if x == 'z':", "    b = see(id=a.id)", "else:", "    b = say(id=x)", after=""
    ),
    "past a call the iteration before it made on a side": _loop(
        "b = say(id=x)", "if q == 'a':", "    b = see(id=x)", after="b = see(id=a.id)"
    ),
    "in a later loop's body": _loop(
        *ON_A, after=_loop("b = pay(id=x)", "if q == 'a':", "    b = see(id=a.id)", after="")
    ),
    "on the item, past a loop in it on another": _loop(
        "for y in a.ids:",
        "    if x == 'a':",
        "        b = say(id=y)",
        "if x == 'c':",
        "    b = see(id=a.id)",
        after="",
    ),
    "in the iteration, before a loop in it": _loop(
        "c = look()", "b = see(id=c.id)", "for y in a.ids:", *(f"    {line}" for line in ON_A)
    ),
    "in a handler on the other side": _loop(
        "try:",
        "    b = pay(id=x)",
        "except ToolError:",
        "    if q == 'a':",
        "        c = say(id=x)",
        after="if q == 'c':\n    b = see(id=a.id)",
    ),
    "in a handler on the same side": _loop(
        "try:",
        "    b = pay(id=x)",
        "except ToolError:",
        "    if q == 'a':",
        "        c = say(id=x)",
        after="if q == 'a':\n    b = see(id=a.id)",
    ),
}


@pytest.mark.parametrize("errors", [False, True], ids=["no error", "errors"])
@pytest.mark.parametrize("fresh", ["task", True, ["say"]], ids=["task", "rule", "named"])
@pytest.mark.parametrize(
    "source",
    [
        # Whether an array of two repeats an item is left open, where an attempt may be made again.
        pytest.param(source, id=name, marks=[pytest.mark.left_open] if "try:" in source else [])
        for name, source in SHAPES.items()
    ],
)
def test_a_read_is_refuted_exactly_where_a_run_of_the_loops_before_it_is(
    source: str, fresh: object, *, errors: bool
) -> None:
    tools, asked = _tools(2), _asked("see", fresh)
    program = read_program(f"a = look()\n{source}\nreturn q\n", asked[0].held)
    proven = _proven(source, "see", fresh, errors=errors)
    assert all(proven) is not _breaks(program, tools, 2, asked)


@pytest.mark.parametrize(
    ("before", "body", "said"),
    [
        ("b = pay(id=q)\na = look()", ON_A, {"say": "refuted", "pay": "proven"}),
        ("b = pay(id=q)\na = look()", ON_A[1:], {"say": "refuted", "pay": "proven"}),
        ("a = look()\nb = pay(id=q)", ON_A[1:], {"say": "refuted", "pay": "refuted"}),
        (
            "a = look()",
            (*ON_A, "else:", "    b = pay(id=x)", "if q == 'c':", "    return q"),
            {"say": "refuted", "pay": "proven"},
        ),
    ],
    ids=["on a side", "in each", "one before", "each on a side"],
)
def test_each_rule_reads_the_calls_it_names_as_withdrawing_alone(
    before: str, body: tuple[str, ...], said: dict[str, str]
) -> None:
    """Two rules on one argument, each withdrawn by a call of its own."""
    task = read_task("t", {"q": SHORT}, TEXT)
    rule = {"sources": ["look"], "sink": {"tool": "see", "argument": "id"}, "only": True}
    flows = [read_flow({**rule, "name": name, "fresh": [name]}) for name in said]
    lines = [line.strip() for line in body] if len(body) == 1 else body
    source = f"{before}\n{_loop(*lines, after='b = see(id=a.id)')}\nreturn q\n"
    links = verify(read_program(source, task.held), _tools(2), task, flows=flows).links
    told = {link.claim.split()[1]: link.verdict for link in links if "flow" in link.claim}
    assert told == {f"{name}:": verdict for name, verdict in said.items()}


@pytest.mark.parametrize(
    ("before", "body", "proven"),
    [("b = pay(id=q)", ["b = turn(n=i)"], True), ("", ["b = turn(n=i)", "b = pay(id=q)"], False)],
    ids=["acting before it", "acting in it"],
)
def test_a_loop_s_numbers_are_written_as_it_begins(
    before: str, body: list[str], *, proven: bool
) -> None:
    """They are read after a call before the loop, and before one an iteration made."""
    number = {"type": "integer"}
    tools = _tools(2) | {"turn": _tool("turn", {"n": number}, {"ok": TEXT}, readOnlyHint=True)}
    task = read_task("t", {"q": SHORT}, TEXT, fresh={"turn": ["n"]})
    source = "\n".join([before, "for i in range(2):", *(f"    {line}" for line in body)])
    links = verify(read_program(f"{source}\nreturn q\n", task.held), tools, task).links
    read = [link.verdict for link in links if link.claim.startswith("turn.n is read after")]
    assert read == ["proven" if proven else "refuted"]


K_A = {"properties": {"k": {"const": "a"}}}


@pytest.mark.parametrize(
    ("ruled", "proven"),
    [
        ({}, False),
        ({"allOf": [K_A]}, True),
        ({"not": {"properties": {"k": {"const": "b"}}}}, True),
        ({"oneOf": [K_A]}, True),
        ({"enum": [{"k": "a", "j": "a"}, {"k": "a", "j": "b"}]}, True),
    ],
    ids=["a value it returns", "allOf", "not", "oneOf", "enum"],
)
def test_an_iteration_a_whole_result_rules_out_makes_nothing_stale(
    ruled: dict[str, Any], *, proven: bool
) -> None:
    """The field's own set holds `b`, and no result the tool's schema admits does."""
    kind = {"type": "object", "properties": {"k": K, "j": K}, "required": ["k", "j"]}
    read = {"name": "kind", "inputSchema": {"type": "object"}, "outputSchema": kind | ruled}
    tools = _tools(2) | {"kind": read_contract(read | {"annotations": {"readOnlyHint": True}})}
    task = read_task("t", {"q": SHORT}, TEXT, fresh={"see": ["id"]})
    source = _loop("c = kind()", "if c.k == 'b':", "    b = say(id=x)", after="b = see(id=a.id)")
    links = verify(read_program(f"a = look()\n{source}\nreturn q\n"), tools, task).links
    (read_fresh,) = [link for link in links if link.claim.startswith("see.id is read after")]
    assert read_fresh.verdict == ("proven" if proven else "refuted")


@pytest.mark.parametrize("again", ["look()", "see(id=q)"], ids=["the same tool", "another"])
def test_a_test_on_a_name_bound_again_says_nothing_of_the_loop_s(again: str) -> None:
    """The loop acts where ``c`` was one value, and what is read after tests another."""
    acts = _loop("if c.id == 'a':", "    b = say(id=x)", after=f"c = {again}")
    read = "if c.id == 'c':" if again == "look()" else "if q == 'c':"
    *_, last = _proven(f"c = look()\n{acts}\n{read}\n    b = see(id=a.id)", "see", "task")
    assert not last


#: What the calls of the iterations that go on are, read off the text, None where none does.
READ: dict[str, tuple[list[str], str | None]] = {
    "each call": (["b = say(id=x)", "c = pay(id=x)"], "say pay"),
    "none": ([], ""),
    "none that ends the run": (["b = say(id=x)", "return q"], None),
    "none that stops": (["b = say(id=x)", "stop(q)"], None),
    "each side of a test": (
        ["b = say(id=x)", "if q == 'a':", "    b = pay(id=x)", "else:", "    b = see(id=x)"],
        "say pay see",
    ),
    "a side that goes on": (
        ["b = say(id=x)", "if q == 'a':", "    b = pay(id=x)", "    return q", "b = see(id=x)"],
        "say see",
    ),
    "one past a side of a loop's": (
        [
            "b = say(id=x)",
            "for y in a.ids:",
            "    if y == 'a':",
            "        return q",
            "    b = pay(id=y)",
        ],
        "say pay",
    ),
    "the other side that does": (
        ["b = say(id=x)", "if q == 'a':", "    b = pay(id=x)", "else:", "    return q"],
        "say pay",
    ),
    "a handler that goes on": (
        ["b = say(id=x)", "try:", "    b = pay(id=x)", "except ToolError:", "    c = see(id=x)"],
        "say pay see",
    ),
    "a handler that ends the run": (
        ["try:", "    b = pay(id=x)", "except ToolError:", "    c = see(id=x)", "    return q"],
        "pay",
    ),
    "a loop in it": (
        ["b = say(id=x)", "for y in a.ids:", "    b = pay(id=y)", "b = see(id=x)"],
        "say pay see",
    ),
    "a loop in it that ends the run": (
        ["b = say(id=x)", "for y in a.ids:", "    b = pay(id=y)", "    return q", "b = see(id=x)"],
        "say see",
    ),
    "a loop in it past which the run ends": (
        ["b = say(id=x)", "for y in a.ids:", "    b = pay(id=y)", "return q"],
        None,
    ),
}


def _body(*body: str) -> Block:
    source = f"a = look()\n{_loop(*body, after='')}\nreturn q\n"
    loop = read_program(source, read_task("t", {"q": SHORT}, TEXT).held).end
    assert isinstance(loop, For)
    return loop.body


def _called(tool: str) -> frozenset[str | None]:
    return frozenset({tool})


@pytest.mark.parametrize(("body", "calls"), READ.values(), ids=[*READ])
def test_what_the_iterations_that_go_on_call_is_read_off_the_text(
    body: list[str], calls: str | None
) -> None:
    going = _going(_body(*(body or ["pass"])), _called)
    assert going == (None if calls is None else frozenset(calls.split()))


def test_a_handler_that_alone_goes_on_has_the_calls_before_it_made() -> None:
    tried = ["try:", "    b = pay(id=x)", "except ToolError:", "    c = see(id=x)"]
    body = _body("b = say(id=x)", *tried)
    ended = Block(body.calls, Return(Ref("q")))
    assert _going(ended, _called) == {"say", "pay", "see"}


@pytest.mark.parametrize(
    "body",
    [
        ["b = say(id=x)"],
        ["b = see(id=x)"],
        ["if x == 'a':", "    b = say(id=x)", "    return q"],
        ["if x == 'a':", "    b = say(id=x)"],
        ["for y in a.ids:", "    if y == 'a':", "        b = say(id=x)"],
    ],
    ids=["each acts", "none acts", "each action ends the run", "one side acts", "one inside acts"],
)
def test_what_a_loop_s_calls_age_is_told_by_one_walk_of_its_body(
    monkeypatch: pytest.MonkeyPatch, body: list[str]
) -> None:
    silent: list[bool] = []

    def iterate(walk: _Walk, *args: Any, **kept: Any) -> Any:
        silent.append(kept["silent"])
        return real(walk, *args, **kept)

    real = _Walk.iterate
    monkeypatch.setattr(_Walk, "iterate", iterate)
    _proven(_loop(*body, after="b = see(id=a.id)"), "see", "task", errors=True)
    assert silent == [False] * sum(line.strip().startswith("for") for line in ["for", *body])


@pytest.mark.parametrize("fresh", ["task", True, ["say"]], ids=["task", "rule", "named"])
def test_the_links_of_a_loop_stand_in_the_order_of_its_calls(fresh: object) -> None:
    """A question the walk leaves for its end is answered in its place, and at its line."""
    task, flows = _asked("see", fresh)
    body = ["b = see(id=a.id)", "if x == 'a':", "    b = say(id=x)", "b = see(id=a.id)"]
    program = read_program(f"a = look()\n{_loop(*body, after='b = see(id=a.id)')}\nreturn q\n")
    links = verify(program, _tools(2), task, flows=flows).links
    said = [(link.line, link.verdict) for link in links]
    both = ["proven", "refuted"]
    assert [line for line, _ in said] == [3, 3, 5, 6, 6, 6, 6, 7, 7, 8]
    assert [sorted(verdict for line, verdict in said if line == at) for at in (3, 5, 6, 7, 8)] == [
        both,
        ["proven"],
        sorted(both * 2),
        both,
        ["proven"],
    ]


NAMES = {"type": "array", "items": SHORT, "maxItems": 2}
DOORS = read_task("t", {"d": TEXT, "e": TEXT, "n": {"type": "integer"}, "xs": NAMES}, TEXT)


def _found(endorsed: Any = None) -> tuple[dict[str, Contract], Flow]:
    """Return two tools, and a rule on a code read when it was found and for which door."""
    tools = {
        "find": _tool("find", {"door": TEXT}, {"code": SHORT}, readOnlyHint=True),
        "open": _tool("open", {"door": TEXT, "code": TEXT}, {"ok": TEXT}),
    }
    sink = {"tool": "open", "argument": "code"}
    rule = {"name": "found", "sources": ["find"], "sink": sink, "only": True, "fresh": True}
    return tools, read_flow({**rule, "key": "door"} | ({"endorsed": endorsed} if endorsed else {}))


def test_a_question_left_for_the_end_of_the_walk_keeps_the_tests_it_is_under() -> None:
    """The code is another door's, on a side no item takes: no run hands it over."""
    tools, flow = _found()
    source = (
        "f = find(door=d)\nfor x in xs:\n    if x == 'z':\n        b = open(door=e, code=f.code)\n"
        "    c = open(door=d, code=f.code)\nreturn d\n"
    )
    links = verify(read_program(source, DOORS.held), tools, DOORS, flows=[flow]).links
    assert {link.verdict for link in links if link.line == 4} == {"proven"}


@pytest.mark.parametrize(
    ("endorsed", "apart"),
    [(None, set()), ({"const": "z"}, {"flow found: f.code from find reaches open.code"})],
    ids=["two links", "one"],
)
def test_what_is_kept_by_a_link_s_place_is_of_that_link(endorsed: Any, apart: set[str]) -> None:
    """A rule reading when a value was returned, and for what, answers past the loop's walk."""
    tools, flow = _found(endorsed)
    once = {"initial": "shut", "bad": ["twice"]}
    steps = [("shut", "opened"), ("opened", "twice")]
    moves = [{"from": was, "tool": "open", "to": to} for was, to in steps]
    policies = [
        read_policy({"name": "once a door", "per": "door", **once, "transitions": moves}),
        read_policy({"name": "never", **once, "transitions": [{**moves[0], "to": "twice"}]}),
    ]
    source = (
        "f = find(door=d)\nfor x in xs:\n    if x == 'a':\n        b = open(door=e, code=f.code)\n"
        "c = open(door=d, code=n)\nreturn f.no\n"
    )
    program = read_program(source, DOORS.held)
    checked = verify(program, tools, DOORS, flows=[flow], policies=policies)
    held = {
        "lacking": checked.lacking,
        "apart": checked.apart,
        "sameness": checked.sameness,
        "broken": checked.broken,
    }
    claims = {name: {checked.links[at].claim for at in places} for name, places in held.items()}
    assert claims == {
        "lacking": {"f.no is a value the program holds"},
        "apart": {
            "n <= open.code",
            *apart,
            *(["flow found: n from n reaches open.code"] * len(apart)),
        },
        "sameness": {"policy once a door holds"},
        "broken": {"policy never holds"},
    }


CALLS = ["pay(id={x})", "pay(id=a.id)", "say(id={x})", "see(id={x})", "see(id=a.id)"]
TESTS = ["{x} == 'a'", "{x} == 'z'", "a.id == 'a'", "q == 'a'"]


def _drawn(draw: Callable[[Any], Any], item: str, depth: int) -> tuple[list[str], bool]:
    """Return a loop's statements on ``item``, and whether a path of them goes on."""
    lines = []
    for call in draw(st.lists(st.sampled_from(CALLS), max_size=2)):
        line = f"b = {call.format(x=item)}"
        tried = ["try:", f"    {line}", "except ToolError:", f"    c = see(id={item})"]
        lines += tried if draw(st.integers(0, 4)) == 0 else [line]
    kind = draw(st.sampled_from(["on", "end", "if", "if", "for"] if depth else ["on", "end"]))
    if kind == "end":
        return [*lines, draw(st.sampled_from(["return q", "stop(q)"]))], False
    if kind == "on":
        return [*lines, f"b = see(id={item})"], True
    if kind == "for":
        name = f"y{depth}"
        inner, _ = _drawn(draw, name, depth - 1)
        rest, goes_on = _drawn(draw, item, depth - 1)
        return [*lines, f"for {name} in a.ids:", *(f"    {one}" for one in inner), *rest], goes_on
    then, first = _drawn(draw, item, depth - 1)
    other, second = _drawn(draw, item, depth - 1)
    test = draw(st.sampled_from(TESTS)).format(x=item)
    sides = [f"if {test}:", *(f"    {one}" for one in then)]
    return [*lines, *sides, "else:", *(f"    {one}" for one in other)], first or second


def _breaks(
    program: Block, tools: dict[str, Contract], most: int, asked: tuple[Any, list[Flow]]
) -> bool:
    """Return whether a run of ``program`` is refused, over each input, list and call failing."""
    task, flows = asked
    lists = [[*ids] for size in range(most + 1) for ids in product("ac", repeat=size)]
    for q, held, ids in product("ac", "ac", lists):
        for failing in count():
            made: list[str] = []

            def call(id: str, at: int = failing, made: list[str] = made) -> Any:  # noqa: A002
                made.append(id)
                if len(made) == at:
                    raise ToolError
                return {"ok": id}

            looked = {"ids": ids, "id": held}
            handlers = {"look": lambda looked=looked: looked, "see": call, "pay": call, "say": call}
            refused = run(program, tools, task, {"q": q}, handlers, flows=flows).refused
            if refused is not None and "raised" not in str(refused):
                return True
            if failing > len(made):
                break
    return False


@settings(max_examples=120, deadline=None)
@given(data=st.data())
def test_a_drawn_loop_with_tests_and_ends_is_refuted_exactly_where_a_run_is(
    data: st.DataObject,
) -> None:
    body, _ = _drawn(data.draw, "x", 2)
    most, sink = data.draw(st.integers(1, 2)), data.draw(st.sampled_from(["pay", "see"]))
    after = data.draw(st.sampled_from(["b = see(id=a.id)", "b = pay(id=a.id)", ""]))
    fresh = data.draw(st.sampled_from(["task", True, ["say"], ["pay"]]))
    source, tools = _loop(*body, after=after), _tools(most)
    task, flows = _asked(sink, fresh)
    program = read_program(f"a = look()\n{source}\nreturn q\n", task.held)
    proven = _proven(source, sink, fresh, most, errors=True)
    assert all(proven) is not _breaks(program, tools, most, (task, flows))
