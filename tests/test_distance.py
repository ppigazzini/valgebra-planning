"""The steps a search has left to a return are read no higher than any path takes."""

from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterator
from functools import partial
from typing import Any

import pytest
from reached_part import reached_part

from valgebra_planning._distance import NEVER, Distances, Tool
from valgebra_planning.contracts import Contract, Slot, Task, read_contract, read_task
from valgebra_planning.planner import Plan, plan
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import Block, Branch, Ref, Return, render

#: Strings told apart by their first letter, the goal's among them.
A, B, G = ({"type": "string", "pattern": f"^{letter}_[0-9]$"} for letter in "abg")
#: Sets holding more than one letter: one read by its pattern, one that lists its members.
EITHER = {"type": "string", "pattern": "^(a|b)_[0-9]$"}
LISTED = {"enum": ["a_1", "g_1", "no"]}
#: The goal's set beside a value standing for none, as a tool that may find nothing returns it.
MAYBE = {"anyOf": [G, {"type": "null"}]}
KINDS = [A, B, G, EITHER, LISTED, MAYBE, {"type": "string"}]


def _tool(
    name: str, takes: dict[str, Any], gives: dict[str, Any], *, optional: tuple[str, ...] = ()
) -> Contract:
    """Return a tool requiring each argument and guaranteeing each field but the ``optional``."""
    properties = {"type": "object", "additionalProperties": False}
    return read_contract(
        {
            "name": name,
            "inputSchema": properties
            | {"properties": takes, "required": [key for key in takes if key not in optional]},
            "outputSchema": properties
            | {"properties": gives, "required": [key for key in gives if key not in optional]},
        }
    )


def _drawn_policy(drawn: random.Random, tools: list[str]) -> Policy:
    """Return a policy of three states, its calls the ``tools``', one reading a result.

    The guard on it lists members, or is one every result of some tools meets and none of others.
    """
    moves: list[dict[str, Any]] = [
        {"from": drawn.choice("st"), "tool": drawn.choice(tools), "to": to}
        for to in drawn.sample(["s", "t", "u", "bad"], 3)
    ]
    if drawn.random() < 0.5:
        said = drawn.choice([{"enum": ["a_1", "g_1"]}, A, G, {"type": "string"}])
        answer = {"properties": {"y": said}, "required": ["y"]}
        moves[0] |= {"result": {"type": "object"} | answer}
    spec: dict[str, Any] = {"name": "p", "initial": "s", "bad": ["bad"], "transitions": moves}
    if drawn.random() < 0.3:
        spec["pending"] = [drawn.choice("st")]
    if drawn.random() < 0.4:
        spec["per"] = "x"
    return read_policy(reached_part(spec))


def _drawn_plan(drawn: random.Random) -> partial[Plan]:
    """Return a call planning a drawn task over drawn tools, policies, errors and goals."""
    tools = {}
    for name in ("t0", "t1", "t2", "t3"):
        takes, gives = {"x": drawn.choice(KINDS)}, {"y": drawn.choice(KINDS)}
        if drawn.random() < 0.3:
            takes["w"] = drawn.choice(KINDS)
        if drawn.random() < 0.4:
            gives["z"] = drawn.choice(KINDS)
        optional = tuple(key for key in "wz" if drawn.random() < 0.6)
        tools[name] = _tool(name, takes, gives, optional=optional)
    held = {"v": drawn.choice(KINDS)} | ({"i": drawn.choice(KINDS)} if drawn.random() < 0.4 else {})
    later = [drawn.choice(KINDS)] if drawn.random() < 0.3 else []
    reads = [drawn.choice([*held])] if drawn.random() < 0.3 else []
    task = read_task("t", held, G, fallbacks=later, reads=reads)
    policies = [_drawn_policy(drawn, [*tools]) for _ in range(drawn.choice([0, 1, 1, 2]))]
    depth, errors = drawn.randint(1, 4), drawn.random() < 0.4
    return partial(plan, tools, task, depth=depth, policies=policies, errors=errors)


def _said(found: Plan) -> tuple[object, ...]:
    """Return what a plan says, the effort its search took left out.

    The states a policy held where a path would stop are those of the paths the search tried.
    """
    return (
        found.program,
        found.strong,
        found.uncovered,
        re.sub(r"; policy p holds [a-z ]+ where a path would stop[^;]*", "", found.reason or ""),
        found.ties,
        found.preferred,
        bool(found.cut),
    )


def test_a_search_leaving_out_the_calls_its_bound_cuts_finds_what_one_making_them_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drawn tools, some with an optional argument or field, for tasks some of which require an
    input read, under policies, some with a value's own instance, a pending state or an answer
    read: the plan is that of a search trying every tool at every step."""
    drawn, verdicts, fewer = random.Random(0), Counter[object](), 0
    for _ in range(400):
        planned = _drawn_plan(drawn)
        found = planned()
        with monkeypatch.context() as every:
            every.setattr(Distances, "tools", lambda self, _held, _steps: frozenset(self.moves))
            whole = planned()
        assert _said(found) == _said(whole)
        verdicts["strong" if found.strong else "weak" if found.program else bool(found.cut)] += 1
        fewer += found.expanded < whole.expanded
    assert verdicts.keys() == {"strong", "weak", True, False}
    assert fewer > 50


def test_a_field_a_guard_tests_into_a_later_goal_is_one_a_path_may_return() -> None:
    """`t0` returns any `a_` string, and a policy reads `a_1` or `g_1` off it, which the later goal
    lists: the test the guard writes leaves the field in that goal, where the field lists no
    member a test of its own could name. Three steps hold the program; two cut it, and the reason
    says a deeper search may find one."""
    answer = {"type": "object", "properties": {"y": {"enum": ["a_1", "g_1"]}}, "required": ["y"]}
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["bad"],
            "transitions": [
                {"from": "s", "tool": "t0", "result": answer, "to": "t"},
                {"from": "t", "tool": "t0", "to": "bad"},
            ],
        }
    )
    tools = {"t0": _tool("t0", {"x": B}, {"y": A})}
    task = read_task("t", {"v": {"type": "string"}}, G, fallbacks=[LISTED])
    short = plan(tools, task, depth=2, policies=[policy])
    assert short.program is None
    assert short.reason is not None
    assert "whether a deeper search finds one is not known" in short.reason
    found = plan(tools, task, depth=3, policies=[policy])
    assert found.program is not None
    assert render(found.program) == (
        "if v in t0.x:\n"
        "    c1 = t0(x=v)\n"
        "    if c1.y in ('a_1', 'g_1',):\n"
        "        return c1.y\n"
        "    else:\n"
        "        stop(c1.y)\n"
        "else:\n"
        "    stop(v)"
    )


#: Cells told apart by letter: `a`, `b`, the goal's `g`, and the rest.
CELLS = {letter: at for at, letter in enumerate("abgz")}


def _cells(letters: str) -> frozenset[int]:
    return frozenset(CELLS[letter] for letter in letters)


def _read(takes: str, *gives: str, tested: str = "", name: str = "t") -> Tool:
    """Return a tool requiring a value in each word of ``takes`` and giving one in each of the rest.

    ``tested`` holds the fields, by their cells, a test of the members may be written of.
    """
    contract = _tool(name, {}, {})
    needs = [_cells(word) for word in takes.split()]
    fields = [(_cells(word), word in tested.split()) for word in gives]
    return Tool(contract, needs=needs, fields=fields)


def _least(distances: Distances, *held: str, policed: tuple[str, ...] = ()) -> int:
    """Return the steps left from values in the cells each of ``held`` names."""
    values = [(_cells(word), True) for word in held]
    return distances.least(distances.held(values, [{state} for state in policed]))


def _tools(distances: Distances, steps: int, *held: str, policed: tuple[str, ...] = ()) -> set[str]:
    values = [(_cells(word), True) for word in held]
    return {*distances.tools(distances.held(values, [{state} for state in policed]), steps)}


def test_the_steps_left_are_the_calls_and_tests_of_the_shortest_path() -> None:
    """`first` takes an a to a b, and `last` a b to the goal. A value that may lie outside an
    argument is tested into it, a step of its own, one step's tests and calls taken at once."""
    distances = Distances(_cells("g"), {"first": _read("a", "b"), "last": _read("b", "g")})
    assert [_least(distances, held) for held in "gbaz"] == [0, 1, 2, NEVER]
    assert [_least(distances, held) for held in ("bz", "az", "ab")] == [2, 3, 2]
    assert _least(distances, "z", "a") == 2
    # No value held, and one no predicate reads, which lies in no cells, reach nothing.
    assert _least(distances) == NEVER
    assert _least(distances, "") == NEVER
    assert _tools(distances, 1, "a", "b") == {"last"}
    assert _tools(distances, 2, "a", "b") == {"first", "last"}
    assert _tools(distances, 1, "a") == set()
    # A test of the value held comes before the call, which the search writes past it.
    assert _tools(distances, 1, "bz") == {"last"}
    assert _tools(distances, 1, "z") == set()


def test_a_call_needs_a_value_for_every_argument_it_must_be_given() -> None:
    distances = Distances(_cells("g"), {"first": _read("", "b"), "both": _read("a b", "g")})
    assert [_least(distances, *held) for held in (("a",), ("b",), ("a", "b"))] == [2, NEVER, 1]
    assert _tools(distances, 1, "b") == set()
    assert _tools(distances, 2, "a") == {"first"}


def test_a_value_no_path_returns_fills_arguments_alone() -> None:
    """A value in the goal read from no input the task requires is returned on no path, and may
    still be given to a call."""
    distances = Distances(_cells("g"), {"t": _read("g", "g")})
    both = [(_cells("g"), True), (_cells("g"), False)]
    assert [distances.least(distances.held([one])) for one in both] == [0, 1]
    assert distances.least(distances.held([(_cells("gz"), False)])) == 2
    assert distances.least(distances.held(both)) == 0


def test_a_value_meeting_the_goal_is_returned_past_no_test_for_an_argument() -> None:
    """A field a search may test on its members is returned a step after its call, and one no such
    test is written of is not, whatever cells the arguments taking it would leave."""
    for given, left in (
        (_read("a", "gz", tested="gz"), 2),
        (_read("a", "gz"), NEVER),
        (_read("a", "az", tested="az"), NEVER),
        (_read("a", "g", tested="g"), 1),
    ):
        assert _least(Distances(_cells("g"), {"t": given}), "a") == left
    # The field beside it, which may fill an argument, still does.
    beside = {"t": _read("a", "bz", "gz", tested="gz"), "u": _read("b", "z", name="u")}
    distances = Distances(_cells("g"), beside)
    assert distances.along(distances.held([(_cells("a"), True)]), 3) == {"t", "u"}
    narrowing = {"t": _read("a", "gz"), "u": _read("ga", "b", name="u")}
    for loose in (False, True):
        assert _least(Distances(_cells("g"), narrowing, loose=loose), "a") == NEVER
        assert _least(Distances(_cells("g"), narrowing, loose=loose), "gz") == NEVER
    # A field whose members tell the goal's from the rest is what its tool reported past either.
    telling = narrowing | {"t": narrowing["t"]._replace(tells=[_cells("gz")])}
    for held, left in (("a", 2), ("gz", 1), ("g", 0), ("z", NEVER), ("gb", NEVER)):
        assert _least(Distances(_cells("g"), telling), held) == left


def test_a_field_a_key_test_opens_is_held_a_step_after_its_call() -> None:
    opened = _read("a")._replace(opened=[(_cells("g"), False)])
    assert _least(Distances(_cells("g"), {"t": opened}), "a") == 2
    meeting = opened._replace(opened=[(_cells("gz"), False)])
    assert _least(Distances(_cells("g"), {"t": meeting}), "a") == NEVER
    # One whose members a test may part from the goal's is held in it past that test.
    parted = opened._replace(opened=[(_cells("gz"), True)])
    assert _least(Distances(_cells("g"), {"t": parted}), "a") == 2
    apart = opened._replace(opened=[(_cells("z"), True)])
    assert _least(Distances(_cells("g"), {"t": apart}), "a") == NEVER
    # A field opened and then tested for another argument: the call, the tests and that call.
    last = _read("z", "g", name="last")
    assert _least(Distances(_cells("g"), {"t": meeting, "last": last}), "a") == 3
    # The field beside the one opened, which may fill an argument, still does.
    beside = _read("a", "bz")._replace(opened=[(_cells("gz"), True)])
    distances = Distances(_cells("g"), {"t": beside, "u": _read("b", "g", name="u")})
    assert distances.along(distances.held([(_cells("a"), True)]), 3) == {"t", "u"}


def _ruled(*moves: tuple[str, str, str], **more: Any) -> Policy:
    transitions = [{"from": source, "tool": tool, "to": to} for source, tool, to in moves]
    return read_policy(
        reached_part(
            {"name": "p", "initial": "s", "bad": ["bad"], "transitions": transitions} | more
        )
    )


def test_no_call_is_made_that_takes_a_policy_to_a_bad_state() -> None:
    """`last` is refused before `first`, so a path from the start makes both, and one from where
    `first` left the policy makes the other alone. A state left is held still, and what each
    policy reads is its own."""
    tools = {"first": _read("", "z", name="first"), "last": _read("", "g", name="last")}
    policy = _ruled(("s", "last", "bad"), ("s", "first", "t"))
    distances = Distances(_cells("g"), tools, [policy])
    assert [_least(distances, policed=(state,)) for state in "st"] == [2, 1]
    # No state stands for a value a call needs.
    needing = Distances(_cells("g"), {"last": _read("a", "g", name="last")}, [_ruled()])
    assert [_least(needing, held, policed=("s",)) for held in "az"] == [1, NEVER]
    assert _tools(distances, 2, policed=("s",)) == {"first"}
    assert _tools(distances, 1, policed=("t",)) == {"last"}
    never = _ruled(("s", "last", "bad"), ("t", "last", "bad"), ("s", "first", "t"))
    assert _least(Distances(_cells("g"), tools, [never]), policed=("s",)) == NEVER
    each = Distances(_cells("g"), tools, [policy, never])
    assert _least(each, policed=("t", "t")) == NEVER
    free = Distances(_cells("g"), tools, [policy, _ruled(("s", "first", "bad"))])
    assert [_least(free, policed=of) for of in (("s", "s"), ("t", "s"))] == [NEVER, 1]


def test_a_policy_s_own_instance_is_stepped_by_the_call_on_its_value() -> None:
    """With ``per``, a call is the event of the instance its value names: refused from the start
    on every value, it is on no path, where a call that may be another's event leaves one."""
    taking = _tool("last", {"x": A}, {})
    last = Tool(taking, needs=[_cells("a")], fields=[(_cells("g"), False)])
    policy = _ruled(("s", "last", "bad"), per="x")
    assert _least(Distances(_cells("g"), {"last": last}, [policy]), "a", policed=("s",)) == NEVER


def test_each_policy_is_left_in_a_state_it_may_end_in() -> None:
    """Of two policies owing their own answer, one settled settles nothing for the other."""
    tools = {name: _read("", "z", name=name) for name in ("one", "other")}
    owing = [_ruled(("s", name, "t"), pending=["s"]) for name in tools]
    distances = Distances(_cells("g"), tools, owing)
    states = (("t", "t"), ("t", "s"), ("s", "t"), ("s", "s"))
    assert [_least(distances, "g", policed=of) for of in states] == [0, 1, 1, 1]
    assert _tools(distances, 1, "g", policed=("t", "s")) == {"other"}


def test_a_path_ends_in_no_pending_state() -> None:
    """A value in the goal is returned once what a call left owed is answered."""
    tools = {"answer": _read("", "z", name="answer"), "call": _read("", "g", name="call")}
    owed = _ruled(("s", "call", "owed"), ("owed", "answer", "s"), pending=["owed"])
    distances = Distances(_cells("g"), tools, [owed])
    assert [_least(distances, "g", policed=(state,)) for state in ("s", "owed")] == [0, 1]
    assert _least(distances, policed=("s",)) == 1
    assert _tools(distances, 1, "g", policed=("owed",)) == {"answer"}


@pytest.mark.parametrize("per", [{}, {"per": "x"}], ids=["one-instance", "per-value"])
def test_a_state_a_result_decides_is_held_a_test_of_the_result_later(per: dict[str, str]) -> None:
    """`ask` leads to `yes` on one answer. The search tests the answer, a step, before it makes
    `act`, refused elsewhere, save where every answer of the tool is that one, and never makes it
    where none is."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["bad"],
            "transitions": [
                {"from": "s", "tool": "act", "to": "bad"},
                {
                    "from": "s",
                    "tool": "ask",
                    "to": "yes",
                    "result": {"properties": {"said": {"const": "yes"}}, "required": ["said"]},
                },
            ],
        }
        | per
    )
    act = _read("", "g", name="act")
    for said, left in ((["yes", "no"], 3), (["yes"], 2), (["no"], NEVER)):
        answered = _tool("ask", {}, {"said": {"enum": said}})
        ask = Tool(answered, needs=(), fields=[(_cells("z"), True)])
        distances = Distances(_cells("g"), {"ask": ask, "act": act}, [policy])
        assert _least(distances, policed=("s",)) == left


@pytest.mark.parametrize(
    ("answered", "depth"), [(False, 3), (True, 4)], ids=["by-the-call", "past-its-answer"]
)
def test_a_program_is_found_from_each_state_a_call_may_leave_a_policy_in(
    *, answered: bool, depth: int
) -> None:
    """`ask` leaves the policy in the state of the mode `get` gives it, and past an answer of `ok`
    in one after it, and `act` is allowed in one state alone. Whichever that is, the program is
    found within its own length, though the bound first cuts a longer way, from `aim`, and the
    search then leaves out each call it reads as too long."""
    modes = {"enum": ["a", "b"]}
    tools = {
        "act": _tool("act", {}, {"n": {"type": "integer"}}),
        "aim": _tool("aim", {"m": modes}, {"x": A}),
        "ask": _tool("ask", {"m": modes}, {"ok": {"type": "boolean"}}),
        "end": _tool("end", {"z": G}, {"n": {"type": "integer"}}),
        "read": _tool("read", {"x": A}, {"y": B}),
        "tell": _tool("tell", {"y": B}, {"z": G}),
    }
    ok = {"type": "object", "properties": {"ok": {"const": True}}, "required": ["ok"]}
    moves: list[dict[str, Any]] = []
    for mode in "ab":
        asked = {"type": "object", "properties": {"m": {"const": mode}}, "required": ["m"]}
        moves.append({"from": "s", "tool": "ask", "arguments": asked, "to": mode})
        if answered:
            moves.append({"from": mode, "tool": "ask", "result": ok, "to": f"{mode} ok"})
    states = sorted({"s", *(move["to"] for move in moves)})
    for mode in "ab":
        allowing = f"{mode} ok" if answered else mode
        refused = [
            {"from": state, "tool": "act", "to": "bad"} for state in states if state != allowing
        ]
        spec = {"name": "p", "initial": "s", "bad": ["bad"], "transitions": [*moves, *refused]}
        get = {"get": _tool("get", {}, {"m": {"enum": [mode]}})}
        task = read_task("t", {}, {"type": "integer"})
        found = plan(tools | get, task, depth=depth, policies=[read_policy(spec)])
        assert found.program is not None
        assert "act()" in render(found.program)


def test_the_tools_a_path_calls_are_those_of_every_path_of_as_many_steps() -> None:
    """`first` takes an a to a b, and `last` a b to the goal: the path from an a calls both, and
    from a b `last` alone. `aside` is on no path to the goal."""
    tools = {
        "aside": _read("a", "z", name="aside"),
        "first": _read("a", "b", name="first"),
        "last": _read("b", "g", name="last"),
    }
    distances = Distances(_cells("g"), tools, loose=True)
    held = {word: distances.held([(_cells(word), True)]) for word in "ab"}
    assert distances.along(held["a"], 2) == {"first", "last"}
    assert distances.along(held["a"], 1) == set()
    assert distances.along(held["b"], 1) == {"last"}
    assert distances.along(held["b"], 3) == {"last"}


def _returns(block: Block, asked: frozenset[Ref] = frozenset()) -> Iterator[tuple[Ref, bool]]:
    """Yield each value a path returns, with whether tests for arguments alone narrowed it."""
    for call in block.calls:
        if call.on_error is not None:
            yield from _returns(call.on_error, asked)
    end = block.end
    if isinstance(end, Return):
        yield end.ref, end.ref in asked
    elif isinstance(end, Branch):
        narrowed = asked | {end.ref} if end.tool else asked - {end.ref}
        yield from _returns(end.then, narrowed)
        yield from _returns(end.otherwise, narrowed)


def _opened(contract: Contract) -> Iterator[Slot]:
    """Yield each field a test of a key of the tool's result opens."""
    for opening in contract.optional():
        yield from opening.opened


def _callees(block: Block) -> Iterator[tuple[str, str]]:
    """Yield the name each call's result takes, with its tool."""
    for call in block.calls:
        yield call.result, call.tool
        if call.on_error is not None:
            yield from _callees(call.on_error)
    if isinstance(block.end, Branch):
        yield from _callees(block.end.then)
        yield from _callees(block.end.otherwise)


def _outcome(tools: dict[str, Contract], task: Task, program: Block, ref: Ref) -> bool:
    """Return whether ``ref`` lay in a goal before any test, or is a field listing the goal's."""
    given = [slot for slot in task.held.get(ref.variable, ()) if slot.path == ref.path]
    # The sides of a test may each bind one name, to calls of two tools.
    fields = [
        slot
        for result, tool in _callees(program)
        if result == ref.variable
        for slot in (*tools[tool].results, *_opened(tools[tool]))
        if slot.path == ref.path
    ]
    assert given or fields
    return any(slot.values.relation_to(task.goal) == "subset" for slot in (*given, *fields)) or any(
        slot.schema in (LISTED, MAYBE) for slot in fields
    )


def test_no_drawn_program_returns_a_value_a_test_for_an_argument_alone_puts_inside_the_goal() -> (
    None
):
    """Drawn as above, a value returned past a test for an argument lay inside a goal of the task
    before it, an input by its own schema and a field by its tool's, or is a field whose members
    tell the goal's."""
    drawn, counted = random.Random(1), Counter[bool]()
    for _ in range(600):
        planned = _drawn_plan(drawn)
        (tools, task), program = planned.args, planned().program
        for ref, tested in () if program is None else _returns(program):
            assert program is not None
            assert not tested or _outcome(tools, task, program, ref), render(program)
            counted[tested] += 1
    assert min(counted[True], counted[False]) > 0, counted


def test_a_loose_reading_holds_a_state_a_result_decides_at_once() -> None:
    """An error may come once the result was decided, so the block it runs starts from the state
    any result leads to, and calls `act` there with one step left past `ask`."""
    answered = _tool("ask", {}, {"said": {"enum": ["yes", "no"]}})
    ask = Tool(answered, needs=(), fields=[(_cells("z"), True)])
    yes = {"properties": {"said": {"const": "yes"}}, "required": ["said"]}
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["bad"],
            "transitions": [
                {"from": "s", "tool": "act", "to": "bad"},
                {"from": "s", "tool": "ask", "to": "yes", "result": yes},
            ],
        }
    )
    tools = {"ask": ask, "act": _read("", "g", name="act")}
    for loose, left in ((True, 2), (False, 3)):
        distances = Distances(_cells("g"), tools, [policy], loose=loose)
        assert _least(distances, policed=("s",)) == left
        assert distances.along(distances.held([], [{"s"}]), left) == {"ask", "act"}
        assert distances.along(distances.held([], [{"s"}]), left - 1) == set()
