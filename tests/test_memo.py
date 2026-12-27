"""The search's failure memo against a search that reads no failure again."""

from __future__ import annotations

import itertools
import random
from collections import Counter
from dataclasses import replace
from typing import Any
from unittest import mock

import pytest
from reached_part import reached_part

from valgebra_planning._instances import Instances
from valgebra_planning._search import _Search, _State
from valgebra_planning.cells import abstract
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.flows import read_flow
from valgebra_planning.mining import mine
from valgebra_planning.planner import plan, predicates
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import Ref, render

STARTS_A = {"type": "string", "pattern": "^a"}
STARTS_B = {"type": "string", "pattern": "^b"}
GOAL = {"type": "string", "pattern": "^g"}

#: One tool taking any string, which may act: a call made is not made again.
TOOLS = {
    "t": read_contract(
        {
            "name": "t",
            "inputSchema": {
                "type": "object",
                "properties": {"v": {"type": "string"}},
                "required": ["v"],
            },
            "outputSchema": {"type": "object", "properties": {"r": GOAL}, "required": ["r"]},
            "annotations": {"readOnlyHint": False, "idempotentHint": False},
        }
    )
}


def _transitions() -> list[dict[str, Any]]:
    """Return each transition on `t` between three states and a bad one, guarded or not."""
    found = []
    for source, target, guarded in itertools.product(["s0", "s1"], ["s1", "s2", "bad"], [0, 1]):
        transition: dict[str, Any] = {"from": source, "tool": "t", "to": target}
        if guarded:
            transition["arguments"] = {"properties": {"v": STARTS_A}}
        found.append(transition)
    return found


def _forgetting(*_: object, stale: bool) -> object:
    """Return a key no other state has, whatever ``stale`` says: no failure is read again."""
    del stale
    return object()


def _making(
    name: str, takes: dict[str, Any], gives: dict[str, Any], *, reads: bool = False
) -> Contract:
    """Return a tool taking each of ``takes`` and returning ``r``, in ``gives``."""
    return _giving(name, takes, {"r": gives}, reads=reads)


def _giving(
    name: str, takes: dict[str, Any], gives: dict[str, Any], *, reads: bool = False
) -> Contract:
    """Return a tool taking each of ``takes`` and returning each of ``gives``."""
    return read_contract(
        {
            "name": name,
            "annotations": {"readOnlyHint": reads},
            "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
            "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
        }
    )


def test_a_value_in_a_constant_s_cells_is_read_beside_it() -> None:
    """The task fixes what `make` takes, a constant no other argument takes. `make` returns a
    value of its set, which `use` takes: the state holding it is not the one before the call,
    where the search a step short of it failed."""
    made = {"type": "string", "pattern": "^b_"}
    tools = {"make": _making("make", {"y": made}, made), "use": _making("use", {"x": made}, GOAL)}
    task = read_task("made, then used", {}, GOAL, constants={"make": {"y": "b_2"}})
    found = plan(tools, task, depth=2)
    assert found.program is not None
    assert render(found.program) == "c1 = make(y='b_2')\nc2 = use(x=c1.r)\nreturn c2.r"
    assert (found.strong, found.reason) == (True, None)


def test_a_constant_is_no_fresh_value() -> None:
    """`use` takes a value `look` returned after `move`, which a policy has before it. The search
    tries `look` first: its value is stale past `move`, and the constant `move` takes fills
    nothing else, so that state holds no fresh value and the one `look` leaves after `move`
    holds one."""
    of = {"type": "string", "pattern": "^c_"}
    tools = {
        "look": _making("look", {}, of, reads=True),
        "move": _making("move", {"y": of}, {"type": "null"}),
        "use": _making("use", {"x": of}, GOAL),
    }
    moved = {
        "name": "move before use",
        "initial": "idle",
        "bad": ["bad"],
        "transitions": [
            {"from": "idle", "tool": "move", "to": "moved"},
            {"from": "idle", "tool": "use", "to": "bad"},
        ],
    }
    task = read_task("fresh", {}, GOAL, constants={"move": {"y": "c_1"}}, fresh={"use": ["x"]})
    found = plan(tools, task, depth=3, policies=[read_policy(moved)])
    assert found.program is not None
    assert render(found.program) == (
        "c1 = move(y='c_1')\nc2 = look()\nc3 = use(x=c2.r)\nreturn c3.r"
    )
    assert found.strong


def test_the_rules_read_no_origin_of_a_constant() -> None:
    """`use` takes one value `get` returned and one it did not. A constant comes from no tool, as
    `other`'s result comes from none of the rules' sources: the state holding that result beside
    `get`'s is not the one holding `get`'s alone, where the search a step short of it failed."""
    of = {"type": "string", "pattern": "^c_"}
    tools = {
        "get": _making("get", {}, of),
        "other": _making("other", {"y": of}, of),
        "use": _making("use", {"x": of, "z": of}, GOAL),
    }
    x, z = {"tool": "use", "argument": "x"}, {"tool": "use", "argument": "z"}
    flows = [
        read_flow({"name": "not from get", "sources": ["get"], "sink": x}),
        read_flow({"name": "from get", "sources": ["get"], "only": True, "sink": z}),
    ]
    task = read_task("one of each", {}, GOAL, constants={"other": {"y": "c_1"}})
    found = plan(tools, task, depth=3, flows=flows)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = get()\nc2 = other(y='c_1')\nc3 = use(x=c2.r, z=c1.r)\nreturn c3.r"
    )
    assert found.strong


def test_the_memo_finds_a_program_where_a_search_reading_no_failure_again_does() -> None:
    """Every policy of two transitions on `t`, pending or not, over two inputs of two sets named
    in either order: the memo reads a failure for a state only where no program leaves it, so
    each library plans a program, strong or weak, where the search keeping no failure does.
    Two states holding one set's cells after `t` on one value and on the other are two states
    where the policy reads which value `t` took last."""
    planned: list[bool] = []
    disagreeing = []
    for (first, second), pending, named in itertools.product(
        itertools.product(_transitions(), repeat=2), [(), ("s1",)], [("p", "q"), ("q", "p")]
    ):
        spec: dict[str, Any] = {
            "name": "two steps",
            "initial": "s0",
            "bad": ["bad"],
            "transitions": [first, second],
            "pending": list(pending),
        }
        sets = {"p": STARTS_A, "q": STARTS_B}
        task = read_task("a goal", {name: sets[name] for name in named}, GOAL)
        policies = [read_policy(reached_part(spec))]
        found = plan(TOOLS, task, depth=2, policies=policies)
        with mock.patch.object(_State, "signature", _forgetting):
            every = plan(TOOLS, task, depth=2, policies=policies)
        planned.append(found.program is not None)
        if (found.program is None, found.strong) != (every.program is None, every.strong):
            disagreeing.append((first, second, pending, named))
    assert disagreeing == []
    assert any(planned)
    assert not all(planned)


def test_a_value_read_after_an_action_fills_a_fresh_argument_one_before_does_not() -> None:
    """`t.v` is fresh, and `t` may act: after `t(v=p)`, `p` is stale, and a value `w` reads after
    it, of `p`'s set, fills `v` where `p` does not. A state holding that set both stale and fresh
    is one the policy's second step is reached from, and one holding it stale alone is not."""
    reader = read_contract(
        {
            "name": "w",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {"type": "object", "properties": {"o": STARTS_A}, "required": ["o"]},
            "annotations": {"readOnlyHint": True},
        }
    )
    stepped = read_policy(
        {
            "name": "a second step on an a value",
            "initial": "s0",
            "bad": [],
            "pending": ["s1"],
            "transitions": [
                {"from": "s0", "tool": "t", "to": "s1"},
                {
                    "from": "s1",
                    "tool": "t",
                    "to": "s2",
                    "arguments": {"properties": {"v": STARTS_A}},
                },
            ],
        }
    )
    task = read_task("a goal", {"p": STARTS_A, "q": STARTS_B}, GOAL, fresh={"t": ["v"]})
    found = plan(TOOLS | {"w": reader}, task, depth=3, policies=[stepped], weak=False)
    assert found.program is not None
    assert render(found.program) == "c1 = t(v=p)\nc2 = w()\nc3 = t(v=c2.o)\nreturn c1.r"


def test_a_second_value_of_a_set_a_call_was_made_on_lets_the_call_be_made_again() -> None:
    """The policy takes `t` on an `a` value twice, and `t` is not made again on one value: `w`
    reads a second. A state holding two `a` values, `t` made on one, is one the second step is
    reached from, and one holding one, `t` made on it, is not."""
    reader = read_contract(
        {
            "name": "w",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {"type": "object", "properties": {"o": STARTS_A}, "required": ["o"]},
            "annotations": {"readOnlyHint": True},
        }
    )
    twice = read_policy(
        {
            "name": "two steps on an a value",
            "initial": "s0",
            "bad": [],
            "pending": ["s0", "s1"],
            "transitions": [
                {
                    "from": "s0",
                    "tool": "t",
                    "to": "s1",
                    "arguments": {"properties": {"v": STARTS_A}},
                },
                {
                    "from": "s1",
                    "tool": "t",
                    "to": "s2",
                    "arguments": {"properties": {"v": STARTS_A}},
                },
            ],
        }
    )
    task = read_task("a goal", {"p": STARTS_A, "q": STARTS_B}, GOAL)
    found = plan(TOOLS | {"w": reader}, task, depth=3, policies=[twice], weak=False)
    assert found.program is not None
    assert render(found.program) == "c1 = t(v=p)\nc2 = w()\nc3 = t(v=c2.o)\nreturn c1.r"


def test_a_failure_past_an_error_answers_no_state_the_failed_call_is_open_to() -> None:
    """Any tool may answer with an error, and one that did is not called on the value again. Where
    `first` did and `q` is no `other`'s, `turn` gives `p` the form `other` takes. The search below
    `turn`'s own error finds no program for the same values: that failure is none of this state's,
    where `turn` is yet to be called."""
    tools = {
        "first": _making("first", {"x": STARTS_B}, GOAL),
        "other": _making("other", {"x": STARTS_A}, GOAL),
        "turn": _making("turn", {"x": STARTS_B}, STARTS_A),
    }
    held = {"p": STARTS_B, "q": {"type": "string", "pattern": "^[ab]"}}
    found = plan(tools, read_task("any of three", held, GOAL), depth=4, errors=True)
    assert found.program is not None
    text = render(found.program)
    assert text.startswith("try:\n    c1 = first(x=p)\nexcept ToolError:\n    if q in other.x:\n")
    assert "    else:\n        try:\n            c1 = turn(x=p)\n" in text
    assert [gap.ref for gap in found.uncovered] == ["q", "p", "c1.r"]


class _Unread(dict[Any, Any]):
    """A memo no failure is read from."""

    def get(self, key: object, default: Any = None) -> Any:
        del key
        return default


def test_every_failure_read_again_is_one_a_search_reading_none_comes_to(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drawn tools over two forms and the goal, any of which may answer with an error, some under
    a policy, some of one a value told apart: where the memo answers a state, a search from it that
    reads no failure finds no program either."""
    kinds = [STARTS_A, STARTS_B, {"type": "string", "pattern": "^[ab]"}, GOAL]
    solve, answered = _Search.solve, Counter[bool]()

    def audited(self: Any, state: Any, depth: int, *, weak: bool) -> Any:
        before = self.expanded
        found = solve(self, state, depth, weak=weak)
        if found is None and depth and self.expanded == before and type(self.failed) is dict:
            # Once a path is cut, whether another is says nothing new.
            fresh = replace(self, failed=_Unread(), cut=1)
            answered[solve(fresh, state, depth, weak=weak) is None] += 1
        return found

    monkeypatch.setattr(_Search, "solve", audited)
    drawn = random.Random(0)
    for _ in range(300):
        names = [f"t{at}" for at in range(3)]
        tools = {
            name: _making(name, {"x": drawn.choice(kinds[:3])}, drawn.choice(kinds))
            for name in names
        }
        held = {name: drawn.choice(kinds[:3]) for name in ("p", "q")[: drawn.choice([1, 2])]}
        policies = []
        if drawn.random() < 0.6:
            moves = [
                {"from": drawn.choice("st"), "tool": drawn.choice(names), "to": to}
                for to in drawn.sample(["s", "t", "u", "bad"], 3)
            ]
            spec = {"name": "p", "initial": "s", "bad": ["bad"], "transitions": moves}
            if drawn.random() < 0.4:
                spec["per"] = "x"
            if drawn.random() < 0.3:
                spec["pending"] = ["t"]
            policies.append(read_policy(reached_part(spec)))
        task = read_task("drawn", held, GOAL)
        plan(tools, task, depth=drawn.choice([3, 4]), policies=policies, errors=True)
    assert answered.keys() == {True}
    assert answered[True] > 500


def _bindings_left(search: Any, state: Any, depth: int, leading: Any) -> dict[Any, int]:
    """Return the bindings of each class of call a policy reads that ``state``'s values allow,
    less those made and at most ``depth``: every value a binding of each argument its cells
    meet, enumerated one by one, of the tools in ``leading``. Beside them is the kind of each
    value an instance is held for, under no tool."""
    kinds = state.kinds()
    made = state.calls_made(search.reads_calls(), kinds)
    told = {ref for ones in state.instances if ones is not None for ref in ones.resolved}
    left: dict[Any, int] = {(None, kinds[ref]): 1 for ref in told}
    for name, _, slots in search.recalled_slots():
        if name not in leading:
            continue
        choices = [
            [kinds[constant]]
            if constant is not None
            else [kinds[ref] for ref, cells in search.held(state) if cells & taken]
            for _, constant, taken in slots
        ]
        args = [arg for arg, _, _ in slots]
        bindings = Counter(
            tuple(zip(args, picked, strict=True)) for picked in itertools.product(*choices)
        )
        for given, many in bindings.items():
            if many > (before := made.get((name, given), 0)):
                left[name, given] = min(many - before, depth)
    return left


def test_a_call_on_a_value_told_apart_is_like_no_call_on_another() -> None:
    """Told apart by the object, `use` follows `lift` on an object `lift` or `pull` took first. With
    two steps left, a state where `lift` took the first of three objects may lift the other two,
    and one where `pull` took it may lift it too: as many calls on the one set the three lie in,
    and only the second lifts the object a call has taken. The failure of the first is no failure
    of the second, whose program is found."""
    tools = {
        name: _making(name, {"x": STARTS_A}, gives)
        for name, gives in (("lift", {"type": "null"}), ("pull", {"type": "null"}), ("use", GOAL))
    }
    twice = {
        "name": "lifted last",
        "initial": "s",
        "bad": ["bad"],
        "per": "x",
        "transitions": [
            {"from": "s", "tool": "lift", "to": "taken"},
            {"from": "s", "tool": "pull", "to": "taken"},
            {"from": "taken", "tool": "lift", "to": "up"},
            {"from": "s", "tool": "use", "to": "bad"},
            {"from": "taken", "tool": "use", "to": "bad"},
        ],
    }
    task = read_task("one used", {"p": STARTS_A, "q": STARTS_A, "r": STARTS_A}, GOAL)
    found = plan(tools, task, depth=3, policies=[read_policy(twice)])
    assert found.program is not None
    assert render(found.program) == "c1 = pull(x=p)\nc2 = lift(x=p)\nc3 = use(x=p)\nreturn c3.r"
    assert found.strong


def _counting(tool: str, before: str) -> Policy:
    """Return a policy under which ``before`` is called once ``tool`` was called twice."""
    counts = [{"from": f"s{at}", "tool": tool, "to": f"s{at + 1}"} for at in range(2)]
    early = [{"from": f"s{at}", "tool": before, "to": "bad"} for at in range(2)]
    spec = {"name": "two first", "initial": "s0", "bad": ["bad"], "transitions": counts + early}
    return read_policy(spec)


def test_a_value_more_than_a_failure_held_is_one_more_to_call_on() -> None:
    """`use` follows two calls of `lift`, and each read gives the key both take; `get` returns an
    object too. The search below `about` lifts the one object it holds, told apart from then on,
    and has no other: that failure is no failure of the state `get` leaves, which lifts two."""
    nothing, key = {"type": "null"}, {"type": "string", "pattern": "^k_"}
    tools = {
        "about": _giving("about", {}, {"k": key}),
        "drop": _making("drop", {"x": STARTS_A}, nothing),
        "get": _giving("get", {}, {"k": key, "o": STARTS_A}),
        "lift": _making("lift", {"x": STARTS_A, "k": key}, nothing),
        "use": _making("use", {"k": key}, GOAL),
    }
    dropped = {
        "name": "a lifted object is not dropped",
        "initial": "down",
        "bad": ["bad"],
        "per": "x",
        "transitions": [
            {"from": "down", "tool": "lift", "to": "up"},
            {"from": "up", "tool": "drop", "to": "bad"},
        ],
    }
    policies = [_counting("lift", "use"), read_policy(dropped)]
    found = plan(tools, read_task("two lifted", {"p": STARTS_A}, GOAL), depth=4, policies=policies)
    assert found.program is not None
    assert render(found.program) == (
        "c1 = get()\nc2 = lift(x=p, k=c1.k)\nc3 = lift(x=c1.o, k=c1.k)\nc4 = use(k=c1.k)\n"
        "return c4.r"
    )
    assert found.strong


def test_a_value_told_apart_is_read_with_the_set_it_lies_in() -> None:
    """`use` takes an `a` value `lift` never took, and follows a `lift`, which returns an `a` and a
    `b`. A test on `p` leaves it an `a`, one value with what `lift` returns for all valgebra knows,
    or a `b`, which is none. Each side holds an `a` and a `b` once `p` is lifted: the failure of the
    first is no failure of the second, whose program is found."""
    either = {"type": "string", "pattern": "^[ab]"}
    tools = {
        "lift": _giving("lift", {"x": either}, {"a": STARTS_A, "b": STARTS_B}),
        "use": _making("use", {"x": STARTS_A}, GOAL),
    }
    lifted = {
        "name": "a lifted object is not used",
        "initial": "down",
        "bad": ["bad"],
        "per": "x",
        "transitions": [
            {"from": "down", "tool": "lift", "to": "up"},
            {"from": "up", "tool": "use", "to": "bad"},
        ],
    }
    after = {
        "name": "a use follows a lift",
        "initial": "none",
        "bad": ["bad"],
        "transitions": [
            {"from": "none", "tool": "lift", "to": "one"},
            {"from": "none", "tool": "use", "to": "bad"},
        ],
    }
    policies = [read_policy(lifted), read_policy(after)]
    found = plan(tools, read_task("one used", {"p": either}, GOAL), depth=3, policies=policies)
    assert found.program is not None
    assert render(found.program) == (
        "if p in use.x:\n    stop(p)\nelse:\n    c1 = lift(x=p)\n    c2 = use(x=c1.a)\n"
        "    return c2.r"
    )


def test_a_value_a_test_narrowed_is_no_other_value_of_the_set_it_left() -> None:
    """`use` follows two calls of `lift`, which takes an `a` value; `about` returns one value that
    may be one, and `get` two. The search below `about` tests its value and lifts it, and holds
    no other: that failure is no failure of the state `get` leaves, which tests and lifts two."""
    either = {"type": "string", "pattern": "^[ab]_"}
    tools = {
        "about": _giving("about", {}, {"m": either}),
        "get": _giving("get", {}, {"m": either, "o": either}),
        "lift": _making("lift", {"x": STARTS_A}, {"type": "null"}),
        "other": _making("other", {"y": STARTS_B}, GOAL),
        "use": _making("use", {"y": either}, GOAL),
    }
    policies = [_counting("lift", "use")]
    found = plan(tools, read_task("two lifted", {}, GOAL), depth=6, policies=policies)
    assert found.program is not None
    assert "if c1.m in lift.x:\n    if c1.o in lift.x:\n" in render(found.program)
    assert found.strong


def test_the_calls_a_state_may_still_make_are_the_bindings_its_values_allow_less_those_made() -> (
    None
):
    """`pair` takes any string and an `a` value, and the policy takes it four times: each count
    the memo compares holds, for each class of call, the bindings the state's values allow less
    those made, as an enumeration of every pair of values does. A `b` value fills no `v`, a class
    every binding of which was made is no call left, and two `a` values make four bindings. With
    `u` fixed to an `a` value, `u` takes that one alone and `v` never takes it, and a call made on
    it is counted as one on it where a policy tells the values of `u` apart."""
    pair = read_contract(
        {
            "name": "pair",
            "inputSchema": {
                "type": "object",
                "properties": {"u": {"type": "string"}, "v": STARTS_A},
                "required": ["u", "v"],
            },
            "outputSchema": {"type": "object", "properties": {"r": GOAL}, "required": ["r"]},
            "annotations": {"readOnlyHint": False, "idempotentHint": False},
        }
    )
    reader = read_contract(
        {
            "name": "w",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {"type": "object", "properties": {"o": STARTS_A}, "required": ["o"]},
            "annotations": {"readOnlyHint": True},
        }
    )
    four = read_policy(
        {
            "name": "four pairs",
            "initial": "s0",
            "bad": [],
            "pending": ["s1", "s2", "s3"],
            "transitions": [
                {"from": f"s{at}", "tool": "pair", "to": f"s{at + 1}"} for at in range(4)
            ],
        }
    )
    available = _Search.available
    seen: list[tuple[dict[Any, int], dict[Any, int]]] = []

    def counted(search: Any, state: Any, depth: int, leading: Any) -> dict[Any, int]:
        found = available(search, state, depth, leading)
        seen.append((found, _bindings_left(search, state, depth, leading)))
        return found

    apart = read_policy(
        {
            "name": "no read once a value is paired",
            "initial": "s",
            "bad": ["bad"],
            "per": "u",
            "transitions": [
                {"from": "s", "tool": "pair", "to": "t"},
                {"from": "t", "tool": "w", "to": "bad"},
            ],
        }
    )
    one = {"pair": {"u": "a_one"}}
    for fixed, policies in (
        (None, [four]),
        (one, [four]),
        (None, [four, apart]),
        (one, [four, apart]),
    ):
        seen.clear()
        task = read_task("a goal", {"p": STARTS_A, "q": STARTS_B}, GOAL, constants=fixed)
        with mock.patch.object(_Search, "available", counted):
            plan({"pair": pair, "w": reader}, task, depth=4, policies=policies, weak=False)
        assert seen
        assert [found for found, _ in seen] == [enumerated for _, enumerated in seen]
        assert any(many > 1 for found, _ in seen for many in found.values())


def test_the_calls_left_are_counted_once_for_states_alike_in_what_they_are_counted_of() -> None:
    """A state holding other names is read off the count kept for one holding as many values of
    each kind. One that holds a value more, made a call, tells its constant apart, has fewer steps
    left or may call fewer tools is counted on its own, as a search that kept no count does."""
    tools = {name: _making(name, {"u": STARTS_A, "v": STARTS_A}, GOAL) for name in ("one", "two")}
    steps = [{"from": "s", "tool": "one", "to": "t"}, {"from": "t", "tool": "two", "to": "s"}]
    rule = read_policy({"name": "in turn", "initial": "s", "bad": [], "transitions": steps})
    task = read_task("n", {"p": STARTS_A}, GOAL)
    abstraction = abstract(predicates(tools, task, [rule]))
    fixed = Ref("constant:0")

    def searching() -> _Search:
        return _Search(
            tools,
            abstraction,
            frozenset(),
            policies=(rule,),
            fixed={("one", "u"): fixed},
            literals={fixed: "a_1"},
        )

    kept = searching()
    cells = kept.taken(tools["one"], tools["one"].arguments[0])

    def holding(*names: str, **more: Any) -> _State:
        refs = tuple((ref, cells) for ref in (fixed, *map(Ref, names)))
        return _State(refs, more.pop("made", frozenset()), 1, **more)

    call, other = (("one", (("u", fixed), ("v", Ref(name)))) for name in ("p", "q"))
    told = (Instances(frozenset({"s"}), resolved=frozenset({fixed})),)
    asked: list[tuple[_State, int, set[str]]] = [
        (holding("p", "q"), 3, {"one", "two"}),
        (holding("x", "y"), 3, {"one", "two"}),
        (holding("p", "q", "r"), 3, {"one", "two"}),
        (holding("p", "q", made=frozenset({call})), 3, {"one", "two"}),
        (holding("p", "q", instances=told), 3, {"one", "two"}),
        (holding("p", "q"), 1, {"one", "two"}),
        (holding("p", "q"), 3, {"one"}),
        (holding("p", "q", made=frozenset({call, other})), 3, {"one", "two"}),
    ]
    with mock.patch.object(_Search, "counting", autospec=True, side_effect=_Search.counting) as run:
        found = [kept.available(*one) for one in asked]
    assert run.call_count == len(asked) - 1
    assert found[0] is found[1]
    assert found == [searching().available(*one) for one in asked]
    assert len({frozenset(left.items()) for left in found}) == len(asked) - 1
    # `one` was called on each of the two values already, and the constant fills its `u` alone.
    assert {tool for tool, _ in found[0]} == {"one", "two"}
    assert {tool for tool, _ in found[-1]} == {"two"}


def test_a_mining_typing_no_value_keys_each_failure_as_no_mining_does() -> None:
    """`a` and `b` each return a `v` that `c` takes, and no observation types one: `agree` reads
    two untyped results alike, whichever tool returned them, so a state holding `a`'s `v` fails
    where one holding `b`'s does, and the search under an empty mining expands the states the
    search under none does."""

    def named(key: str) -> dict[str, Any]:
        return {"type": "string", "pattern": f"^{key}_[0-9]+$"}

    def passing(name: str, takes: str, gives: str) -> Contract:
        return read_contract(
            {
                "name": name,
                "inputSchema": {
                    "type": "object",
                    "properties": {takes: named(takes)},
                    "required": [takes],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {gives: named(gives)},
                    "required": [gives],
                },
                "annotations": {"readOnlyHint": True},
            }
        )

    steps = (("a", "x", "v"), ("b", "x", "v"), ("c", "v", "w"), ("d", "w", "g"))
    tools = {name: passing(name, takes, gives) for name, takes, gives in steps}
    task = read_task("g", {"x": named("x")}, named("g"))
    for depth in (2, 3):
        bare = plan(tools, task, depth=depth)
        mined = plan(tools, task, depth=depth, types=mine([], tools))
        assert (mined.program, mined.expanded) == (bare.program, bare.expanded)
