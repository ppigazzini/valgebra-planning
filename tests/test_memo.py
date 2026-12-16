"""The search's failure memo against a search that reads no failure again."""

from __future__ import annotations

import itertools
from collections import Counter
from typing import Any
from unittest import mock

from valgebra_planning import planner
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.flows import read_flow
from valgebra_planning.mining import mine
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.program import render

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
    return read_contract(
        {
            "name": name,
            "annotations": {"readOnlyHint": reads},
            "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
            "outputSchema": {"type": "object", "properties": {"r": gives}, "required": ["r"]},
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
        policies = [read_policy(spec)]
        found = plan(TOOLS, task, depth=2, policies=policies)
        with mock.patch.object(planner._State, "signature", _forgetting):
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
            "bad": ["bad"],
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
            "bad": ["bad"],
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


def _bindings_left(search: Any, state: Any, depth: int) -> dict[Any, int]:
    """Return the bindings of each class of call a policy reads that ``state``'s values allow,
    less those made and at most ``depth``: every value a binding of each argument its cells
    meet, enumerated one by one."""
    made = state.calls_made(search.reads_calls())
    left = {}
    for name, slots in search.recalled_slots():
        choices = [
            [state.cells(constant)]
            if constant is not None
            else [cells for _, cells in search.held(state) if cells & taken]
            for _, constant, taken in slots
        ]
        args = [arg for arg, _, _ in slots]
        bindings = Counter(
            tuple(zip(args, picked, strict=True)) for picked in itertools.product(*choices)
        )
        for cells, many in bindings.items():
            if many > made[name, cells]:
                left[name, cells] = min(many - made[name, cells], depth)
    return left


def test_the_calls_a_state_may_still_make_are_the_bindings_its_values_allow_less_those_made() -> (
    None
):
    """`pair` takes any string and an `a` value, and the policy takes it four times: each count
    the memo compares holds, for each class of call, the bindings the state's values allow less
    those made, as an enumeration of every pair of values does. A `b` value fills no `v`, a class
    every binding of which was made is no call left, and two `a` values make four bindings."""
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
            "bad": ["bad"],
            "pending": ["s1", "s2", "s3"],
            "transitions": [
                {"from": f"s{at}", "tool": "pair", "to": f"s{at + 1}"} for at in range(4)
            ],
        }
    )
    available = planner._Search.available
    seen: list[tuple[dict[Any, int], dict[Any, int]]] = []

    def counted(search: Any, state: Any, depth: int) -> dict[Any, int]:
        found = available(search, state, depth)
        seen.append((found, _bindings_left(search, state, depth)))
        return found

    task = read_task("a goal", {"p": STARTS_A, "q": STARTS_B}, GOAL)
    with mock.patch.object(planner._Search, "available", counted):
        plan({"pair": pair, "w": reader}, task, depth=4, policies=[four], weak=False)
    assert seen
    assert [found for found, _ in seen] == [enumerated for _, enumerated in seen]
    assert any(many > 1 for found, _ in seen for many in found.values())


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
