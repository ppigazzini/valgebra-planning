"""Two values a state tells apart by their names alone are tried once, and no program is lost."""

from __future__ import annotations

import itertools
import random
from collections.abc import Mapping, Sequence
from typing import Any
from unittest import mock

import pytest

from valgebra_planning import _instances as instances
from valgebra_planning._search import _Search, _State
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.flows import Flow, read_flow
from valgebra_planning.mining import mine
from valgebra_planning.planner import Plan, plan
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import Ref, render

ID = {"type": "string", "format": "uuid"}
TEXT = {"type": "string"}
DONE = {"type": "integer", "minimum": 1}


def _record(fields: Mapping[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": dict(fields), "required": sorted(fields)}


def _tool(
    name: str,
    takes: Mapping[str, Any],
    gives: Mapping[str, Any],
    *,
    reads: bool = False,
    refuses: bool = False,
    mints: Sequence[str] = (),
) -> Contract:
    """Return a tool taking each of ``takes`` and returning each of ``gives``, formats asserted."""
    return read_contract(
        {
            "name": name,
            "inputSchema": _record(takes),
            "outputSchema": _record(gives),
            "annotations": {"readOnlyHint": reads},
        },
        assert_format=True,
        refuses=refuses,
        mints=mints,
    )


def _tools(*tools: Contract) -> dict[str, Contract]:
    return {tool.name: tool for tool in tools}


def _policy(name: str, *moves: tuple[str, str, str], **more: Any) -> Policy:
    """Return a policy from the first move's state, each move a state, a tool and a state."""
    transitions = [{"from": here, "tool": tool, "to": there} for here, tool, there in moves]
    bad = ["bad"] if any(there == "bad" for *_, there in moves) else []
    spec = {"name": name, "initial": moves[0][0], "bad": bad, "transitions": transitions}
    return read_policy(spec | more)


def _alone(_: _Search, state: _State) -> dict[Ref, tuple[object, int]]:
    """Return each value ``state`` holds as the one value of its class: no two are twins."""
    return {ref: (ref, 0) for ref, _ in state.refs}


def _text(found: Plan) -> str:
    assert found.program is not None, found.reason
    return render(found.program)


def _doors(spare: int) -> dict[str, Contract]:
    """Return tools opening a door past a yes, a request giving ``spare`` ids beside its own."""
    ids = {f"other{at}": ID for at in range(spare)}
    return _tools(
        _tool("ask", {"door": ID}, ids | {"request": ID}),
        _tool("grant", {"request": ID}, {"yes": {"type": "boolean"}}),
        _tool("open", {"door": ID, "request": ID}, {"count": DONE}),
    )


def test_the_values_a_result_gives_beside_the_one_used_cost_no_search() -> None:
    """A door opens once on a grant of its request, and two are owed, a call past the bound: a
    search grants the first id a request gives, and none of the others, however many."""
    order = _policy(
        "granted",
        ("s", "grant", "yes"),
        ("yes", "open", "used"),
        ("used", "open", "bad"),
        ("s", "open", "bad"),
        per="request",
    )
    owed = _policy("two doors", ("s", "open", "one"), ("one", "open", "two"), pending=["one"])
    task = read_task("two doors", {"mine": ID}, DONE, assert_format=True)

    def expanded(spare: int) -> int:
        found = plan(_doors(spare), task, depth=4, policies=[order, owed], weak=False)
        assert found.program is None
        return found.expanded

    counts = [expanded(spare) for spare in (1, 2, 4)]
    with mock.patch.object(_Search, "twins", _alone):
        every = expanded(4)
    assert len(set(counts)) == 1
    assert every > 2 * counts[0]


def test_a_value_in_other_cells_is_no_twin() -> None:
    """The policy lets `use` take a value of one form alone, the second `ask` gives."""
    kept = {"type": "string", "pattern": "^k"}
    tools = _tools(
        _tool("ask", {}, {"a": TEXT, "b": kept, "c": TEXT}), _tool("use", {"x": TEXT}, {"n": DONE})
    )
    only = {
        "name": "k alone",
        "initial": "s",
        "bad": ["bad"],
        "transitions": [
            {"from": "s", "tool": "use", "arguments": {"properties": {"x": kept}}, "to": "used"},
            {"from": "s", "tool": "use", "to": "bad"},
        ],
    }
    found = plan(tools, read_task("k", {}, DONE), depth=2, policies=[read_policy(only)])
    assert _text(found) == "c1 = ask()\nc2 = use(x=c1.b)\nreturn c2.n"


def test_a_value_of_another_result_is_no_twin() -> None:
    """`use` takes what `tell` returned, and `tell` follows `ask`, whose two values lie in the
    same cells as its own."""
    tools = _tools(
        _tool("ask", {}, {"a": ID, "b": ID}),
        _tool("tell", {}, {"a": ID}),
        _tool("use", {"x": ID}, {"n": DONE}),
    )
    flow = {
        "name": "told",
        "sources": ["tell"],
        "only": True,
        "sink": {"tool": "use", "argument": "x"},
    }
    asked = _policy("asked first", ("s", "ask", "asked"), ("s", "tell", "bad"))
    task = read_task("told", {}, DONE)
    found = plan(tools, task, depth=3, policies=[asked], flows=[read_flow(flow)])
    assert _text(found) == "c1 = ask()\nc2 = tell()\nc3 = use(x=c2.a)\nreturn c3.n"


def test_a_value_a_call_was_given_is_no_twin() -> None:
    """Two looks are owed, and one made on an id is not made again on it: the second takes the
    other id `ask` gave."""
    tools = _tools(
        _tool("ask", {}, {"a": ID, "b": ID}),
        _tool("look", {"k": ID}, {"n": DONE}, reads=True),
    )
    owed = _policy("two looks", ("s", "look", "one"), ("one", "look", "two"), pending=["one"])
    found = plan(tools, read_task("looked twice", {}, DONE), depth=3, policies=[owed])
    assert _text(found) == "c1 = ask()\nc2 = look(k=c1.a)\nc3 = look(k=c1.b)\nreturn c2.n"


@pytest.mark.parametrize("per", ["k", ["k", "m"]], ids=["one-name", "two"])
def test_a_value_an_instance_is_held_for_is_no_twin(per: str | list[str]) -> None:
    """A call that failed gave no result, and the policy holds an instance for the value it was
    given: `a` is no twin of `b` and `c`, which are each other's."""
    once = _policy("once", ("s", "use", "used"), ("used", "use", "bad"), per=per)
    free = _policy("free", ("s", "use", "s"))
    first, *others = (Ref("c1", (name,)) for name in "abc")
    held = instances.initial([once, free])
    assert held[0] is not None
    key = first if isinstance(per, str) else instances.Placed(0, first)
    told = held[0]._replace(resolved=frozenset({key}))
    cells = frozenset({1})
    state = _State(
        tuple((ref, cells) for ref in (first, *others)), frozenset(), 2, instances=(told, None)
    )
    search = mock.Mock(spec=_Search, last_twins=(None, {}), types=None, mints={})
    search.reported.return_value = False
    found = _Search.twins(search, state)
    assert [at for _, at in found.values()] == [0, 0, 1]
    assert found[others[0]][0] == found[others[1]][0] != found[first][0]


def test_each_value_has_its_own_place_in_its_class_read_once_a_state() -> None:
    """Of five values of one set, a call was given `d` and `e`, each then a class of its own."""
    refs = [Ref("c1", (name,)) for name in "abcde"]
    given = (("c2", (("x", refs[3]), ("y", refs[4]))),)
    held = tuple((ref, frozenset({1})) for ref in refs)
    state = _State(held, frozenset(), 3, given=given)
    search = mock.Mock(spec=_Search, last_twins=(None, {}), types=None, mints={})
    search.reported.return_value = False
    found = _Search.twins(search, state)
    assert [found[ref][1] for ref in refs] == [0, 1, 2, 0, 0]
    assert len({found[ref][0] for ref in refs}) == 3
    # The state asked last is read back, and another one is not read as it.
    assert _Search.twins(search, state) is found
    assert [*_Search.twins(search, state._replace(refs=held[:1]))] == refs[:1]


def test_a_value_past_a_twin_is_tested_for_an_argument() -> None:
    a, b, c = refs = [Ref("c1", (name,)) for name in "abc"]
    search = mock.Mock(spec=_Search, cut=0)
    search.twins.return_value = {a: (0, 0), b: (0, 1), c: (1, 0)}
    search.guarded.return_value = None
    state = mock.Mock(spec=_State, paired=True)
    use = _tool("use", {"x": TEXT}, {"n": DONE})
    assert _Search.tested(search, state, use, {"x": refs}, 3, weak=False) is None
    assert [call.args[2] for call in search.guarded.call_args_list] == [a, c]


def test_a_value_a_tool_mints_is_no_twin_of_one_it_does_not() -> None:
    """An id is used once and two uses are owed: `ask` gives a new one at each call at `b`, and
    may give at `a` the one it gave before."""
    tools = _tools(
        _tool("ask", {}, {"a": ID, "b": ID}, mints=["b"]),
        _tool("use", {"k": ID}, {"n": DONE}),
    )
    once = _policy("once", ("s", "use", "used"), ("used", "use", "bad"), per="k")
    owed = _policy("two uses", ("s", "use", "one"), ("one", "use", "two"), pending=["one"])
    found = plan(tools, read_task("used twice", {}, DONE), depth=4, policies=[once, owed])
    assert _text(found) == (
        "c1 = ask()\nc2 = ask()\nc3 = use(k=c1.b)\nc4 = use(k=c2.b)\nreturn c3.n"
    )


def test_a_value_the_mined_types_read_apart_is_no_twin() -> None:
    """The calls observed hand `look` the ids `ask` gives at `b` and at `c`, and never the one at
    `a`. Two looks are owed, and the one made on `b` is not made on it again."""
    tools = _tools(
        _tool("ask", {}, {"a": ID, "b": ID, "c": ID}),
        _tool("look", {"k": ID}, {"n": DONE}, reads=True),
    )
    calls = [
        {"tool": "ask", "arguments": {}, "result": {"a": "a-1", "b": "b-1", "c": "c-1"}},
        {"tool": "look", "arguments": {"k": "b-1"}, "result": {"n": 5000}},
        {"tool": "look", "arguments": {"k": "c-1"}, "result": {"n": 5001}},
    ]
    owed = _policy("two looks", ("s", "look", "one"), ("one", "look", "two"), pending=["one"])
    task = read_task("looked twice", {}, DONE)
    found = plan(tools, task, depth=3, policies=[owed], types=mine(calls, tools))
    assert _text(found) == "c1 = ask()\nc2 = look(k=c1.b)\nc3 = look(k=c1.c)\nreturn c2.n"


def test_a_field_whose_members_tell_the_goal_is_no_twin_of_one_listing_none() -> None:
    """`a` and `b` hold one set and `b` alone lists its members, so past a test of it a program
    returns `b` and never `a`. A return follows a `use`, which takes the goal's member, or an
    `other`, which takes the one beside it."""
    listed = {"a": {"type": "string", "pattern": "^(no|yes)$"}, "b": {"enum": ["no", "yes"]}}
    tools = _tools(
        _tool("ask", {}, listed),
        _tool("other", {"x": {"const": "no"}}, {"r": {"const": "yes"}}),
        _tool("use", {"x": {"const": "yes"}}, {"z": {"type": "null"}}),
    )
    owed = _policy("used", ("s", "use", "done"), ("s", "other", "done"), pending=["s"])
    found = plan(tools, read_task("a yes", {}, {"const": "yes"}), depth=3, policies=[owed])
    assert _text(found) == (
        "c1 = ask()\nif c1.b in other.x:\n    c2 = other(x=c1.b)\n    return c2.r\n"
        "else:\n    c2 = use(x=c1.b)\n    return c1.b"
    )


def test_a_value_is_tested_for_an_argument_once_among_its_twins() -> None:
    """`use` takes some of what each field of `ask`, or of an input, holds, and nothing takes the
    rest: a strong search within one test and one call tests the first field alone."""
    gives = dict.fromkeys("abc", TEXT)
    use = _tool("use", {"x": {"type": "string", "pattern": "^k"}}, {"n": DONE})
    asked, held = read_task("a k", {}, DONE), read_task("a k", {"p": _record(gives)}, DONE)
    for tools, task, depth, one in (
        (_tools(use, _tool("ask", {}, gives)), asked, 3, "c1.a"),
        (_tools(use), held, 2, "p.a"),
    ):
        with mock.patch.object(_Search, "guarded", autospec=True, return_value=None) as tested:
            assert plan(tools, task, depth=depth, weak=False).program is None
        assert {str(call.args[3]) for call in tested.call_args_list} == {one}


def test_a_search_no_two_values_of_which_are_alike_reads_no_twins() -> None:
    """Inputs, and results of two calls, lie in one set, and no input or result gives
    two values of it."""
    tools = _tools(
        _tool("ask", {}, {"a": ID, "n": DONE}),
        _tool("look", {"k": ID}, {"t": TEXT}, reads=True),
        _tool("part", {"k": {"type": "string", "pattern": "^k"}}, {"n": DONE}),
    )
    task = read_task(
        "none", {"p": ID, "q": ID, "r": TEXT, "s": TEXT}, {"const": "done"}, assert_format=True
    )
    with mock.patch.object(_Search, "twins", side_effect=AssertionError):
        assert plan(tools, task, depth=4, weak=False).program is None


def test_a_call_is_tried_with_as_many_values_beside_the_twins_of_the_first() -> None:
    """Twenty fields of `ask` are one another's twins, and the policy refuses each: the value `use`
    may take is within the bindings its bound allows, the twins being one."""
    kept = {"type": "string", "pattern": "^k"}
    gives = {f"a{at:02d}": TEXT for at in range(20)} | {"k": kept}
    tools = _tools(_tool("ask", {}, gives), _tool("use", {"x": TEXT}, {"n": DONE}))
    moves = [
        {"from": "s", "tool": "use", "arguments": {"properties": {"x": kept}}, "to": "used"},
        {"from": "s", "tool": "use", "to": "bad"},
    ]
    only = {"name": "k alone", "initial": "s", "bad": ["bad"], "transitions": moves}
    found = plan(tools, read_task("k", {}, DONE), depth=2, policies=[read_policy(only)])
    assert _text(found) == "c1 = ask()\nc2 = use(x=c1.k)\nreturn c2.n"


@pytest.mark.parametrize("sizes", [(3, 1), (2, 2), (4,), (1, 1, 1)])
@pytest.mark.parametrize("many", [1, 2, 3])
def test_one_way_to_take_the_values_is_kept_of_those_an_exchange_of_twins_makes(
    sizes: tuple[int, ...], many: int
) -> None:
    """Every way to take ``many`` values of classes of ``sizes``: of the ways the exchanges make of
    each other, `distinct` yields the first and no other, in their order."""
    classes = [[Ref(f"v{of}", (f"f{at}",)) for at in range(size)] for of, size in enumerate(sizes)]
    twins = {ref: (of, at) for of, refs in enumerate(classes) for at, ref in enumerate(refs)}
    refs = [ref for one in classes for ref in one]

    def first(picked: tuple[Ref, ...]) -> tuple[Ref, ...]:
        """Return the first way, in the order of ``refs``, an exchange makes of ``picked``."""
        ways = [
            tuple(dict(zip(refs, itertools.chain(*moved), strict=True))[ref] for ref in picked)
            for moved in itertools.product(*map(itertools.permutations, classes))
        ]
        return min(ways, key=lambda way: [refs.index(ref) for ref in way])

    expected = [way for way in itertools.product(refs, repeat=many) if first(way) == way]
    search = mock.Mock(spec=_Search, twins=lambda _: twins)
    assert [*_Search.distinct(search, mock.sentinel.state, [refs] * many)] == expected


def test_the_twins_past_the_values_a_call_takes_are_given_to_none() -> None:
    """A call of one value takes the first of a class, and no way to take the rest is built."""
    refs = [Ref("c1", (name,)) for name in "abcd"]
    search = mock.Mock(spec=_Search, twins=lambda _: {ref: (0, at) for at, ref in enumerate(refs)})
    with mock.patch("valgebra_planning._search._exchanged", side_effect=AssertionError):
        assert [*_Search.distinct(search, mock.sentinel.state, [refs])] == [(refs[0],)]


def _drawn(drawn: random.Random) -> tuple[dict[str, Contract], Any, list[Policy], list[Flow]]:
    """Return tools giving several values of few sets, with a task, policies and flow rules."""
    sets = [ID, ID, TEXT, DONE]
    names = ["t0", "t1", "t2"]
    takes = {name: drawn.sample("xy", drawn.choice([1, 2])) for name in names}
    tools = {}
    for name in names:
        reads = drawn.random() < 0.3
        fields = drawn.sample("abcd", drawn.choice([1, 2, 3]))
        gives = {one: drawn.choice(sets) for one in fields}
        tools[name] = _tool(
            name,
            {one: drawn.choice(sets) for one in takes[name]},
            gives,
            reads=reads,
            mints=[fields[0]] if drawn.random() < 0.3 and not reads else (),
        )
    policies = []
    for one in range(drawn.choice([0, 1, 2])):
        first, then = drawn.sample(names, 2)
        shared = sorted({*takes[first]} & {*takes[then]})
        held_per = drawn.choice([shared[0], shared]) if shared and drawn.random() < 0.7 else ""
        more: dict[str, Any] = {"per": held_per} if held_per else {}
        if drawn.random() < 0.3:
            more["pending"] = ["one"]
        moves = [("s", first, "one"), ("one", then, drawn.choice(["s", "two"])), ("s", then, "bad")]
        policies.append(_policy(f"p{one}", *moves, **more))
    flows = []
    if drawn.random() < 0.4:
        source, sink = drawn.sample(names, 2)
        spec: dict[str, Any] = {
            "name": "from one",
            "sources": [source],
            "only": True,
            "sink": {"tool": sink, "argument": takes[sink][0]},
        }
        shared = sorted({*takes[source]} & {*takes[sink]})
        if shared and drawn.random() < 0.5:
            spec["key"] = shared[0]
        flows.append(read_flow(spec))
    held = {"p": drawn.choice([ID, TEXT, _record({"a": ID, "b": ID})])}
    task = read_task("drawn", held, drawn.choice([DONE, ID]), assert_format=True)
    return tools, task, policies, flows


def test_a_plan_is_the_one_a_search_trying_every_value_finds() -> None:
    """Over drawn libraries, any tool answering with an error in some, a search that tries one of
    each class of twins finds the program one trying each value finds, and expands fewer states."""
    drawn = random.Random(0)
    found, apart, spent, every = 0, [], 0, 0
    for _ in range(400):
        tools, task, policies, flows = _drawn(drawn)
        rules: dict[str, Any] = {
            "depth": drawn.choice([3, 4]),
            "policies": policies,
            "flows": flows,
            "errors": drawn.random() < 0.3,
        }
        one = plan(tools, task, **rules)
        with mock.patch.object(_Search, "twins", _alone):
            other = plan(tools, task, **rules)
        if (one.program, one.strong) != (other.program, other.strong):
            apart.append((tools, task, rules))
        found += one.program is not None
        spent, every = spent + one.expanded, every + other.expanded
    assert apart == []
    assert found > 200
    assert spent < 0.95 * every
