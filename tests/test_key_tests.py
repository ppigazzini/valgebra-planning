"""A key a record of a result may lack is tested, and what the test shows is read."""

from __future__ import annotations

import random
import textwrap
from typing import Any

import pytest

from valgebra_planning import _ranking
from valgebra_planning._search import _holding, _Search, _State
from valgebra_planning._valgebra import Compiler
from valgebra_planning.cells import abstract
from valgebra_planning.contracts import Contract, compiled, read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.flows import read_flow
from valgebra_planning.planner import Plan, _uncovered, plan, predicates
from valgebra_planning.program import Block, Branch, Call, Ref, Return, Stop, render
from valgebra_planning.verify import verify

COUNT = {"type": "integer"}
OPEN, SHUT = {"const": "open"}, {"const": "shut"}


def _record(properties: dict[str, Any], *required: str) -> dict[str, Any]:
    """Return a closed record holding ``properties`` and requiring each of ``required``."""
    return {
        "type": "object",
        "properties": properties,
        "required": [*required],
        "additionalProperties": False,
    }


def _tool(name: str, output: dict[str, Any], **takes: dict[str, Any]) -> Contract:
    """Return a tool requiring each argument of ``takes`` and returning ``output``."""
    return read_contract(
        {"name": name, "inputSchema": _record(takes, *takes), "outputSchema": output}
    )


def _planned(tools: list[Contract], goal: dict[str, Any], **given: Any) -> Plan:
    """Return the plan of a task holding nothing, its program proven and read back alike."""
    named, task = {tool.name: tool for tool in tools}, read_task("t", {}, goal)
    found = plan(named, task, **given)
    if found.program is not None:
        checked = verify(found.program, named, task)
        assert checked.verified
        assert [(gap.where, gap.ref) for gap in checked.gaps] == [
            (gap.where, gap.ref) for gap in found.uncovered
        ]
        assert critique(render(found.program), named, task).verification.verified
    return found


def _rendered(found: Plan) -> str:
    """Return the program of a plan as written."""
    assert found.program is not None, found.reason
    return render(found.program)


def _kind(letter: str) -> dict[str, Any]:
    """Return the names a letter begins, apart from every other letter's."""
    return {"type": "string", "pattern": f"^{letter}[0-9]+$"}


DONE = _record({"done": OPEN}, "done")


def _tested(tests: list[tuple[str, str]], returned: str) -> str:
    """Return the program testing each key of a record in turn, a stop on the record each lacks."""
    written = f"return {returned}"
    for key, record in reversed(tests):
        inner = written.replace("\n", "\n    ")
        written = f'if "{key}" in {record}:\n    {inner}\nelse:\n    stop({record})'
    return f"c1 = f()\n{written}"


@pytest.mark.parametrize(
    ("output", "tests", "returned"),
    [
        (_record({"a": COUNT}), [("a", "c1")], "c1.a"),
        (_record({"r": _record({"a": COUNT}, "a")}), [("r", "c1")], "c1.r.a"),
        (_record({"r": _record({"a": COUNT})}, "r"), [("a", "c1.r")], "c1.r.a"),
        (
            _record({"r": _record({"s": _record({"a": COUNT}, "a")}, "s")}),
            [("r", "c1")],
            "c1.r.s.a",
        ),
        (_record({"r": _record({"a": COUNT})}), [("r", "c1"), ("a", "c1.r")], "c1.r.a"),
        (
            _record({"r": _record({"s": _record({"a": COUNT})})}),
            [("r", "c1"), ("s", "c1.r"), ("a", "c1.r.s")],
            "c1.r.s.a",
        ),
    ],
    ids=["a?", "r?.a", "r.a?", "r?.s.a", "r?.a?", "r?.s?.a?"],
)
def test_a_field_is_read_under_a_test_of_each_key_on_the_way_a_record_may_lack(
    output: dict[str, Any], tests: list[tuple[str, str]], returned: str
) -> None:
    """A test shows the field and each field it guarantees, so only a key a record may lack is
    tested, on the record that may lack it, and each other side stops on that record."""
    found = _planned([_tool("f", output)], COUNT, depth=1 + len(tests))
    assert _rendered(found) == _tested(tests, returned)
    assert not found.strong
    # The call and each test are a step, and a bound of one fewer cuts the path, once.
    short = _planned([_tool("f", output)], COUNT, depth=len(tests))
    assert short.program is None
    assert short.cut == 1
    assert [(gap.ref, gap.lacks) for gap in found.uncovered] == [
        (record, key) for key, record in reversed(tests)
    ]
    for gap in found.uncovered:
        assert gap.examples
        assert all(gap.lacks not in shown for shown in gap.examples)


def test_each_pass_of_a_weak_search_counts_the_paths_its_bound_cuts() -> None:
    """With the call the one step, the pass writing one test cuts the path past the call, and the
    pass writing as many as it needs cuts the two it needs, then the path past the call."""
    found = _planned([_tool("f", _record({"r": _record({"a": COUNT})}))], COUNT, depth=1)
    assert (found.program, found.cut) == (None, 3)


def test_a_field_a_key_test_shows_is_tested_on_its_members() -> None:
    state = {"enum": ["open", "lost"]}
    for output, opened, field in (
        (_record({"state": state}), "state", "c1.state"),
        (_record({"r": _record({"state": state}, "state")}), "r", "c1.r.state"),
    ):
        goal = {"enum": ["open", "shut"]}
        assert _planned([_tool("f", output)], goal, depth=2).program is None
        found = _planned([_tool("f", output)], goal, depth=3)
        assert _rendered(found) == (
            f"c1 = f()\nif \"{opened}\" in c1:\n    if {field} in ('open',):\n"
            f"        return {field}\n    else:\n        stop({field})\nelse:\n    stop(c1)"
        )


def test_a_field_inside_the_goal_is_returned_past_the_tests_before_another_is_tested() -> None:
    fields = _record({"m": {"enum": ["open", "lost"]}, "z": OPEN}, "m", "z")
    found = _planned([_tool("f", _record({"r": _record({"s": fields})}))], OPEN)
    assert _rendered(found) == _tested([("r", "c1"), ("s", "c1.r")], "c1.r.s.z")
    # A test of `v.y.x` into the goal, with `u.y.z` returned where it fails, takes a test more
    # than the bound holds, where `u.y.z` returned past its own tests fits.
    ab, bc = {"enum": ["a", "b"]}, {"enum": ["b", "c"]}
    held = {"u": _record({"y": _record({"z": ab})}), "v": _record({"y": _record({"x": bc})}, "y")}
    found = _planned([_tool("f", _record(held))], ab, depth=5)
    assert _rendered(found) == _tested([("u", "c1"), ("y", "c1.u"), ("z", "c1.u.y")], "c1.u.y.z")


def test_a_key_opening_a_value_inside_the_goal_is_tested_before_one_that_leads_on() -> None:
    """`a`, `b` and `z` meet the goal and `z` lies in it. Where `z` is not there, nothing takes
    what `a` may hold beside the goal, so `b` is tested, and `h` takes what it may: on the side
    lacking `z` as on a result without it."""
    kept, done = {"const": "kept"}, _record({"done": OPEN}, "done")
    tools = {"h": _tool("h", done, p=kept)}
    # The input `h` would take is none of `f`'s, so the rule leaves `h` what `f` gave alone.
    sink = {"tool": "h", "argument": "p"}
    rule = read_flow({"name": "r", "sources": ["f"], "sink": sink, "only": True})
    task = read_task("t", {"i": kept}, OPEN)
    fields = {"a": {"enum": ["open", "lost"]}, "b": {"enum": ["open", "kept"]}}
    led = (
        'c1 = f()\nif "b" in c1:\n    if c1.b in h.p:\n        c2 = h(p=c1.b)\n'
        "        return c2.done\n    else:\n        return c1.b\nelse:\n    stop(c1)"
    )
    past = textwrap.indent(led.removeprefix("c1 = f()\n"), "    ")
    lacking = f'c1 = f()\nif "z" in c1:\n    return c1.z\nelse:\n{past}'
    for more, written in (({}, led), ({"z": OPEN}, lacking)):
        tools["f"] = _tool("f", _record(fields | more))
        found = plan(tools, task, flows=[rule])
        assert _rendered(found) == written
        assert found.program is not None
        assert verify(found.program, tools, task, flows=[rule]).verified


def test_no_call_an_implicit_rule_holds_is_made_past_a_test_of_two_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tests carry what `f` answered into the branch they open, so `h`, whose `n` an implicit
    rule keeps from `f`'s influence, is called there by no program."""
    kept = {"const": "kept"}
    either = {"type": "string", "pattern": "^(open|kept)$"}
    tools = {
        "f": _tool("f", _record({"r": _record({"b": either})})),
        "h": _tool("h", _record({"done": OPEN}, "done"), p=kept, n=COUNT),
    }
    sink = {"tool": "h", "argument": "n"}
    only = read_flow(
        {"name": "o", "sources": ["f"], "sink": sink | {"argument": "p"}, "only": True}
    )
    task = read_task("t", {"i": kept, "n": COUNT}, OPEN)
    # The call, the two keys, the test of `b` for `h` and its call are the five steps.
    assert plan(tools, task, flows=[only], depth=4).program is None
    found = plan(tools, task, flows=[only], depth=5)
    assert "h(p=c1.r.b, n=n)" in _rendered(found)
    implicit = read_flow({"name": "r", "sources": ["f"], "sink": sink, "implicit": True})
    solve, searched = _Search.solve, []

    def marked(self: _Search, state: _State, *args: Any, **given: Any) -> Any:
        if any(ref.variable == "c1" and ref.path for ref, _ in state.refs):
            searched.append(state.tested)
        return solve(self, state, *args, **given)

    monkeypatch.setattr(_Search, "solve", marked)
    assert plan(tools, task, flows=[only, implicit], depth=8).program is None
    assert searched
    assert all(tested == {"f"} for tested in searched)


def test_no_call_an_implicit_rule_holds_is_made_on_either_side_of_a_strong_key_test() -> None:
    """Each result of `f` holds `a` or `b`, and either side calls `h` on the one it holds. The side
    that runs carries what `f` answered, so where an implicit rule keeps `h`'s `n` from it, no
    program is strong."""
    kept = {"const": "kept"}
    either = _record({"a": kept, "b": kept}) | {"anyOf": [{"required": ["a"]}, {"required": ["b"]}]}
    tools = {
        "f": _tool("f", either),
        "h": _tool("h", _record({"done": OPEN}, "done"), p=kept, n=COUNT),
    }
    sink = {"tool": "h", "argument": "n"}
    only = read_flow(
        {"name": "o", "sources": ["f"], "sink": sink | {"argument": "p"}, "only": True}
    )
    task = read_task("t", {"i": kept, "n": COUNT}, OPEN)
    found = plan(tools, task, flows=[only], depth=8, weak=False)
    assert found.strong
    assert _rendered(found) == (
        'c1 = f()\nif "a" in c1:\n    c2 = h(p=c1.a, n=n)\n    return c2.done\nelse:\n'
        "    c2 = h(p=c1.b, n=n)\n    return c2.done"
    )
    implicit = read_flow({"name": "r", "sources": ["f"], "sink": sink, "implicit": True})
    assert plan(tools, task, flows=[only, implicit], depth=8, weak=False).program is None


_B_OR_C = {"anyOf": [{"required": ["b"]}, {"required": ["c"]}]}


@pytest.mark.parametrize(
    ("output", "record"),
    [
        (
            _record(
                {"g": _record({"x": SHUT}), "r": _record({"b": OPEN, "c": OPEN}) | _B_OR_C}, "r"
            ),
            "c1.r",
        ),
        (_record({"a": SHUT, "b": OPEN, "c": OPEN}) | _B_OR_C, "c1"),
    ],
    ids=["past-keys-no-schema-relates", "past-a-key-whose-field-meets-no-goal"],
)
def test_a_strong_program_tests_the_first_related_key_both_of_whose_sides_reach_the_goal(
    output: dict[str, Any], record: str
) -> None:
    """Each value of the record holds `b` or `c`. Before them the result may lack `g` and `g.x`,
    whose keys no schema relates, or `a`, whose field meets no goal: each is passed over."""
    found = plan({"f": _tool("f", output)}, read_task("t", {}, OPEN), depth=6, weak=False)
    assert found.strong
    assert _rendered(found) == (
        f'c1 = f()\nif "b" in {record}:\n    return {record}.b\nelse:\n    return {record}.c'
    )


@pytest.mark.parametrize(
    ("output", "program"),
    [
        (
            _record({"u": OPEN, "w": COUNT}, "w"),
            'c1 = f()\nif "u" in c1:\n    return c1.u\nelse:\n    stop(c1)',
        ),
        (
            _record({"u": {"enum": ["open", "shut"]}}, "u"),
            "c1 = f()\nif c1.u in ('open',):\n    return c1.u\nelse:\n    stop(c1.u)",
        ),
    ],
    ids=["lacking-a-key", "outside-the-members"],
)
def test_a_side_a_test_leaves_stops_where_a_weak_program_could_go_on(
    output: dict[str, Any], program: str
) -> None:
    """`h` returns `open` or `shut`, so a program calling it on that side reaches the goal on some
    outcome the stop does not: the side stops all the same, as no policy holds an obligation open
    there. The search returns the first program each opening finds, and a side going on would
    stand a branch the search tries first before one the ranking puts first."""
    either = {"enum": ["open", "shut"]}
    tools = [_tool("f", output), _tool("h", _record({"x": either}, "x"))]
    assert _rendered(_planned(tools, OPEN)) == program


def test_no_program_is_strong_whose_side_lacking_a_key_stops() -> None:
    """A value lacking `b` holds `c`, which `k` takes, and `k`'s `x` lies in the goal only in part:
    that side stops where `x` lies outside it, so no program past the test is strong."""
    either = {"enum": ["open", "shut"]}
    output = _record({"b": OPEN, "c": SHUT}) | _B_OR_C
    tools = {"f": _tool("f", output), "k": _tool("k", _record({"x": either}, "x"), s=SHUT)}
    found = plan(tools, read_task("t", {}, OPEN), depth=8, weak=False)
    assert (found.program, found.strong) == (None, False)


def test_no_key_a_value_past_the_tests_on_the_way_may_not_carry_is_tested() -> None:
    """No value holds both `r` and `k`: the side lacking `a` below `r` tests no `k`, and the side
    lacking `r` does, and reads it into `g`."""
    either = {"enum": [1, "x"]}
    properties = {"r": _record({"a": COUNT}), "k": either}
    output = {"type": "object", "properties": properties, "not": {"required": ["r", "k"]}}
    tools = {
        "f": _tool("f", output),
        "g": _tool("g", _record({"m": _record({"n": COUNT})}), s=either),
    }
    found = plan(tools, read_task("t", {}, COUNT), depth=8)
    assert _rendered(found) == (
        'c1 = f()\nif "r" in c1:\n    if "a" in c1.r:\n        return c1.r.a\n    else:\n'
        '        stop(c1.r)\nelse:\n    if "k" in c1:\n        c2 = g(s=c1.k)\n'
        '        if "m" in c2:\n            if "n" in c2.m:\n                return c2.m.n\n'
        "            else:\n                stop(c2.m)\n        else:\n            stop(c2)\n"
        "    else:\n        stop(c1)"
    )


def test_a_side_whose_absence_shows_no_field_read_is_left_unsearched() -> None:
    """A value of `f` lacking `v` holds `u`, which nothing reads, so that side holds what the path
    held before the test, and a program strong there is one without it: the strong search writes
    the test only on a side whose absence shows a field, and searches nine nodes in all."""
    letter, flag = {"type": "string", "pattern": "^r"}, {"type": "boolean"}
    output = _record({"u": letter, "v": flag}) | {
        "anyOf": [{"required": ["v"]}, {"required": ["u"]}]
    }
    either = [_record({"u": letter}, "u"), _record({"u": letter, "v": flag}, "u", "v")]
    tools = {"f": _tool("f", output), "g": _tool("g", {"type": "object", "anyOf": either}, p=OPEN)}
    found = plan(tools, read_task("t", {"i": OPEN}, flag))
    assert _rendered(found) == 'c1 = f()\nif "v" in c1:\n    return c1.v\nelse:\n    stop(c1)'
    assert found.expanded == 9


def test_a_strong_program_tests_no_key_a_value_lacking_the_keys_failed_may_not_carry() -> None:
    """A value carrying `t` carries `a`: past the side lacking `a`, no value carries `t`, and the
    chain of tests goes on to `u`, though the five calls past `a` leave steps for one more."""
    steps = [{"const": f"s{n}"} for n in range(6)]
    keyed = dict(zip("atuw", (steps[0], OPEN, {"const": "p"}, OPEN), strict=True))
    output = _record(keyed) | {
        "anyOf": [{"required": [key]} for key in "auw"],
        "dependentRequired": {"t": ["a"]},
    }
    tools = {"f": _tool("f", output), "k": _tool("k", _record({"x": OPEN}, "x"), s=keyed["u"])}
    for n in range(5):
        tools[f"g{n}"] = _tool(f"g{n}", _record({"x": steps[n + 1]}, "x"), s=steps[n])
    tools["g4"] = _tool("g4", _record({"x": OPEN}, "x"), s=steps[4])
    found = plan(tools, read_task("t", {}, OPEN), depth=14, weak=False)
    assert found.strong
    called = "".join(f"    c{n + 2} = g{n}(s=c{n + 1}{'.x' if n else '.a'})\n" for n in range(5))
    assert _rendered(found) == (
        f'c1 = f()\nif "a" in c1:\n{called}    return c6.x\nelse:\n    if "u" in c1:\n'
        "        c2 = k(s=c1.u)\n        return c2.x\n    else:\n        return c1.w"
    )


def test_a_stop_on_a_record_shows_one_its_schema_admits_without_the_key() -> None:
    """Each result holds `a` or `b`, so the one lacking `a` holds `b`. One that holds `r` holds `b`
    beside it, which no value of the members known shows, so the stop on `r.s` shows none."""
    held = {"a": OPEN, "b": SHUT, "c": COUNT}
    either = _record(held, "c") | {"anyOf": [{"required": ["a"]}, {"required": ["b"]}]}
    (gap,) = _planned([_tool("f", either)], OPEN).uncovered
    assert (gap.ref, gap.lacks) == ("c1", "a")
    assert [{**shown, "c": 0} for shown in gap.examples] == [{"b": "shut", "c": 0}]
    nested = _record({"r": _record({"s": _record({"a": OPEN})}), "b": SHUT, "c": COUNT}, "c")
    inner = _planned([_tool("f", nested | {"required": ["b"]})], OPEN).uncovered
    assert [(gap.ref, gap.lacks, len(gap.examples)) for gap in inner] == [
        ("c1.r.s", "a", 1),
        ("c1.r", "s", 1),
        ("c1", "r", 1),
    ]
    apart = {"anyOf": [{"required": ["b"]}, {"required": ["d"]}]}
    inner = _planned([_tool("f", nested | apart)], OPEN).uncovered
    assert [(gap.ref, gap.lacks, len(gap.examples)) for gap in inner] == [
        ("c1.r.s", "a", 0),
        ("c1.r", "s", 0),
        ("c1", "r", 1),
    ]


def test_a_key_no_value_carries_is_tested_on_no_path() -> None:
    """Past the test no value is held, so no return is reached, toward the goal or past a call."""
    lacking = {"not": {"required": ["n"]}}
    assert _planned([_tool("f", _record({"n": OPEN}) | lacking)], OPEN).program is None
    output = _record({"v": OPEN, "w": OPEN}) | {"not": {"required": ["v"]}}
    assert _rendered(_planned([_tool("f", output)], OPEN)) == _tested([("w", "c1")], "c1.w")
    # A record no value carries `a` of, below a key it may lack.
    never = {"not": {"required": ["r"], "properties": {"r": {"required": ["a"]}}}}
    output = _record({"r": _record({"a": OPEN, "b": OPEN})}) | never
    found = _planned([_tool("f", output)], OPEN)
    assert _rendered(found) == _tested([("r", "c1"), ("b", "c1.r")], "c1.r.b")
    output = _record({"n": COUNT}) | lacking
    assert _planned([_tool("f", output), _tool("h", DONE, n=COUNT)], OPEN).program is None


def test_a_key_on_a_value_shown_that_may_be_no_object_is_not_tested() -> None:
    """Python reads a test of a key of a string as a test of its text, and no test of members
    tells an object from a string, so past a test showing a value that may be one the search
    stops, and the reason names the field."""
    maybe = _record({"a": COUNT}) | {"type": ["object", "string"]}
    found = _planned([_tool("f", _record({"r": maybe}))], COUNT)
    assert found.program is None
    assert found.reason is not None
    assert "; f.r.a meets the goal where present, in a value that may be no object" in found.reason


def test_one_key_test_is_tried_everywhere_before_one_past_another() -> None:
    """`f` gives the goal under one test and `g` under two, whichever is named first."""
    once, twice = _record({"a": COUNT}), _record({"r": _record({"a": COUNT})})
    for first, second in (("f", "g"), ("g", "f")):
        found = _planned([_tool(first, once), _tool(second, twice)], COUNT)
        assert _rendered(found) == (
            f'c1 = {first}()\nif "a" in c1:\n    return c1.a\nelse:\n    stop(c1)'
        )


def test_a_goal_is_read_past_two_tests_before_one_after_it_is_read_past_one() -> None:
    """The task prefers the first goal, so each of its programs comes before one toward the next,
    from the start and where a program toward an earlier one would stop."""
    twice, never = _record({"r": _record({"a": COUNT})}), {"const": "never"}
    tools = {"f": _tool("f", twice), "g": _tool("g", _record({"b": OPEN}))}
    nested = 'if "r" in {0}:\n    if "a" in {0}.r:\n        return {0}.r.a\n'
    for goals in ([COUNT, OPEN], [never, COUNT, OPEN]):
        found = plan(tools, read_task("t", {}, goals[0], fallbacks=goals[1:]))
        assert _rendered(found).startswith("c1 = f()\n" + nested.format("c1"))
        assert 'if "b" in c2:' in _rendered(found)
    found = plan(tools, read_task("t", {}, OPEN, fallbacks=[COUNT]))
    filled = nested.format("c2").replace("\n", "\n    ").rstrip()
    assert f"else:\n    c2 = f()\n    {filled}" in _rendered(found)


def test_a_strong_search_tests_no_key_whose_absence_shows_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The side lacking a key no keyword relates to another holds no more than the path did, so
    what is strong past a test is strong without it, and no distance counts a field only a test
    shows."""
    tools = [_tool("f", _record({"a": COUNT})), _tool("g", _record({"b": OPEN}, "b"), n=COUNT)]
    tested = []
    for reader in ("present", "shown"):
        monkeypatch.setattr(_Search, reader, lambda *_: tested.append(1))
    found = _planned(tools, OPEN, weak=False)
    assert found.program is None
    assert not tested
    assert found.reason is not None
    assert "cut" not in found.reason


def test_the_keys_of_a_result_are_searched_once_however_many_it_may_lack(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """What a path knows stays known, so one search with every field shown answers for each choice
    of them: where it finds none, eight keys cost the searches two do."""
    solve, asked = _Search.solve, []

    def counted(self: _Search, *args: Any, **given: Any) -> Any:
        asked.append(1)
        return solve(self, *args, **given)

    monkeypatch.setattr(_Search, "solve", counted)
    for field, found in (({"enum": ["open", "lost"]}, True), ({"type": "string"}, False)):
        searched = []
        for many in (2, 8):
            asked.clear()
            inner: dict[str, Any] = dict.fromkeys("abcdefgh"[:many], field)
            tools = [_tool("f", _record({"r": _record(inner)}))]
            assert (_planned(tools, {"enum": ["open"]}).program is not None) == found
            searched.append(len(asked))
        assert searched[0] == searched[1]


def test_a_search_s_distance_counts_the_fields_its_own_tests_open() -> None:
    """None where it is strong, those of a key of a guaranteed record where it writes one test, and
    every one, with whether its members may be tested too, where it writes as many as it needs."""
    either = {"enum": ["open", "lost"]}
    result = _record(
        {"g": _record({"a": either}), "r": _record({"b": OPEN, "c": either}, "b")}, "g"
    )
    tools = {"f": _tool("f", result)}
    abstraction = abstract(predicates(tools, read_task("t", {}, OPEN)))
    goal = abstraction.cells_of(abstraction.index(("goal",)))
    search = _Search(tools, abstraction, goal)
    assert [(test.path, test.after) for test in search.openings(tools["f"])] == [
        (("r",), 0),
        (("g", "a"), 0),
        (("r", "c"), 1),
    ]
    found = []
    for search.asks in (0, 1, 2):
        opened = search.tool(tools["f"]).opened
        found.append([(cells <= goal, tested) for cells, tested in opened])
    whole, parted = (True, False), (False, True)
    assert found == [[], [whole, (False, False)], [whole, parted, parted]]


def test_a_strong_search_s_distance_counts_the_fields_a_key_s_absence_may_show() -> None:
    """A strong search tests a key of a record the result guarantees where its schema relates its
    keys, so its distance counts the fields such a test opens, and none a test past another does."""
    related = _record({"x": OPEN, "y": _kind("y")}) | {
        "anyOf": [{"required": ["x"]}, {"required": ["y"]}]
    }
    result = _record({"a": OPEN, "r": related}) | {
        "anyOf": [{"required": ["a"]}, {"required": ["r"]}]
    }
    tools = {"f": _tool("f", result), "g": _tool("g", OPEN, y=_kind("y"))}
    abstraction = abstract(predicates(tools, read_task("t", {}, OPEN)))
    goal = abstraction.cells_of(abstraction.index(("goal",)))
    search = _Search(tools, abstraction, goal)
    found = []
    for search.asks in (0, 1, 2):
        found.append([cells <= goal for cells, _ in search.tool(tools["f"]).opened])
    assert found == [[True], [True], [True, True, False]]


def test_a_result_holding_every_key_it_declares_is_searched_for_none() -> None:
    tools = {"f": _tool("f", _record({"a": {"enum": ["open", "lost"]}}, "a"))}
    abstraction = abstract(predicates(tools, read_task("t", {}, OPEN)))
    search = _Search(tools, abstraction, abstraction.cells_of(abstraction.index(("goal",))))
    start = _State((), frozenset(), 1)
    assert search.shown(start, tools["f"], "c1", 6) is None
    assert (search.expanded, search.cut) == (0, 0)


def test_whether_a_result_carries_a_key_is_kept_and_asked_only_of_a_key_a_program_tests(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = []
    carries = Contract.carries

    def counted(self: Contract, tests: Any, failed: Any = ()) -> bool:
        asked.append((tests, failed))
        return carries(self, tests, failed)

    monkeypatch.setattr(Contract, "carries", counted)
    f = _tool("f", _record({"a": OPEN, "z": COUNT}))
    named, task = {"f": f}, read_task("t", {}, OPEN)
    plan(named, task)
    plan(named, task)
    assert asked == [(((("a",), ()),), ())] * 2
    assert f._carries == {(((("a",), "[]"),), ()): True}


def test_the_key_tests_of_a_result_are_read_once() -> None:
    get = _tool("f", _record({"r": _record({"a": COUNT, "s": _record({"b": COUNT})})}))
    assert [(one.record.path, [slot.path for slot in one.opened]) for one in get.optional()] == [
        ((), [("r",)]),
        (("r",), [("r", "a")]),
        (("r",), [("r", "s")]),
        (("r", "s"), [("r", "s", "b")]),
    ]
    assert get.optional() is get.optional()
    # A value known to hold a field holds each record on the way; none is known of an empty set.
    assert get.carrying(("r", "s")) == {"r": {"s": {}}}
    assert _tool("f", _record({"r": _record({"z": {"enum": []}}, "z")})).carrying(("r",)) is None
    # A record as deep as a result is read opens nothing, and one after it is read all the same.
    inner = _record({"k": COUNT})
    deep = _record({"a": _record({"b": _record({"c": inner}, "c")}, "b"), "u": inner}, "a", "u")
    assert [one.record.path for one in _tool("f", deep).optional()] == [("u",)]
    bare = read_contract({"name": "f", "inputSchema": {"type": "object"}})
    assert bare.optional() == ()


def _drawn_record(drawn: random.Random, depth: int) -> dict[str, Any]:
    """Return a record of one or two fields, each a leaf or a record, required or not."""
    leaves = [COUNT, OPEN, SHUT, {"enum": ["open", "shut"]}, {"type": ["integer", "null"]}]
    fields = {
        key: _drawn_record(drawn, depth - 1)
        if depth and drawn.random() < 0.5
        else drawn.choice(leaves)
        for key in drawn.sample("xyz", drawn.randint(1, 2))
    }
    return _record(fields, *(key for key in fields if drawn.random() < 0.4))


def test_every_drawn_field_a_search_reads_is_planned_and_proven() -> None:
    """A tool gives the goal where some field of its result meets it, each record on the way an
    object: each such task has a program, proven, whose stops are the ones its walk names."""
    drawn, planned = random.Random(266), 0

    def meeting(record: dict[str, Any], goal: list[str]) -> bool:
        return any(
            meeting(field, goal) if field.get("type") == "object" else _members(field) & {*goal}
            for field in record["properties"].values()
        )

    for _ in range(150):
        output, goal = _drawn_record(drawn, 2), drawn.choice([["open"], ["open", "shut"]])
        found = _planned([_tool("f", output)], {"enum": goal}, depth=8)
        assert (found.program is not None) == bool(meeting(output, goal)), output
        planned += found.program is not None
    assert 60 < planned < 140


def _members(field: dict[str, Any]) -> set[str]:
    """Return the members a leaf lists."""
    return {*field.get("enum", ())} | ({field["const"]} if "const" in field else set())


@pytest.mark.parametrize(
    ("output", "read"),
    [(_record({"n": COUNT}), "c1.n"), (_record({"r": _record({"n": COUNT}, "n")}), "c1.r.n")],
    ids=["n?", "r?.n"],
)
def test_a_field_a_key_test_opens_fills_an_argument(output: dict[str, Any], read: str) -> None:
    key = read.split(".")[1]
    found = _planned([_tool("f", output), _tool("h", DONE, n=COUNT)], OPEN)
    assert _rendered(found) == (
        f'c1 = f()\nif "{key}" in c1:\n    c2 = h(n={read})\n    return c2.done\n'
        "else:\n    stop(c1)"
    )
    # The call, the test and `h` are three steps; the reason names no argument the field fills.
    short = _planned([_tool("f", output), _tool("h", DONE, n=COUNT)], OPEN, depth=2)
    assert short.program is None
    assert "h.n" not in str(short.reason)


@pytest.mark.parametrize("keys", ["ab", "abc"])
def test_a_call_is_fed_by_each_key_its_record_may_lack(keys: str) -> None:
    takes = {key: _kind(key) for key in keys}
    found = _planned([_tool("f", _record(takes)), _tool("use", DONE, **takes)], OPEN, depth=8)
    called = ", ".join(f"{key}=c1.{key}" for key in keys)
    expected = _tested([(key, "c1") for key in keys], "c2.done").replace(
        "return c2.done", f"c2 = use({called})\n" + "    " * len(keys) + "return c2.done"
    )
    assert _rendered(found) == expected


def test_a_key_beside_one_already_opened_feeds_the_call_with_what_lies_below_it() -> None:
    output = _record({"r": _record({"b": _kind("b")}), "c": _kind("c")})
    found = _planned([_tool("f", output), _tool("use", DONE, b=_kind("b"), c=_kind("c"))], OPEN)
    assert "c2 = use(b=c1.r.b, c=c1.c)" in _rendered(found)
    assert [gap.ref for gap in found.uncovered] == ["c1.r", "c1", "c1"]


def test_a_key_that_leads_nowhere_leaves_the_next_to_be_tested() -> None:
    dead = _tool("dead", _record({"x": _kind("x")}, "x"), a=_kind("a"))
    use = _tool("use", DONE, b=_kind("b"))
    found = _planned([_tool("f", _record({"a": _kind("a"), "b": _kind("b")})), dead, use], OPEN)
    assert _rendered(found) == _tested([("b", "c1")], "c2.done").replace(
        "return c2.done", "c2 = use(b=c1.b)\n    return c2.done"
    )


@pytest.mark.parametrize("other", ["a", "b"])
def test_keys_no_value_carries_at_once_are_tested_on_no_path(other: str) -> None:
    """Each value holds `a` or `b` and not both: past a test of both no value is held, so a call
    taking both is made on no path, and one taking either beside `c` is."""
    either = {"oneOf": [{"required": ["a"]}, {"required": ["b"]}]}
    output = _record({key: _kind(key) for key in "abc"}) | either
    both = _tool("both", DONE, a=_kind("a"), b=_kind("b"))
    assert _planned([_tool("f", output), both], OPEN, depth=8).program is None
    beside = _tool("pair", DONE, **{other: _kind(other), "c": _kind("c")})
    found = _planned([_tool("f", output), both, beside], OPEN, depth=8)
    assert f"pair({other}=c1.{other}, c=c1.c)" in _rendered(found)


def test_a_key_left_out_leaves_out_each_below_it() -> None:
    """Past a test of `a`, `b` and `a.s` no value is held; `a.s` is read only under `a`."""
    either = {"oneOf": [{"required": ["a"]}, {"required": ["b"]}]}
    output = _record({"a": _record({"s": _kind("s")}), "b": _kind("b"), "c": _kind("c")}) | either
    tools = [
        _tool("f", output),
        _tool("both", DONE, b=_kind("b"), s=_kind("s")),
        _tool("pair", DONE, c=_kind("c"), s=_kind("s")),
    ]
    found = _planned(tools, OPEN, depth=8)
    assert "c2 = pair(c=c1.c, s=c1.a.s)" in _rendered(found)


def test_a_program_under_fewer_tests_is_found_where_the_first_needs_more_than_the_bound_holds() -> (
    None
):
    """A call of `f` on `v.x.z` meets the goal on the side the test of `u.x.z` leaves, under two
    tests more than the bound of five holds; the stop there fits it."""
    ab, bc = {"enum": ["a", "b"]}, {"enum": ["b", "c"]}
    inner = {
        "u": _record({"x": _record({"z": ab})}),
        "v": _record({"x": _record({"z": _kind("r")})}),
    }
    tools = [
        _tool("g", _record(inner, "u", "v")),
        _tool("f", _record({"y": bc}, "y"), q=_kind("r")),
    ]
    found = _planned(tools, bc, depth=5)
    assert "if c1.u.x.z in ('b',):" in _rendered(found)
    assert "f(" not in _rendered(found)


def test_the_first_pass_reads_a_key_test_into_the_goal_alone() -> None:
    """A test of `v` opens `v.z`, which meets the goal, and `v.x.z`, which `f` takes: a program
    calling `f` on it stops on as much and makes a call more, so the first pass shows `v.z`
    alone, and a later one both."""
    every = {"enum": ["a", "b", "c"]}
    inner = _record({"x": _record({"z": _kind("r")}, "z"), "z": every}, "x", "z")
    f = _tool("f", _record({"v": {"enum": ["a", "b"]}}, "v"), p=_kind("r"))
    found = _planned([f, _tool("g", _record({"v": inner}))], {"enum": ["a"]})
    assert _rendered(found) == (
        "c1 = g()\nif \"v\" in c1:\n    if c1.v.z in ('a',):\n        return c1.v.z\n"
        "    else:\n        stop(c1.v.z)\nelse:\n    stop(c1)"
    )


def test_a_task_the_first_pass_plans_is_searched_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """A field inside the goal is read under one test, so no search shows the field `h` takes."""
    shown = []
    monkeypatch.setattr(_Search, "shown", lambda *_: shown.append(1))
    tools = [_tool("f", _record({"a": OPEN, "n": COUNT})), _tool("h", DONE, n=COUNT)]
    assert _rendered(_planned(tools, OPEN)) == _tested([("a", "c1")], "c1.a")
    assert not shown


EITHER = {"anyOf": [{"required": ["a"]}, {"required": ["b"]}]}


def _marked(name: str, output: dict[str, Any], *, reads: bool, **takes: dict[str, Any]) -> Contract:
    """Return `_tool`'s contract, marked read-only where it ``reads``."""
    hints = {"readOnlyHint": reads}
    schema = {"inputSchema": _record(takes, *takes), "outputSchema": output}
    return read_contract({"name": name, **schema, "annotations": hints})


def _a_or_b(acting: str, *within: Contract, taking: str = "b", sides: str = "h1 h2 k1") -> Plan:
    """Return the strong plan of a library where `f`'s result carries `a` or `b`, the goal past
    `a` takes `p1` then `p2`, or the tools ``within`` hold, and past a value
    ``taking`` names takes the tools ``sides`` names: `h1` then `h2`, `j1` then a test of its
    result and `k2` where it lies outside the goal, or `k1` alone. Each tool ``acting`` names may
    act, and every other reads."""
    acts = acting.split()
    a, b, m, q = (_kind(letter) for letter in "abmq")
    either = {"enum": ["open", "shut"]}
    side = {taking: _kind(taking)}

    def tool(name: str, output: dict[str, Any], **takes: dict[str, Any]) -> Contract:
        return _marked(name, output, reads=name not in acts, **takes)

    tools = [
        tool("f", _record({"a": a, "b": b}) | EITHER),
        tool("h1", _record({"m": m}, "m"), **side),
        tool("h2", OPEN, m=m),
        tool("j1", _record({"x": either}, "x"), **side),
        tool("k1", OPEN, **side),
        tool("k2", OPEN, s=SHUT),
    ]
    tools = [it for it in tools if it.name == "f" or it.name in sides.split()]
    tools += within or (tool("p1", _record({"q": q}, "q"), a=a), tool("p2", OPEN, q=q))
    return plan({it.name: it for it in tools}, read_task("t", {}, OPEN), weak=False)


#: Each side `_a_or_b` plans, by the tools it calls.
_SIDES = {
    "p1": "    c2 = p1(a=c1.a)\n    c3 = p2(q=c2.q)\n    return c3",
    "p3": "    c2 = p3(a=c1.a)\n    return c2",
    "h1": "    c2 = h1(b=c1.b)\n    c3 = h2(m=c2.m)\n    return c3",
    "k1": "    c2 = k1(b=c1.b)\n    return c2",
}


@pytest.mark.parametrize(
    ("acting", "holding", "lacking"),
    [
        ("h1 h2 k1", "p1", "k1"),
        ("p1 p2 h1 h2 k1", "p1", "k1"),
        ("k1", "p1", "h1"),
        ("h1 k1", "p1", "h1"),
    ],
    ids=["acting-less", "beside-a-side-as-dear", "reading-before-acting", "as-much"],
)
def test_a_strong_side_with_steps_to_spare_is_swapped_where_the_whole_then_costs_less(
    acting: str, holding: str, lacking: str
) -> None:
    """The side holding `a` takes two steps, so the side lacking it has two to spare, and the
    tools' order reaches `h1` then `h2` first. `k1` takes its place where the whole program then
    costs less, its dearest run first and then its next: beside `p1` then `p2` acting as much as
    `h1` then `h2`, though the worst case stays, and not where `k1` acts and `h1` and `h2` read,
    nor where each acts once."""
    found = _a_or_b(acting)
    assert found.strong
    assert _rendered(found) == (
        f'c1 = f()\nif "a" in c1:\n{_SIDES[holding]}\nelse:\n{_SIDES[lacking]}'
    )


def test_a_side_holding_a_key_is_weighed_as_one_lacking_it() -> None:
    """With no `k1`, the side lacking `a` takes two steps, so the side holding it has two to
    spare: `p1` then `p2` acts twice where `p3` acts once."""
    a, q = _kind("a"), _kind("q")
    found = _a_or_b(
        "p1 p2 p3",
        _marked("p1", _record({"q": q}, "q"), reads=False, a=a),
        _marked("p2", OPEN, reads=False, q=q),
        _marked("p3", OPEN, reads=False, a=a),
        sides="h1 h2",
    )
    assert found.strong
    assert _rendered(found) == (f'c1 = f()\nif "a" in c1:\n{_SIDES["p3"]}\nelse:\n{_SIDES["h1"]}')


def test_a_strong_side_is_swapped_for_no_program_with_a_dearer_run() -> None:
    """Past `a` the goal takes three reads, so the side lacking it takes three steps: `h1`, `h2`
    and `h3`, two of which act. `j1` acts where its result lies in the goal, and calls `k2`, which
    acts too, where it does not: a run acting once beside one acting twice, against one run acting
    twice, so the side keeps `h1`, `h2` and `h3`."""
    a, b, m, n, q, u = (_kind(letter) for letter in "abmnqu")

    def tool(name: str, output: dict[str, Any], **takes: dict[str, Any]) -> Contract:
        return _marked(name, output, reads=name not in {"h1", "h2", "j1", "k2"}, **takes)

    tools = [
        tool("f", _record({"a": a, "b": b}) | EITHER),
        tool("h1", _record({"m": m}, "m"), b=b),
        tool("h2", _record({"n": n}, "n"), m=m),
        tool("h3", OPEN, n=n),
        tool("j1", _record({"x": {"enum": ["open", "shut"]}}, "x"), b=b),
        tool("k2", OPEN, s=SHUT),
        tool("p1", _record({"q": q}, "q"), a=a),
        tool("p2", _record({"u": u}, "u"), q=q),
        tool("p3", OPEN, u=u),
    ]
    found = plan({it.name: it for it in tools}, read_task("t", {}, OPEN), weak=False)
    assert found.strong
    assert _rendered(found).endswith(
        "    c2 = h1(b=c1.b)\n    c3 = h2(m=c2.m)\n    c4 = h3(n=c3.n)\n    return c4"
    )


def test_a_strong_side_is_swapped_for_strong_programs_alone() -> None:
    """With no `k2`, `j1`'s result lying outside the goal reaches no return: a program calling
    `j1` stops there, acting once, and is never weighed."""
    found = _a_or_b("h1 h2 j1", sides="h1 h2 j1")
    assert found.strong
    assert _rendered(found).endswith(_SIDES["h1"])


def test_a_strong_side_is_weighed_only_while_the_ranking_s_expansions_last(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every expansion spent, the side lacking `a` keeps the first program the search found."""
    monkeypatch.setattr(_ranking, "RANKING", 0)
    assert _rendered(_a_or_b("h1 h2 k1")).endswith(_SIDES["h1"])


def test_a_side_below_a_side_is_weighed_in_its_turn() -> None:
    """Past `a` the goal takes four reads, so below `g` on the side lacking `a`, the side lacking
    `c` has two steps to spare: `h1` then `h2` acts twice where `k1` acts once."""
    a, b, d, q, u, v = (_kind(letter) for letter in "abdquv")
    either = {"anyOf": [{"required": ["c"]}, {"required": ["d"]}]}
    found = _a_or_b(
        "h1 h2 k1",
        _marked("g", _record({"c": OPEN, "d": d}) | either, reads=True, b=b),
        _marked("p1", _record({"q": q}, "q"), reads=True, a=a),
        _marked("p2", _record({"u": u}, "u"), reads=True, q=q),
        _marked("p3", _record({"v": v}, "v"), reads=True, u=u),
        _marked("p4", OPEN, reads=True, v=v),
        taking="d",
    )
    assert found.strong
    assert _rendered(found).endswith(
        '    c2 = g(b=c1.b)\n    if "c" in c2:\n        return c2.c\n    else:\n'
        "        c3 = k1(d=c2.d)\n        return c3"
    )


def _either(record: str) -> str:
    """Return the program testing ``a`` of ``record`` and returning ``b`` on the side lacking it."""
    return f'c1 = f()\nif "a" in {record}:\n    return {record}.a\nelse:\n    return {record}.b'


@pytest.mark.parametrize(
    ("output", "record"),
    [
        ({"type": "object", "anyOf": [_record({"a": OPEN}, "a"), _record({"b": OPEN}, "b")]}, "c1"),
        ({"type": "object", "oneOf": [_record({"a": OPEN}, "a"), _record({"b": OPEN}, "b")]}, "c1"),
        (_record({"a": OPEN, "b": OPEN}) | EITHER, "c1"),
        (_record({"r": _record({"a": OPEN, "b": OPEN}) | EITHER}, "r"), "c1.r"),
    ],
    ids=["anyOf", "oneOf", "required", "below"],
)
def test_a_key_absent_shows_the_one_the_other_branch_requires(
    output: dict[str, Any], record: str
) -> None:
    """A value lacking `a` carries `b`, so the side lacking `a` returns `b` and the program is
    strong, whether the branches are records or the keys a record declares."""
    found = _planned([_tool("f", output)], OPEN)
    assert found.strong
    assert _rendered(found) == _either(record)


#: A key the goal holds, and one of a set the goal does not.
_X, _Y = {"type": "string", "pattern": "^x"}, {"type": "string", "pattern": "^y"}
_Z = {"type": "string", "pattern": "^z"}
#: The program testing `a`, then on the side lacking it `b`, stopping where both lack.
_CHAINED = (
    'c1 = f()\nif "a" in c1:\n    return c1.a\nelse:\n    if "b" in c1:\n        return c1.b\n'
    "    else:\n        stop(c1)"
)


@pytest.mark.parametrize(
    ("output", "goal", "fallbacks"),
    [
        (_record({"a": _X, "b": _X}), _X, []),
        (_record({"a": _X, "b": _Y}), {"anyOf": [_X, _Y]}, []),
        (_record({"a": _X, "b": _Y}), _X, [_Y]),
        (_record({"a": _X, "b": _Z}), _X, [_Y, _Z]),
        (_record({"a": OPEN, "b": OPEN}), OPEN, []),
    ],
    ids=["one-goal", "a-union", "a-later-goal", "a-third-goal", "unrelated"],
)
def test_the_side_lacking_a_key_tests_another_the_record_may_hold(
    output: dict[str, Any], goal: dict[str, Any], fallbacks: list[Any]
) -> None:
    """A stop where some outcome reaches a goal is dominated by a test that reaches it there
    (Aminof et al. 2026, §2.2): the side lacking `a` tests `b`, toward the goal or a later one,
    and stops where the record holds neither, on an example lacking both."""
    tools = {"f": _tool("f", output)}
    task = read_task("t", {}, goal, fallbacks=fallbacks)
    found = plan(tools, task)
    assert found.program is not None
    assert not found.strong
    assert _rendered(found) == _CHAINED
    assert [(gap.where, gap.lacks, gap.examples) for gap in found.uncovered] == [
        ("else.else", "b", ({},))
    ]
    assert [(gap.where, gap.ref) for gap in verify(found.program, tools, task).gaps] == [
        ("else.else", "c1")
    ]


def test_the_side_lacking_a_key_tests_the_goal_s_key_before_a_later_goal_is_read() -> None:
    """`c`, required, meets the later goal: past `a` and `b`, both the first's, it is returned."""
    tools = {"f": _tool("f", _record({"a": _X, "b": _X, "c": _Y}, "c"))}
    found = plan(tools, read_task("t", {}, _X, fallbacks=[_Y]))
    assert found.strong
    assert _rendered(found) == _CHAINED.replace("stop(c1)", "return c1.c")
    assert found.preferred == ("then", "else.then")


def test_the_side_lacking_a_second_key_reads_the_field_the_first_opened() -> None:
    """`g` takes both fields toward X; past `a` alone, `h` takes `c1.a` toward the later goal."""
    p, q = {"type": "string", "pattern": "^p"}, {"type": "string", "pattern": "^q"}
    tools = {
        "f": _tool("f", _record({"a": p, "b": q})),
        "g": _tool("g", _record({"x": _X}, "x"), p=p, q=q),
        "h": _tool("h", _record({"x": _Y}, "x"), p=p),
    }
    found = plan(tools, read_task("t", {}, _X, fallbacks=[_Y]))
    assert _rendered(found) == (
        'c1 = f()\nif "a" in c1:\n    if "b" in c1:\n        c2 = g(p=c1.a, q=c1.b)\n'
        "        return c2.x\n    else:\n        c2 = h(p=c1.a)\n        return c2.x\n"
        "else:\n    stop(c1)"
    )


def test_past_two_keys_failed_a_side_returns_the_third_toward_a_later_goal() -> None:
    """A value lacking `b` and `c` carries `a`, which meets the later goal alone: the chain the
    first goal's tests leave ends in a return, and the plan is strong."""
    x, y = {"enum": ["x"]}, {"enum": ["y"]}
    either = [{"required": [key]} for key in "abc"]
    output = {"type": "object", "properties": {"a": y, "b": x, "c": x}, "oneOf": either}
    found = plan({"f": _tool("f", output)}, read_task("t", {}, x, fallbacks=[y]), depth=8)
    assert found.strong
    assert _rendered(found) == (
        'c1 = f()\nif "b" in c1:\n    return c1.b\nelse:\n    if "c" in c1:\n        return c1.c\n'
        "    else:\n        return c1.a"
    )


def _uncovered_of(tools: dict[str, Contract], program: Block) -> list[tuple[Any, ...]]:
    """Return where each stop of ``program`` is, the key it lacks, and its example."""
    abstraction = abstract(predicates(tools, read_task("t", {}, OPEN)))
    goal = abstraction.cells_of(abstraction.index(("goal",)))
    found = _uncovered(program, _Search(tools, abstraction, goal))
    return [(gap.where, gap.lacks, gap.examples) for gap in found]


def test_a_stop_s_example_lacks_each_key_a_test_on_the_way_found_lacking() -> None:
    """A value carries `a` or `b`: past a failed `a`, the stop lacking `c` takes one carrying `b`,
    below the side carrying `b` and in an error block alike. Past a test of members, a stop lacking
    `k` lacks no other key: the record guarantees the one named by an empty text."""
    either = {"enum": ["open", "lost"]}
    fields = {"r": OPEN, "a": either, "b": either, "c": either}
    output = _record(fields, "r") | {"anyOf": [{"required": ["a"]}, {"required": ["b"]}]}
    tools = {"f": _tool("f", output), "g": _tool("g", _record({"n": OPEN}, "n"))}
    record, made = Ref("c1"), Call("f", (), "c1")
    stop = Block((), Stop(record))

    def keyed(key: str, then: Block, otherwise: Block) -> Block:
        return Block((), Branch(record, "", "", then, otherwise, key=key))

    def returned(key: str) -> Block:
        return Block((), Return(Ref("c1", (key,))))

    tested = keyed("c", returned("c"), stop)
    below = Block((made,), keyed("a", returned("a"), keyed("b", tested, stop)).end)
    assert _uncovered_of(tools, below) == [
        ("else.then.else", "c", ({"r": "open", "b": "open"},)),
        ("else.else", "b", ()),
    ]
    erring = Block((Call("g", (), "c2", on_error=tested),), Return(Ref("c2", ("n",))))
    blocked = Block((made,), keyed("a", returned("a"), erring).end)
    assert _uncovered_of(tools, blocked) == [
        ("else.error:g.else", "c", ({"r": "open", "b": "open"},))
    ]
    held = Ref("c1", ("o",))
    named = {"type": "object", "properties": {"": OPEN, "k": either}, "required": [""]}
    nullable = _record({"o": {"anyOf": [{"type": "null"}, named]}}, "o")
    inner = Block((), Branch(held, "", "", returned("k"), Block((), Stop(held)), key="k"))
    member = Branch(held, "", "", Block((), Stop(held)), inner, (None,), negated=True)
    assert _uncovered_of({"f": _tool("f", nullable)}, Block((made,), member)) == [
        ("then.else", "k", ({"": "open"},)),
        ("else", None, (None,)),
    ]


_S = {"type": "string", "pattern": "^s"}


@pytest.mark.parametrize(
    ("output", "written"),
    [
        (
            {
                "type": "object",
                "anyOf": [
                    {"properties": {"u": _S, "v": OPEN}, "required": ["u", "v"]},
                    {"properties": {"u": _S}, "required": ["u"]},
                ],
            },
            "return c1.u",
        ),
        (
            {
                "type": "object",
                "properties": {"u": _S},
                "oneOf": [{"required": ["u", "a"]}, {"required": ["u", "b"]}, {"required": ["u"]}],
            },
            "return c1.u",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "w": {
                        "oneOf": [
                            {
                                "type": "object",
                                "properties": {"u": _S, "x": OPEN},
                                "required": ["u", "x"],
                            },
                            {"type": "object", "properties": {"u": _S}, "required": ["u"]},
                        ]
                    }
                },
                "required": ["w"],
            },
            "return c1.w.u",
        ),
        (
            {
                "type": "object",
                "if": {"required": ["k"]},
                "then": {"properties": {"u": _S}, "required": ["u"]},
                "else": {"properties": {"u": _S}, "required": ["u", "z"]},
            },
            "return c1.u",
        ),
    ],
    ids=["a-key-only-branches-name", "a-key-the-record-declares", "below-the-root", "if-then-else"],
)
def test_a_key_every_branch_of_a_result_requires_is_returned_with_no_test(
    output: dict[str, Any], written: str
) -> None:
    """Every value meets a branch requiring the key, so it is read as the result guarantees it."""
    found = _planned([_tool("f", output)], _S, depth=4)
    assert (_rendered(found), found.strong) == (f"c1 = f()\n{written}", True)


def _closed(properties: dict[str, Any], *required: str) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": list(required)} | {
        "additionalProperties": False
    }


_HELD = _closed({"x": {"enum": ["a"]}, "y": {"type": "boolean"}}, "x")
_NAMING_U = {
    "type": "object",
    "anyOf": [
        _closed({"u": _HELD, "v": {"enum": ["b"]}}, "u", "v"),
        _closed({"u": _HELD}, "u"),
        _closed({"w": {"type": "integer"}}, "w"),
    ],
}


@pytest.mark.parametrize(
    ("output", "goal", "written"),
    [
        pytest.param(
            _NAMING_U,
            {"type": "boolean"},
            (
                'if "u" in c1:\n    if "y" in c1.u:\n        return c1.u.y\n    else:\n'
                "        stop(c1.u)\nelse:\n    stop(c1)"
            ),
            marks=pytest.mark.left_open,
        ),
        (_NAMING_U, {"enum": ["a"]}, 'if "u" in c1:\n    return c1.u.x\nelse:\n    stop(c1)'),
        (
            {
                "type": "object",
                "anyOf": [_closed({"u": {"enum": ["a", "b"]}}, "u"), _closed({"w": OPEN}, "w")],
            },
            {"enum": ["a"]},
            (
                "if \"u\" in c1:\n    if c1.u in ('a',):\n        return c1.u\n    else:\n"
                "        stop(c1.u)\nelse:\n    stop(c1)"
            ),
        ),
    ],
    ids=["a-field-below-it", "a-field-it-guarantees", "a-test-of-its-members"],
)
def test_a_key_one_branch_alone_names_is_read_in_the_schema_its_branches_give_it(
    output: dict[str, Any], goal: dict[str, Any], written: str
) -> None:
    """Past the test showing `u`, its value lies in a branch naming it, so the program reads the
    fields that branch gives `u`, and tests its members, as it does a key the record declares."""
    found = _planned([_tool("f", output)], goal)
    assert _rendered(found) == f"c1 = f()\n{written}"


def test_no_key_is_tested_on_a_side_no_value_carrying_it_reaches() -> None:
    """A value carrying `b` carries `a` (`dependentRequired`), so the side lacking `a` lacks `b`."""
    output = _record({"a": _X, "b": _X}) | {"dependentRequired": {"b": ["a"]}}
    assert _rendered(_planned([_tool("f", output)], _X)) == _tested([("a", "c1")], "c1.a")


@pytest.mark.parametrize("keys", ["abc", "abcd"])
def test_the_absence_of_the_keys_tested_shows_the_last_a_one_of_requires(keys: str) -> None:
    """A value carries one of the keys: one absent shows no other, two of three show the third
    (Muise et al. 2014, Def. 2), and a strong search writes the chain."""
    output = _record(dict.fromkeys(keys, OPEN)) | {"oneOf": [{"required": [k]} for k in keys]}
    for weak in (True, False):
        found = _planned([_tool("f", output)], OPEN, weak=weak)
        assert found.strong
        tests = "".join(
            f'{"    " * n}if "{k}" in c1:\n{"    " * n}    return c1.{k}\n{"    " * n}else:\n'
            for n, k in enumerate(keys[:-1])
        )
        last = "    " * (len(keys) - 1)
        assert _rendered(found) == f"c1 = f()\n{tests}{last}return c1.{keys[-1]}"


def test_what_the_absence_of_keys_shows_is_read_of_their_own_record() -> None:
    """Past the absence of `r.b`, the side lacking `s.a` lacks no `b` of `s`, which may hold it
    alone and so carry no `c`: `s.c` is tested, and the stop is past it."""
    one = {"oneOf": [{"required": [key]} for key in "abc"]}
    inner = _record({"a": _X, "b": COUNT, "c": _X}) | one
    found = _planned([_tool("f", _record({"r": _record({"b": _X}), "s": inner}, "r", "s"))], _X)
    assert _rendered(found) == (
        'c1 = f()\nif "b" in c1.r:\n    return c1.r.b\nelse:\n    if "a" in c1.s:\n'
        '        return c1.s.a\n    else:\n        if "c" in c1.s:\n            return c1.s.c\n'
        "        else:\n            stop(c1.s)"
    )


def test_a_strong_search_tests_the_keys_of_a_chain_in_the_record_s_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each order of a chain's tests holds the same knowledge at its end, so past `b`'s absence
    no test of `a` is tried, whose chain came first: `c`, outside the goal, leaves none strong."""
    lacked: list[tuple[tuple[str, ...], list[tuple[str, ...]]]] = []
    absence = _Search.lacked

    def counted(self: _Search, test: Any, state: Any, result: str, failed: Any = ()) -> Any:
        lacked.append((test.path, [one.path for one in failed]))
        return absence(self, test, state, result, failed)

    monkeypatch.setattr(_Search, "lacked", counted)
    one = {"oneOf": [{"required": [key]} for key in "abc"]}
    output = _record({"a": _X, "b": _X, "c": COUNT}) | one
    assert _planned([_tool("f", output)], _X, weak=False).program is None
    assert (("b",), [("a",)]) in lacked
    assert (("a",), [("b",)]) not in lacked


def test_a_stop_past_tests_of_keys_is_shown_by_a_value_lacking_each(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The first value shown lacks `b` and carries `a`: the side lacking both shows the next."""
    monkeypatch.setattr(Contract, "carrying", lambda *_: {"a": "xa"})
    monkeypatch.setattr(Contract, "shown", lambda _: iter([{"a": "xa"}, {"z": 1}]))
    found = _planned([_tool("f", _record({"a": _X, "b": _X, "z": COUNT}))], _X)
    assert [(gap.where, gap.examples) for gap in found.uncovered] == [("else.else", ({"z": 1},))]


def test_a_key_below_one_a_record_may_lack_shows_another_past_both_tests() -> None:
    """A strong search tests no key of a record the result may lack, and a weak one shows `b` on
    the side lacking `a`, past the test of `r`."""
    output = _record({"r": _record({"a": OPEN, "b": OPEN}) | EITHER})
    found = _planned([_tool("f", output)], OPEN)
    assert not found.strong
    assert _rendered(found) == (
        'c1 = f()\nif "r" in c1:\n    if "a" in c1.r:\n        return c1.r.a\n    else:\n'
        "        return c1.r.b\nelse:\n    stop(c1)"
    )


def test_a_key_no_value_carries_is_tested_on_no_path_whatever_its_absence_shows() -> None:
    """Every value lacks `a` and so carries `b`, and the side lacking `a` would hold every value."""
    output = _record({"a": OPEN, "b": OPEN}) | EITHER | {"not": {"required": ["a"]}}
    assert '"a" in c1' not in _rendered(_planned([_tool("f", output)], OPEN))


def test_what_a_key_s_absence_shows_is_held_of_its_own_record_alone() -> None:
    """A record `r` lacking `a` carries its own `b`, which is not the goal's, and the record `s`
    beside it may lack the `b` that is: that side tests it."""
    inner = {"type": "object", "properties": {"a": _kind("z"), "b": _kind("q")}} | EITHER
    output = _record({"r": inner, "s": _record({"b": _kind("z")})}, "r", "s")
    found = _planned([_tool("f", output)], _kind("z"))
    assert not found.strong
    assert _rendered(found) == (
        'c1 = f()\nif "a" in c1.r:\n    return c1.r.a\nelse:\n    if "b" in c1.s:\n'
        "        return c1.s.b\n    else:\n        stop(c1.s)"
    )


def test_a_record_valued_key_absent_shows_the_field_it_guarantees() -> None:
    """A value lacking `a` carries the record `r`, whose `x` it holds; `z` opens no field."""
    named = {"a": OPEN, "r": _record({"x": OPEN}, "x"), "z": {"type": "object"}}
    output = _record(named) | {"anyOf": [{"required": ["a"]}, {"required": ["r"]}]}
    found = _planned([_tool("f", output)], OPEN)
    assert found.strong
    assert _rendered(found) == _either("c1").replace("c1.b", "c1.r.x")


def test_a_test_of_a_key_whose_absence_shows_another_is_a_step() -> None:
    """The call and the test are two steps, and a call past the test a third."""
    output = _record({"a": OPEN, "b": OPEN}) | EITHER
    assert _planned([_tool("f", output)], OPEN, depth=1).program is None
    assert _rendered(_planned([_tool("f", output)], OPEN, depth=2)) == _either("c1")
    tools = [
        _tool("f", _record({"a": _kind("a"), "b": OPEN}) | EITHER),
        _tool("g", OPEN, a=_kind("a")),
    ]
    assert not _planned(tools, OPEN, depth=2).strong
    assert _rendered(_planned(tools, OPEN, depth=3)) == (
        'c1 = f()\nif "a" in c1:\n    c2 = g(a=c1.a)\n    return c2\nelse:\n    return c1.b'
    )


def test_the_side_lacking_a_key_calls_on_with_what_its_absence_shows() -> None:
    """A strong program calls `g` on the `b` a value lacking `a` carries, and a weak one does on
    the side lacking `a`, where `a` meets the goal without lying inside it."""
    calling = 'c1 = f()\nif "a" in c1:\n    return c1.a\nelse:\n    c2 = g(b=c1.b)\n    return c2'
    tools = [
        _tool("f", _record({"a": OPEN, "b": _kind("b")}) | EITHER),
        _tool("g", OPEN, b=_kind("b")),
    ]
    found = _planned(tools, OPEN)
    assert found.strong
    assert _rendered(found) == calling
    both = {"enum": ["open", "shut"]}
    tools[0] = _tool("f", _record({"a": both, "b": _kind("b")}) | EITHER)
    found = _planned(tools, OPEN)
    assert not found.strong
    assert _rendered(found).endswith("\nelse:\n    c2 = g(b=c1.b)\n    return c2")


def test_what_a_key_s_absence_shows_is_asked_once_a_search_and_of_the_other_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked = []
    absence = Contract.absence

    def counted(self: Contract, record: Any, keys: Any, heads: Any) -> Any:
        asked.append((list(keys), [slot.path for slot in heads]))
        return absence(self, record, keys, heads)

    monkeypatch.setattr(Contract, "absence", counted)
    f = _tool("f", _record({"a": OPEN, "b": _kind("b")}) | EITHER)
    assert _planned([f, _tool("g", OPEN, b=_kind("b"))], OPEN).strong
    assert asked == [(["a"], [("b",)])]


#: A record whose `label` is the goal, and the value that may stand for no record.
_LABELED, _NULL = _record({"label": OPEN}, "label"), {"type": "null"}
#: The program reading `label` past a test that `r` is no null, stopping on the null.
_PAST_NULL = "c1 = f()\nif c1.r not in (None,):\n    return c1.r.label\nelse:\n    stop(c1.r)"


@pytest.mark.parametrize(
    "nullable",
    [
        _LABELED | {"type": ["object", "null"]},
        {"anyOf": [_LABELED, _NULL]},
        {"oneOf": [_NULL, _LABELED]},
        {"anyOf": [{"$ref": "#/$defs/R"}, _NULL], "default": None},
    ],
    ids=["a-type-list", "an-anyOf", "a-oneOf", "a-reference"],
)
def test_a_field_of_a_value_that_may_be_null_is_read_past_a_test_that_it_is_none(
    nullable: dict[str, Any],
) -> None:
    """Past a test that ``r`` is no null, the annotation leaves it the record (Castagna et al. 2022,
    §1), as each spelling of an optional record writes it; the stop is on the null."""
    output = _record({"r": nullable}, "r") | {"$defs": {"R": _LABELED}}
    found = _planned([_tool("f", output)], OPEN)
    assert _rendered(found) == _PAST_NULL
    assert [(gap.where, gap.ref, gap.examples) for gap in found.uncovered] == [
        ("else", "c1.r", (None,))
    ]


def test_a_null_test_is_written_with_the_tests_around_it() -> None:
    """A result that may be null, a record that may lack the key, and one below a key: each test
    in its place, the outer first."""
    maybe = {"anyOf": [_LABELED, _NULL]}
    assert _rendered(_planned([_tool("f", maybe)], OPEN)) == (
        "c1 = f()\nif c1 not in (None,):\n    return c1.label\nelse:\n    stop(c1)"
    )
    lacking = {"anyOf": [_record({"label": OPEN}), _NULL]}
    assert _rendered(_planned([_tool("f", _record({"r": lacking}, "r"))], OPEN)) == (
        'c1 = f()\nif c1.r not in (None,):\n    if "label" in c1.r:\n        return c1.r.label\n'
        "    else:\n        stop(c1.r)\nelse:\n    stop(c1.r)"
    )
    assert _rendered(_planned([_tool("f", _record({"r": maybe}))], OPEN)) == (
        'c1 = f()\nif "r" in c1:\n    if c1.r not in (None,):\n        return c1.r.label\n'
        "    else:\n        stop(c1.r)\nelse:\n    stop(c1)"
    )


def test_a_value_past_a_null_test_is_held_narrowed_and_passed_whole() -> None:
    """`g` takes the record, no null, and its label: past the test `c1.r` lies inside its argument
    and its label is held, and the side where it is null stops on it."""
    ok = {"const": "ok"}
    output = _record({"r": {"anyOf": [_LABELED, _NULL]}}, "r")
    given = [_tool("f", output), _tool("g", _record({"ok": ok}, "ok"), r=_LABELED, n=OPEN)]
    found = _planned(given, ok)
    assert _rendered(found) == (
        "c1 = f()\nif c1.r not in (None,):\n    c2 = g(r=c1.r, n=c1.r.label)\n    return c2.ok\n"
        "else:\n    stop(c1.r)"
    )
    assert [(gap.where, gap.ref, gap.examples) for gap in found.uncovered] == [
        ("else", "c1.r", (None,))
    ]


def test_a_value_its_schema_lists_beside_a_record_is_the_member_tested() -> None:
    """A `false` or an empty list standing for no record is tested as a null is; an object the
    schema lists stays on the record's side, and an infinity, which no program writes, leaves
    no test."""
    for member, written in [(False, "False"), ([], "[]")]:
        output = _record({"r": {"anyOf": [_LABELED, {"const": member}]}}, "r")
        found = _planned([_tool("f", output)], OPEN)
        assert _rendered(found) == _PAST_NULL.replace("None", written)
    listing = {"anyOf": [_LABELED, {"const": {"label": "open"}}, _NULL]}
    assert [one.members for one in _tool("f", _record({"r": listing}, "r")).optional()] == [(None,)]
    for infinite in ({"const": float("inf")}, {"enum": [None, float("-inf")]}):
        output = _record({"r": {"anyOf": [_LABELED, infinite]}}, "r")
        assert _tool("f", output).optional() == ()


@pytest.mark.parametrize(
    "shape",
    [
        {"anyOf": [_LABELED, {"type": "string"}, _NULL]},
        {"enum": [None, {"label": "open"}]},
        {"oneOf": [_NULL, _record({"label": False}, "label")]},
    ],
    ids=["a-string-beside", "a-listing-of-every-value", "an-empty-record"],
)
def test_no_member_test_is_read_where_the_rest_may_be_no_record(shape: dict[str, Any]) -> None:
    """A value that may be a string past the members is no record; one whose schema lists every
    value is told by a test of its members into the goal; one always null leaves nothing."""
    f = _tool("f", _record({"r": shape}, "r"))
    assert f.optional() == ()
    found = plan({"f": f}, read_task("t", {}, OPEN))
    assert found.program is None


def test_a_record_past_a_null_test_is_read_through_its_one_object_branch() -> None:
    """Past the test the value is the one branch admitting an object, whose schema admits the
    objects the value may be: two such branches are read as written, which opens no field."""
    two = {"anyOf": [_LABELED, _record({"label": SHUT}, "label"), _NULL]}
    for shape, opened in [({"anyOf": [_LABELED, _NULL]}, [("r", "label")]), (two, [])]:
        f = _tool("f", _record({"r": shape}, "r"))
        (one,) = f.optional()
        assert [slot.path for slot in one.opened] == opened
        assert one.narrowed is not None
        read = compiled(Compiler(one.narrowed.root), one.narrowed.schema)
        assert one.narrowed.values.relation_to(read) in {"subset", "equal"}
    assert _planned([_tool("f", _record({"r": two}, "r"))], OPEN).program is None


@pytest.mark.parametrize(
    "nullable",
    [{"anyOf": [_LABELED, _NULL]}, _LABELED | {"type": ["object", "null"]}],
    ids=["an-anyOf", "a-type-list"],
)
def test_a_side_among_the_members_holds_the_value_narrowed_into_a_strong_program(
    nullable: dict[str, Any],
) -> None:
    """`h` takes the null: the side where `r` is null calls it, and the program is strong."""
    output = _record({"r": nullable}, "r")
    given = [_tool("f", output), _tool("h", _LABELED, r=_NULL)]
    found = _planned(given, OPEN)
    assert found.strong
    assert _rendered(found) == (
        "c1 = f()\nif c1.r not in (None,):\n    return c1.r.label\nelse:\n"
        "    c2 = h(r=c1.r)\n    return c2.label"
    )


def test_a_value_a_test_narrows_is_held_in_the_cells_both_leave_it() -> None:
    """What a path knows of a value stays known (Bonet and Geffner 2011, Prop. 3): a test of a
    value the path holds narrows it to the cells it had and the test leaves, and holds a field
    it did not hold beside the rest."""
    r, s, t = Ref("c1", ("r",)), Ref("c1", ("s",)), Ref("c1", ("t",))
    state = _State(((r, frozenset({1, 2})), (s, frozenset({5}))), frozenset(), 1)
    held = _holding(state, [(r, frozenset({2, 3})), (t, frozenset({4}))])
    assert held.refs == ((r, frozenset({2})), (s, frozenset({5})), (t, frozenset({4})))


def test_a_null_test_the_companion_cannot_read_is_not_written() -> None:
    """A reference one object holds under two bases is refused read apart: no test is read."""
    shared: dict[str, Any] = {"$ref": "#/$defs/U"}
    resources = [
        {
            "$id": f"https://example.com/{name}",
            "$defs": {"U": _LABELED},
            "type": "object",
            "properties": {"k": {"anyOf": [shared, _NULL]}},
            "required": ["k"],
        }
        for name in ("one", "two")
    ]
    output = {
        "$id": "https://example.com/root",
        "type": "object",
        "properties": {"a": resources[0], "b": resources[1]},
        "required": ["a"],
    }
    get = _tool("f", output)
    assert ("a", "k") in [slot.path for slot in get.results]
    assert [one.path for one in get.optional() if one.members] == []


def test_a_null_test_and_a_key_no_value_carries_with_it_clash() -> None:
    """A value carrying `a` has a null `r`: no value passes the key test and the null test."""
    output = {
        "type": "object",
        "properties": {"a": COUNT, "r": {"anyOf": [_LABELED, _NULL]}},
        "required": ["r"],
        "oneOf": [{"required": ["a"], "properties": {"r": _NULL}}, {"not": {"required": ["a"]}}],
    }
    f = _tool("f", output)
    assert f.carries(((("a",), ()), (("r",), (None,)))) is False
    assert f.carries(((("r",), (None,)),)) is True
    assert f.carries(((("a",), ()),)) is True


def test_a_field_a_null_test_opens_is_named_by_no_reason_saying_none_is_written() -> None:
    """Within a bound too short for the test, the reason claims no field a test of members tells
    apart is beyond the search."""
    output = _record({"r": _LABELED | {"type": ["object", "null"]}}, "r")
    found = _planned([_tool("f", output)], OPEN, depth=1)
    assert found.program is None
    assert found.reason is not None
    assert "may be no object" not in found.reason
