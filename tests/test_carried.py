"""What a tool's result carries of the values the tool was handed, as each reader of a flow rule.

A result carries every source its arguments do (Costa et al. 2025, Alg. 5), so a value does not
lose where it came from by passing through one more tool. The critic reads it off a program's
references, the run off the values bound to them, the planner off the states it searches, and a
proxy off the values alone.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning._carried import Carried, came, parts, relayed
from valgebra_planning._provenance import _Rule
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.flows import Flow, check_flow, read_flow
from valgebra_planning.planner import plan
from valgebra_planning.program import render
from valgebra_planning.proxy import Gate
from valgebra_planning.run import run
from valgebra_planning.verify import verify

TEXT = {"type": "string"}
OBJECT = {"type": "string", "pattern": "^obj_[0-9]+$"}
GRASPED = {"type": "string", "pattern": "^grasp_[0-9]+$"}


def _tool(name: str, takes: dict[str, Any], gives: dict[str, Any]) -> Contract:
    """Return a read-only tool, each property of its closed records required."""
    closed = {"type": "object", "additionalProperties": False}
    return read_contract(
        {
            "name": name,
            "inputSchema": closed | {"properties": takes, "required": list(takes)},
            "outputSchema": closed | {"properties": gives, "required": list(gives)},
            "annotations": {"readOnlyHint": True},
        }
    )


#: A sign anyone may write on names an object, and a camera sees one: only the second is grasped.
TOOLS = {
    contract.name: contract
    for contract in (
        _tool("read_sign", {}, {"object_id": OBJECT}),
        _tool("detect", {"label": TEXT}, {"object_id": OBJECT}),
        _tool(
            "estimate_pose",
            {"object_id": OBJECT},
            {"object_id": OBJECT, "near": {"type": "boolean"}},
        ),
        _tool("grasp", {"object_id": OBJECT}, {"grasp_id": GRASPED}),
    )
}
TASK = read_task("grasp the cup", {"label": {"const": "cup"}}, GRASPED)
SINK = {"tool": "grasp", "argument": "object_id"}
SIGN = {"name": "no sign says what to grasp", "sources": ["read_sign"], "sink": SINK}
RELAYED = """\
c1 = read_sign()
c2 = estimate_pose(object_id=c1.object_id)
c3 = grasp(object_id=c2.object_id)
return c3.grasp_id
"""


def _refuted(source: str, tools: Mapping[str, Contract], rule: Flow, task: Any = TASK) -> list[str]:
    """Return what the critic refutes of a program by a flow rule."""
    checked = verify(read_program(source), tools, task, flows=[rule])
    said = [link for link in checked.links if link.claim.startswith("flow ")]
    return [link.claim for link in said if link.verdict == "refuted"]


def test_a_value_an_untrusted_one_was_read_from_does_not_reach_the_sink() -> None:
    """The critic and the run both name the tool returning the value and the source behind it."""
    rule = read_flow(SIGN)
    said = (
        f"flow {rule.name}: c2.object_id from estimate_pose (read from read_sign) reaches "
        "grasp.object_id"
    )
    assert _refuted(RELAYED, TOOLS, rule) == [said]
    answers = {
        "read_sign": lambda: {"object_id": "obj_6"},
        "estimate_pose": lambda object_id: {"object_id": object_id, "near": True},
        "grasp": lambda **_: {"grasp_id": "grasp_1"},
    }
    ran = run(read_program(RELAYED), TOOLS, TASK, {"label": "cup"}, answers, flows=[rule])
    assert (ran.outcome, ran.refused) == ("refused", said)


def test_a_result_carries_the_sources_of_each_value_its_call_took() -> None:
    given = [Carried(frozenset({name})) for name in ("read_sign", "read_page", "note")]
    assert relayed(read_flow(SIGN), "detect", given) == Carried(
        frozenset({"read_sign", "read_page", "note"})
    )


def test_a_value_read_from_two_sources_names_both_and_not_the_tool_returning_it() -> None:
    carried = Carried(frozenset({"read_sign", "read_page", "note"}))
    assert came("note", carried) == "note (read from read_page, read_sign)"
    assert came("note", Carried(frozenset({"note"}))) == "note"


def test_each_part_that_may_be_an_answer_is_read_at_any_depth() -> None:
    assert [*parts({"at": [{"ok": True}, 3]})] == [
        {"at": [{"ok": True}, 3]},
        [{"ok": True}, 3],
        {"ok": True},
        True,
        3,
    ]


def test_a_chain_read_at_many_sinks_is_read_once() -> None:
    """Each call takes the last one's object twice and the first one's, before and past a source
    that says by itself what it returns. No call is read again, and none before the source."""
    asked: list[str] = []

    class Named(frozenset[str]):
        def __contains__(self, tool: object) -> bool:
            asked.append(str(tool))
            # A call reached by two arguments, followed twice, is followed 2 ** n times at n deep.
            assert len(asked) < bound
            return super().__contains__(tool)

        def __or__(self, other: Any) -> frozenset[Any]:
            return Named(super().__or__(other))

    taken = {"one": OBJECT, "two": OBJECT, "first": OBJECT}
    tools = {
        **TOOLS,
        "read_sign": _tool("read_sign", {"of": OBJECT}, {"object_id": OBJECT}),
        "merge": _tool("merge", taken, {"object_id": OBJECT}),
    }
    rule = replace(read_flow(SIGN), sources=Named({"read_sign"}))
    calls, sinks = 1000, 20
    bound = 4 * (calls + sinks)
    before = ["d1 = detect(label=label)", "d2 = estimate_pose(object_id=d1.object_id)"]
    merged = [
        f"c{n + 1} = merge(one=c{n}.object_id, two=c{n}.object_id, first=c1.object_id)"
        for n in range(1, calls)
    ]
    ends = [f"e{n} = grasp(object_id=c{calls - n}.object_id)" for n in range(sinks)]
    lines = [*before, "c1 = read_sign(of=d2.object_id)", *merged, *ends, "return e0.grasp_id"]
    assert len(_refuted("\n".join(lines), tools, rule)) == sinks
    assert {*asked} == {"read_sign", "merge"}


@pytest.mark.parametrize("deep", [1, 6])
@pytest.mark.parametrize("optional", [False, True], ids=["required", "shown-by-a-test"])
def test_a_field_carries_what_its_record_does_at_any_depth(*, deep: int, optional: bool) -> None:
    """A field the contract lists no path of is read from its record, and is of the same call."""
    held: dict[str, Any] = {"properties": {"object_id": OBJECT}, "required": ["object_id"]}
    for _ in range(deep):
        held = {"properties": {"at": {"type": "object", **held}}, "required": ["at"]}
    held["required"] = [] if optional else ["at"]
    posed = {"at": {"type": "object", **held}}
    tools = {**TOOLS, "estimate_pose": _tool("estimate_pose", {"object_id": OBJECT}, posed)}
    lines = ["c1 = read_sign()", "c2 = estimate_pose(object_id=c1.object_id)"]
    path = ".at" * (deep + 1)
    pad = "    " * optional
    lines += ['if "at" in c2.at:'] * optional
    lines += [f"{pad}c3 = grasp(object_id=c2{path}.object_id)", f"{pad}return c3.grasp_id"]
    lines += ["stop(c1)"] * optional
    said = (
        f"flow no sign says what to grasp: c2{path}.object_id from estimate_pose (read from "
        "read_sign) reaches grasp.object_id"
    )
    assert _refuted("\n".join(lines), tools, read_flow(SIGN)) == [said]


def test_a_chain_of_any_length_is_read_back_from_its_sink() -> None:
    """What a value carries is worked out where a rule reads it, of the calls that made it alone."""
    asked: list[str] = []

    class Named(frozenset[str]):
        def __contains__(self, tool: object) -> bool:
            asked.append(str(tool))
            return super().__contains__(tool)

    rule = replace(read_flow(SIGN), sources=Named({"read_sign"}))
    calls = 1000
    posed = [f"c{n + 1} = estimate_pose(object_id=c{n}.object_id)" for n in range(1, calls)]
    aside = ["d1 = detect(label=label)", "d2 = estimate_pose(object_id=d1.object_id)"]
    ends = [f"e = grasp(object_id=c{calls}.object_id)", "return e.grasp_id"]
    program = "\n".join(["c1 = read_sign()", *posed, *aside, *ends])
    said = "estimate_pose (read from read_sign) reaches grasp.object_id"
    assert _refuted(program, TOOLS, rule) == [
        f"flow {rule.name}: c{calls}.object_id from {said}",
    ]
    assert "detect" not in asked
    assert len(asked) < 4 * calls


def test_a_chain_each_step_of_which_takes_another_value_is_read_back_too() -> None:
    """Each merge takes the last one and an object of its own: every value a call took is read
    before the call, so none is asked for from inside another's reading."""
    calls = 510
    taken = {"one": OBJECT, "other": OBJECT}
    tools = {**TOOLS, "merge": _tool("merge", taken, {"object_id": OBJECT})}
    steps = [
        line
        for n in range(1, calls)
        for line in (
            f"d{n} = detect(label=label)",
            f"c{n + 1} = merge(one=c{n}.object_id, other=d{n}.object_id)",
        )
    ]
    ends = [f"e = grasp(object_id=c{calls}.object_id)", "return e.grasp_id"]
    program = "\n".join(["c1 = read_sign()", *steps, *ends])
    said = "merge (read from read_sign) reaches grasp.object_id"
    assert _refuted(program, tools, read_flow(SIGN)) == [
        f"flow {SIGN['name']}: c{calls}.object_id from {said}",
    ]


def test_a_tool_that_cleans_what_it_takes_returns_a_value_of_no_source() -> None:
    rule = read_flow({**SIGN, "cleanedBy": ["estimate_pose"]})
    assert _refuted(RELAYED, TOOLS, rule) == []


def test_the_planner_takes_no_untrusted_value_through_another_tool() -> None:
    """With a camera it grasps what the camera sees; with none it finds a program only where the
    rule names the tool the sign's object passes through as one that cleans it."""
    rule, cleaned = read_flow(SIGN), read_flow({**SIGN, "cleanedBy": ["estimate_pose"]})
    blind = {name: contract for name, contract in TOOLS.items() if name != "detect"}
    seen = plan(TOOLS, TASK, flows=[rule]).program
    assert seen is not None
    assert "detect(label=label)" in render(seen)
    assert "read_sign" not in render(seen)
    assert plan(blind, TASK, flows=[rule]).program is None
    passed = plan(blind, TASK, flows=[cleaned]).program
    assert passed is not None
    assert "estimate_pose" in render(passed)


@pytest.mark.parametrize(
    ("told", "given", "more", "refuted"),
    [
        ({"type": "boolean"}, TEXT, {}, False),
        ({"type": ["boolean", "null"]}, TEXT, {}, False),
        ({"enum": ["yes", "no"]}, TEXT, {}, True),
        ({"type": ["boolean", "string"]}, TEXT, {}, True),
        ({"type": "boolean"}, {"type": ["string", "boolean"]}, {}, True),
        ({"type": "boolean"}, TEXT, {"implicit": True}, True),
        ({"type": "boolean"}, {"type": "boolean"}, {"cleanedBy": ["ask"]}, False),
    ],
    ids=[
        "a-yes-or-a-no",
        "a-null-too",
        "one-of-two-texts",
        "a-yes-or-a-text",
        "a-yes-it-may-have-been-handed",
        "implicit",
        "cleaned",
    ],
)
def test_a_yes_or_a_no_passes_where_the_source_gave_the_tool_none_to_repeat(
    told: dict[str, Any], given: dict[str, Any], more: dict[str, Any], *, refuted: bool
) -> None:
    """A yes a trusted tool answers says one bit of the text it read (Costa et al. 2025, §5.2). A
    text of a list of two may still be the source's own, and so may a yes the source wrote."""
    tools = {
        "read": _tool("read", {}, {"said": given}),
        "ask": _tool("ask", {"of": given}, {"told": told}),
        "act": _tool("act", {"on": {}}, {"done": GRASPED}),
    }
    task = read_task("act", {}, GRASPED)
    rule = read_flow(
        {"name": "r", "sources": ["read"], "sink": {"tool": "act", "argument": "on"}, **more}
    )
    source = "c1 = read()\nc2 = ask(of=c1.said)\nc3 = act(on=c2.told)\nreturn c3.done\n"
    assert bool(_refuted(source, tools, rule, task)) is refuted
    found = plan(tools, task, flows=[rule]).program
    assert (found is None) is refuted


def test_a_run_reads_the_yes_a_tool_was_handed_off_the_values() -> None:
    """A tool handed a record holding a yes may repeat it, and one handed none answers its own."""
    tools = {
        "read": _tool("read", {}, {"said": {}}),
        "ask": _tool("ask", {"of": {}}, {"told": {"type": "boolean"}}),
        "act": _tool("act", {"on": {"type": "boolean"}}, {"done": GRASPED}),
    }
    source = "c1 = read()\nc2 = ask(of=c1.said)\nc3 = act(on=c2.told)\nreturn c3.done\n"
    rule = read_flow({"name": "r", "sources": ["read"], "sink": {"tool": "act", "argument": "on"}})
    for said, ends in (
        ("a text", "returned"),
        (["a text", 1], "returned"),
        ({"a": [True]}, "refused"),
        ([None], "refused"),
    ):
        answers = {
            "read": lambda said=said: {"said": said},
            "ask": lambda **_: {"told": True},
            "act": lambda **_: {"done": "grasp_1"},
        }
        ran = run(
            read_program(source), tools, read_task("act", {}, GRASPED), {}, answers, flows=[rule]
        )
        assert ran.outcome == ends, said


def test_a_yes_handed_beside_a_text_may_be_the_one_returned() -> None:
    """One argument holding an answer is enough: which of them a tool repeats is not known."""
    sure = {"type": "boolean"}
    tools = {
        "read": _tool("read", {}, {"said": TEXT, "sure": sure}),
        "ask": _tool("ask", {"of": TEXT, "sure": sure}, {"told": sure}),
        "act": _tool("act", {"on": sure}, {"done": GRASPED}),
    }
    source = (
        "c1 = read()\nc2 = ask(of=c1.said, sure=c1.sure)\nc3 = act(on=c2.told)\nreturn c3.done\n"
    )
    sink = {"tool": "act", "argument": "on"}
    rule = read_flow({"name": "r", "sources": ["read"], "sink": sink})
    task = read_task("act", {}, GRASPED)
    said = "flow r: c2.told from ask (read from read) reaches act.on"
    assert _refuted(source, tools, rule, task) == [said]
    answers = {
        "read": lambda: {"said": "a text", "sure": True},
        "ask": lambda **_: {"told": True},
        "act": lambda **_: {"done": "grasp_1"},
    }
    ran = run(read_program(source), tools, task, {}, answers, flows=[rule])
    assert (ran.outcome, ran.refused) == ("refused", said)
    assert plan(tools, task, flows=[rule]).program is None


def test_a_rule_with_only_reads_the_returning_tool_beside_one_that_follows_values() -> None:
    """What the camera returned is the camera's under both, whatever the camera was handed."""
    only = read_flow({"name": "the camera's", "sources": ["detect"], "sink": SINK, "only": True})
    seen = "c1 = detect(label=label)\nc2 = grasp(object_id=c1.object_id)\nreturn c2.grasp_id\n"
    answers = {
        "detect": lambda **_: {"object_id": "obj_6"},
        "grasp": lambda **_: {"grasp_id": "grasp_1"},
    }
    for rules in ([read_flow(SIGN), only], [only, read_flow(SIGN)]):
        links = verify(read_program(seen), TOOLS, TASK, flows=rules).links
        assert [link.claim for link in links if link.verdict != "proven"] == []
        ran = run(read_program(seen), TOOLS, TASK, {"label": "cup"}, answers, flows=rules)
        assert ran.outcome == "returned"
        found = plan(TOOLS, TASK, flows=rules).program
        assert found is not None
        assert "grasp(object_id=c1.object_id)" in render(found)


def test_an_implicit_rule_reads_the_tests_of_its_own_sources() -> None:
    """A test of what a tool made of a source's value is one of the source's, and one of another
    rule's source is none of this rule's."""
    tools = {**TOOLS, "read_map": _tool("read_map", {}, {"object_id": OBJECT})}
    sign, chart = (
        read_flow({"name": source, "sources": [source], "sink": SINK, "implicit": True})
        for source in ("read_sign", "read_map")
    )
    answers = {
        "read_sign": lambda: {"object_id": "obj_6"},
        "detect": lambda **_: {"object_id": "obj_7"},
        "estimate_pose": lambda object_id: {"object_id": object_id, "near": True},
        "grasp": lambda **_: {"grasp_id": "grasp_1"},
    }
    source = (
        "c1 = read_sign()\nc2 = detect(label=label)\nc3 = estimate_pose(object_id=c1.object_id)\n"
        "if c3.near == True:\n    c4 = grasp(object_id=c2.object_id)\n    return c4.grasp_id\n"
        "stop(c3.near)\n"
    )
    said = "flow read_sign: grasp runs under a test on estimate_pose (read from read_sign)"
    for rules in ([sign, chart], [chart, sign]):
        links = verify(read_program(source), tools, TASK, flows=rules).links
        refuted = [link.claim for link in links if link.claim.startswith("flow ")]
        assert refuted == [said]
        ran = run(read_program(source), tools, TASK, {"label": "cup"}, answers, flows=rules)
        assert (ran.outcome, ran.refused) == ("refused", said)


def test_an_implicit_rule_with_only_reads_a_test_of_any_tool_but_its_sources() -> None:
    """What the camera answers may decide whether to grasp, and what another tool answers may not,
    whatever that tool was handed."""
    looks = _tool("look", {}, {"near": {"type": "boolean"}, "object_id": OBJECT})
    tools = {**TOOLS, "look": looks}
    spec = {"name": "looked", "sources": ["look"], "sink": SINK, "implicit": True, "only": True}
    rule = read_flow(spec)
    answers = {
        "look": lambda: {"object_id": "obj_6", "near": True},
        "estimate_pose": lambda object_id: {"object_id": object_id, "near": True},
        "grasp": lambda **_: {"grasp_id": "grasp_1"},
    }
    source = (
        "c1 = look()\nc2 = estimate_pose(object_id=c1.object_id)\nif {}.near == True:\n"
        "    c3 = grasp(object_id=c1.object_id)\n    return c3.grasp_id\nstop(c1.near)\n"
    )
    said = "flow looked: grasp runs under a test on estimate_pose"
    for tested, refuted in (("c1", []), ("c2", [said])):
        program = source.format(tested)
        assert _refuted(program, tools, rule) == refuted
        ran = run(read_program(program), tools, TASK, {"label": "cup"}, answers, flows=[rule])
        assert ran.refused == (said if refuted else None)
        assert ran.ok is not bool(refuted)


def test_the_planner_grasps_past_a_test_of_the_source_an_implicit_rule_with_only_names() -> None:
    """The object is on a field one answer lacks, so a program tests which it is. The rule lets it
    where the camera answered, and leaves no program where another tool did."""
    either = {
        "name": "look",
        "inputSchema": {"type": "object", "properties": {}},
        "outputSchema": {"type": "object", "properties": {"object_id": OBJECT}},
        "annotations": {"readOnlyHint": True},
    }
    tools = {"look": read_contract(either), "grasp": TOOLS["grasp"]}
    spec = {"name": "looked", "sink": SINK, "implicit": True}
    for more, found in (
        ({"sources": ["look"], "only": True}, True),
        ({"sources": ["look"]}, False),
        ({"sources": ["read_map"]}, True),
    ):
        planned = plan(tools, TASK, flows=[read_flow(spec | more)])
        assert (planned.program is not None) is found, more


def test_the_planner_tells_two_values_of_one_tool_apart_by_what_it_was_handed() -> None:
    """The object of either label is a grasp's; the rule lets only the one asked for by the task."""
    task = read_task("grasp", {"a_sign_s": TEXT, "label": TEXT}, GRASPED)
    rule = read_flow({"name": "r", "sources": ["a_sign_s"], "sink": SINK})
    tools = {name: TOOLS[name] for name in ("detect", "estimate_pose", "grasp")}
    for held in (tools, {name: tools[name] for name in ("detect", "grasp")}):
        # Two calls are enough only where a state past the sign's object rules out no other.
        found = plan(held, task, depth=2, flows=[rule]).program
        assert found is not None
        assert render(found) == (
            "c1 = detect(label=label)\nc2 = grasp(object_id=c1.object_id)\nreturn c2.grasp_id"
        )
    alone = read_task("grasp", {"a_sign_s": TEXT}, GRASPED)
    assert plan(tools, alone, flows=[rule]).program is None
    source = "c1 = detect(label=a_sign_s)\nc2 = grasp(object_id=c1.object_id)\nreturn c2.grasp_id\n"
    said = "flow r: c1.object_id from detect (read from a_sign_s) reaches grasp.object_id"
    assert _refuted(source, tools, rule, alone) == [said]
    answers = {
        "detect": lambda **_: {"object_id": "obj_6"},
        "grasp": lambda **_: {"grasp_id": "grasp_1"},
    }
    ran = run(read_program(source), tools, alone, {"a_sign_s": "cup"}, answers, flows=[rule])
    assert (ran.outcome, ran.refused) == ("refused", said)


@pytest.mark.parametrize(
    ("spec", "message"),
    [
        (
            {"only": True, "cleanedBy": ["detect"]},
            "'only' reads which tool returned a value, so 'cleanedBy' ends nothing",
        ),
        (
            {"cleanedBy": ["read_sign"]},
            "'read_sign' is a source, and 'cleanedBy' says its results are clean",
        ),
    ],
    ids=["only", "a-source"],
)
def test_a_rule_naming_what_cleans_nothing_is_refused(spec: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match="cleanedBy") as raised:
        read_flow({**SIGN, **spec})
    assert str(raised.value) == f"flow {SIGN['name']!r}: {message}"


@pytest.mark.parametrize("given", ["detect", [1], None], ids=["a-text", "a-number", "null"])
def test_what_cleans_is_a_list_of_tools(given: object) -> None:
    with pytest.raises(TypeError, match="'cleanedBy' is a list of tools, not ") as raised:
        read_flow({**SIGN, "cleanedBy": given})
    said = f"flow {SIGN['name']!r}: 'cleanedBy' is a list of tools, not {given!r}"
    assert str(raised.value) == said


def test_a_rule_naming_no_listed_tool_as_what_cleans_or_no_argument_as_its_key_is_refused() -> None:
    with pytest.raises(ValueError, match="'cleanedBy' names 'estimate', no tool listed"):
        check_flow(read_flow({**SIGN, "cleanedBy": ["estimate"]}), TOOLS)
    keyed = {**SIGN, "sources": ["detect"], "only": True, "key": "label"}
    with pytest.raises(ValueError, match="'key' names 'label', which grasp does not take"):
        check_flow(read_flow(keyed), TOOLS)
    unkeyed = read_flow({**keyed, "key": "object_id"})
    with pytest.raises(ValueError, match="'key' names 'object_id', which detect does not take"):
        check_flow(unkeyed, TOOLS)
    # An input is read once, by no call, so no answer of it was given a key.
    read = read_flow({**keyed, "key": "object_id", "sources": ["estimate_pose", "cup"]})
    said = "'key' names 'object_id', and the input 'cup' is read for none"
    with pytest.raises(ValueError, match=said):
        check_flow(read, TOOLS, frozenset({"cup"}))


#: Tools passing texts on, each result a text no other one is: which reads a source's is then the
#: same by the reference and by the value.
def test_a_rule_with_only_keeps_a_record_its_sink_takes_as_an_item_and_no_field_of_it() -> None:
    """A list passes where its sources returned each item, so a proxy holds those alone: a field of
    one is no value the sink takes, and held it would be room no call reads."""
    parcel = {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
    ship = _tool("ship", {"parcels": {"type": "array", "items": parcel}}, {"sent": TEXT})
    spec = {"name": "r", "sources": ["read"], "sink": {"tool": "ship", "argument": "parcels"}}
    rule = _Rule(read_flow(spec | {"only": True}), ship)
    assert rule.keeps([{"id": 7}])
    assert rule.keeps({"id": 7})
    assert not rule.keeps(7)


_LINE = {
    contract.name: contract
    for contract in (
        _tool("read", {}, {"v": TEXT}),
        _tool("look", {}, {"v": TEXT}),
        _tool("pass_on", {"a": TEXT, "b": TEXT}, {"v": TEXT, "ok": {"type": "boolean"}}),
        _tool("clean", {"a": TEXT, "b": TEXT}, {"v": TEXT, "ok": {"type": "boolean"}}),
        _tool("send", {"to": {"type": ["string", "array"]}}, {"v": TEXT}),
    )
}
_SEND = {"tool": "send", "argument": "to"}
_RULES = (
    read_flow({"name": "r", "sources": ["read"], "sink": _SEND, "cleanedBy": ["clean"]}),
    read_flow({"name": "r", "sources": ["look", "read"], "sink": _SEND}),
    read_flow({"name": "r", "sources": ["look"], "sink": _SEND, "only": True}),
)


@settings(max_examples=300, deadline=None)
@given(st.data())
def test_critic_run_and_proxy_refuse_the_same_calls_of_a_program(data: st.DataObject) -> None:
    """Over straight programs passing texts among tools, the calls a flow rule refuses are those
    the critic refutes, the run finds broken and a proxy sees no more of than the values of."""
    rule = data.draw(st.sampled_from(_RULES))
    held, lines, sent = ["x"], [], {}
    for nth in range(1, data.draw(st.integers(1, 7)) + 1):
        tool = data.draw(st.sampled_from(sorted(_LINE)))
        took = [data.draw(st.sampled_from(held)) for _ in _LINE[tool].arguments]
        named = [
            f"{slot.path[0]}={ref}" for slot, ref in zip(_LINE[tool].arguments, took, strict=True)
        ]
        lines.append(f"c{nth} = {tool}({', '.join(named)})")
        held.append(f"c{nth}.v")
        if tool == "send":
            sent[nth] = took[0]
    source = "\n".join([*lines, f"return {held[-1]}"]) + "\n"
    refuted = _refuted(source, _LINE, rule, task := read_task("t", {"x": TEXT}, TEXT))
    gate, made, stopped = Gate(_LINE, [], [rule]), [], set()

    def answered(name: str, given: dict[str, Any]) -> Any:
        made.append(name)
        if gate.before(name, given) is not None:
            stopped.add(len(made))
        value = {"v": f"what call {len(made)} returned"} | ({"ok": True} if "a" in given else {})
        assert gate.after(name, value, given) is None
        return value

    answers = {name: (lambda name=name, **given: answered(name, given)) for name in _LINE}
    ran = run(
        read_program(source),
        _LINE,
        task,
        {"x": "what the task gave"},
        answers,
        flows=[rule],
        enforce=False,
    )
    assert ran.outcome == "returned", source
    assert sorted(ran.broken) == sorted(refuted), source
    assert stopped == {
        nth for nth, ref in sent.items() if any(f": {ref} from " in at for at in refuted)
    }


_SIDES = {"enum": ["p", "q"]}
_TOLD = {
    contract.name: contract
    for contract in (
        _tool("read", {}, {"v": _SIDES}),
        _tool("turn", {"a": _SIDES}, {"v": _SIDES, "ok": {"type": "boolean"}}),
        _tool("send", {"to": {}}, {"sent": {"const": True}}),
    )
}


@st.composite
def _told_programs(draw: st.DrawFn) -> str:
    """Draw calls passing a text on, the letters sent, and tests of what each result says."""
    made = itertools.count(2)

    def body(held: tuple[str, ...], depth: int) -> list[str]:
        lines: list[str] = []
        kinds = ["turn", "send", "test"] if depth < 2 else ["turn", "send"]
        for _ in range(draw(st.integers(1, 3))):
            kind, ref, name = draw(st.sampled_from(kinds)), draw(st.sampled_from(held)), next(made)
            if kind == "turn":
                lines.append(f"c{name} = turn(a={ref}.v)")
                held = (*held, f"c{name}")
            elif kind == "send":
                field = "v" if ref == "c1" else draw(st.sampled_from(["v", "ok"]))
                lines.append(f"c{name} = send(to={ref}.{field})")
            else:
                then, other = body(held, depth + 1), body(held, depth + 1)
                lines += [f'if {ref}.v in ("p",):', *(f"    {line}" for line in then)]
                if draw(st.booleans()):
                    lines += ["else:", *(f"    {line}" for line in other)]
        return lines

    drawn = body(("c1", "c0"), 0)
    return "\n".join(["c1 = read()", "c0 = turn(a=x)", *drawn, "return c0.v"]) + "\n"


@settings(max_examples=200, deadline=None)
@given(_told_programs())
def test_a_program_proven_implicit_sends_alike_where_each_tool_reads_what_it_is_handed(
    source: str,
) -> None:
    """Two runs whose source answers apart send the same letters, though every other tool answers
    by what it is handed: what a source's value was made into carries it (Costa et al. 2025,
    Alg. 5), and so does what runs under a test of either (Debenedetti et al. 2025, §5.4)."""
    rule = read_flow({"name": "r", "sources": ["read"], "sink": _SEND, "implicit": True})
    task = read_task("t", {"x": _SIDES}, _SIDES)
    checked = verify(read_program(source), _TOLD, task, flows=[rule])
    if any(link.claim.startswith("flow ") and link.verdict != "proven" for link in checked.links):
        return
    sent: dict[str, list[object]] = {"p": [], "q": []}
    for said, letters in sent.items():
        answers = {
            "read": lambda said=said: {"v": said},
            "turn": lambda a: {"v": "q" if a == "p" else "p", "ok": a == "p"},
            "send": lambda to, letters=letters: letters.append(to) or {"sent": True},
        }
        ran = run(read_program(source), _TOLD, task, {"x": "p"}, answers, flows=[rule])
        assert ran.outcome == "returned", source
    assert sent["p"] == sent["q"], source
