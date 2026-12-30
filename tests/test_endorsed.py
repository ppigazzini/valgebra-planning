"""A planner tests a value a flow rule holds into the set the rule endorses."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning._search import _endorsing
from valgebra_planning.contracts import Contract, Slot, listed, read_contract, read_sets, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.flows import Flow, read_flow
from valgebra_planning.planner import Plan, plan
from valgebra_planning.policy import read_policy
from valgebra_planning.program import render
from valgebra_planning.verify import verify

TEXT = {"type": "string"}
ARRIVED = {"enum": ["arrived"]}
OPEN = {"enum": ["kitchen", "hall"]}
A_ROOM = {"type": "string", "pattern": "^room_"}


def _record(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": [*properties]}


def _library(place: object = TEXT, **signs: object) -> dict[str, Contract]:
    """Return a walk to a place, and each sign a place is read off."""
    tools = {
        name: read_contract(
            {"name": name, "inputSchema": _record({}), "outputSchema": _record({"place": shown})}
        )
        for name, shown in (signs or {"read_sign": TEXT}).items()
    }
    walk = {"name": "walk", "inputSchema": _record({"place": place})}
    tools["walk"] = read_contract(walk | {"outputSchema": _record({"status": ARRIVED})})
    return tools


def _rule(name: str = "open rooms", **said: object) -> Flow:
    spec = {"name": name, "sources": ["read_sign"], "sink": {"tool": "walk", "argument": "place"}}
    return read_flow(spec | said)


def _planned(tools: dict[str, Contract], *rules: Flow, **asked: Any) -> Plan:
    """Return the plan for an arrival, each link of which the critic proves."""
    task = read_task("arrive", asked.pop("inputs", {}), ARRIVED)
    planned = plan(tools, task, flows=rules, **asked)
    if planned.program is not None:
        asked.pop("depth", None)
        checked = verify(planned.program, tools, task, flows=rules, **asked)
        assert {link.verdict for link in checked.links} == {"proven"}
    return planned


def _written(planned: Plan) -> str:
    assert planned.program is not None, planned.reason
    return render(planned.program)


def _tested(against: str) -> str:
    return (
        f"c1 = read_sign()\nif c1.place in {against}:\n    c2 = walk(place=c1.place)\n"
        "    return c2.status\nelse:\n    stop(c1.place)"
    )


@pytest.mark.parametrize(
    "said",
    [{}, {"sources": ["badge"], "only": True}],
    ids=["a source's value", "a value of no source"],
)
def test_a_value_a_rule_holds_is_tested_into_the_set_it_endorses(said: dict[str, Any]) -> None:
    planned = _planned(_library(), _rule(endorsed=OPEN, **said))
    assert _written(planned) == _tested("('kitchen', 'hall',)")
    assert not planned.strong


#: A sign read once: a second reading breaks the rule.
ONCE = {
    "name": "one look",
    "initial": "none",
    "bad": ["twice"],
    "transitions": [
        {"from": "none", "to": "once", "tool": "read_sign"},
        {"from": "once", "to": "twice", "tool": "read_sign"},
    ],
}


@pytest.mark.parametrize("said", [{"fresh": True}, {"key": "bell"}], ids=["stale", "another key"])
def test_a_source_s_value_a_rule_lets_through_no_longer_is_tested_into_the_endorsed_set(
    said: dict[str, Any],
) -> None:
    tools = _library()
    ring = {"name": "ring", "inputSchema": _record({"place": TEXT})}
    tools["ring"] = read_contract(ring | {"outputSchema": _record({"bell": ARRIVED})})
    walk = {"name": "walk", "inputSchema": _record({"place": TEXT, "bell": ARRIVED})}
    tools["walk"] = read_contract(walk | {"outputSchema": _record({"status": {"enum": ["in"]}})})
    task, once = read_task("arrive", {}, {"enum": ["in"]}), read_policy(ONCE)
    rule = _rule(endorsed=OPEN, only=True, **said)
    planned = plan(tools, task, flows=[rule], policies=[once])
    assert _written(planned) == (
        "c1 = read_sign()\nif c1.place in ('kitchen', 'hall',):\n    c2 = ring(place=c1.place)\n"
        "    c3 = walk(place=c1.place, bell=c2.bell)\n    return c3.status\nelse:\n"
        "    stop(c1.place)"
    )
    assert planned.program is not None
    assert verify(planned.program, tools, task, flows=[rule], policies=[once]).verified


def _belled(place: object = TEXT, sink: str = "place", required: Any = None) -> dict[str, Contract]:
    """Return a walk taking, beside a place, the bell a place rings, one value of two."""
    tools = _library(read_sign=place)
    bell = {"name": "bell", "inputSchema": _record({"place": TEXT})}
    tools["bell"] = read_contract(
        bell
        | {
            "outputSchema": _record({"rung": {"enum": [1, 2]}}),
            "annotations": {"readOnlyHint": True},
        }
    )
    taken = {**_record({sink: TEXT, "rung": {"enum": [1]}}), **(required or {})}
    walk = {"name": "walk", "inputSchema": taken}
    tools["walk"] = read_contract(walk | {"outputSchema": _record({"status": ARRIVED})})
    return tools


def _rung(sink: str = "place") -> str:
    return (
        "c1 = read_sign()\nc2 = bell(place=c1.place)\nif c2.rung in walk.rung:\n"
        f"    c3 = walk({sink}=c1.place, rung=c2.rung)\n    return c3.status\nelse:\n"
        "    stop(c2.rung)"
    )


@pytest.mark.parametrize(
    ("place", "said"),
    [
        (TEXT, {"only": True}),
        (TEXT, {"only": True, "fresh": True}),
        ({"enum": ["hall"]}, {}),
    ],
    ids=["a source's value", "a source's latest value", "a value inside the endorsed set"],
)
def test_a_value_the_rule_lets_through_is_tested_into_no_set_of_it(
    place: object, said: dict[str, Any]
) -> None:
    planned = _planned(_belled(place), _rule(endorsed=OPEN, **said))
    assert _written(planned) == _rung()
    # The search tries no test of it either.
    assert planned.expanded == _planned(_belled(place)).expanded


def test_a_value_is_tested_into_no_set_a_rule_on_another_sink_endorses() -> None:
    tools = _belled()
    height = {"name": "height", "inputSchema": _record({"place": TEXT})}
    tools["height"] = read_contract(height | {"outputSchema": _record({"high": {"enum": [7]}})})
    given = _record({"place": TEXT, "rung": {"enum": [2]}, "high": {"enum": [7]}})
    climb = {"name": "climb", "inputSchema": given}
    tools["climb"] = read_contract(climb | {"outputSchema": _record({"status": ARRIVED})})
    elsewhere: dict[str, Any] = {"sink": {"tool": "climb", "argument": "place"}}
    assert "place in" not in _written(_planned(tools, _rule(endorsed=OPEN, **elsewhere)))


def test_a_value_apart_from_the_endorsed_set_is_tested_into_none() -> None:
    planned = _planned(_library(read_sign={"enum": ["lab"]}), _rule(endorsed=OPEN), depth=2)
    assert planned.program is None
    # The bound leaves no step for a test, and none cuts a path no test opens.
    assert "no path reached the bound of 2" in (planned.reason or "")


def test_an_optional_sink_the_call_leaves_out_is_given_no_test() -> None:
    planned = _planned(_belled(required={"required": ["rung"]}), _rule(endorsed=OPEN))
    assert _written(planned) == (
        "c1 = read_sign()\nc2 = bell(place=c1.place)\nif c2.rung in walk.rung:\n"
        "    c3 = walk(rung=c2.rung)\n    return c3.status\nelse:\n    stop(c2.rung)"
    )


@pytest.mark.parametrize(
    ("sets", "against"),
    [
        ({"open_rooms": OPEN, "kitchens": {"enum": ["kitchen"]}}, "sets.open_rooms"),
        ({"kitchens": {"enum": ["kitchen"]}}, "('kitchen', 'hall',)"),
        ({"rooms": {"enum": ["kitchen", "hall", "lab"]}}, "('kitchen', 'hall',)"),
    ],
    ids=["the endorsed set", "a narrower set", "a set holding a value outside it"],
)
def test_the_test_is_of_the_widest_set_whose_every_value_is_endorsed(
    sets: dict[str, Any], against: str
) -> None:
    planned = _planned(_library(), _rule(endorsed=OPEN), sets=read_sets(sets))
    assert _written(planned) == _tested(against)


def test_a_rule_endorsing_a_pattern_is_tested_by_a_set_the_library_names() -> None:
    planned = _planned(_library(), _rule(endorsed=A_ROOM), sets=read_sets({"rooms": A_ROOM}))
    assert _written(planned) == _tested("sets.rooms")


def test_a_rule_endorsing_a_pattern_is_tested_by_the_members_the_sink_lists_in_it() -> None:
    tools = _library({"enum": ["lab", "room_1", "room_2"]})
    assert _written(_planned(tools, _rule(endorsed=A_ROOM))) == _tested("('room_1', 'room_2',)")


@pytest.mark.parametrize(
    ("sign", "sets"),
    [
        ({"enum": ["lab", "room_1"]}, {}),
        ({"anyOf": [{"enum": ["lab"]}, A_ROOM]}, {"near": {"enum": ["hall", "room_1"]}}),
    ],
    ids=["a tool the rule holds", "a named set not all endorsed"],
)
def test_a_rule_endorsing_a_pattern_is_tested_by_the_members_another_set_lists_in_it(
    sign: object, sets: dict[str, Any]
) -> None:
    planned = _planned(
        _library(read_sign=sign), _rule(endorsed=A_ROOM), sets=read_sets({"any": TEXT} | sets)
    )
    assert _written(planned) == _tested("('room_1',)")


def test_a_member_a_tool_the_rule_does_not_hold_lists_is_in_no_test() -> None:
    tools = _library(read_sign=TEXT, badge={"enum": ["lab", "room_1"]})
    planned = _planned(tools, _rule(endorsed=A_ROOM), _rule("signs", sources=["badge"]))
    assert planned.program is None


def test_a_member_the_sink_does_not_take_is_in_no_test() -> None:
    tools = _library({"enum": ["hall", "lab"]})
    assert _written(_planned(tools, _rule(endorsed=OPEN))) == _tested("('hall',)")


def test_a_value_two_rules_hold_is_tested_into_the_set_of_each() -> None:
    rules = _rule(endorsed=OPEN), _rule("near rooms", endorsed={"enum": ["hall", "lab"]})
    assert _written(_planned(_library(), *rules)) == (
        "c1 = read_sign()\nif c1.place in ('kitchen', 'hall',):\n"
        "    if c1.place in ('hall', 'lab',):\n        c2 = walk(place=c1.place)\n"
        "        return c2.status\n    else:\n        stop(c1.place)\nelse:\n    stop(c1.place)"
    )


def test_a_value_the_rule_does_not_hold_is_taken_before_one_a_test_puts_in_its_set() -> None:
    tools = _library(read_sign=TEXT, badge=TEXT)
    assert _written(_planned(tools, _rule(endorsed=OPEN))) == (
        "c1 = badge()\nc2 = walk(place=c1.place)\nreturn c2.status"
    )


@pytest.mark.parametrize(
    ("said", "sink", "count"),
    [
        ({"endorsed": OPEN}, TEXT, 1),
        ({}, TEXT, 0),
        ({"endorsed": OPEN, "implicit": True}, TEXT, 0),
        ({"endorsed": OPEN}, {"enum": ["hall"]}, 0),
        ({"endorsed": OPEN}, {"enum": ["lab"]}, 0),
        ({"endorsed": A_ROOM}, TEXT, 0),
    ],
    ids=[
        "a listed set",
        "no endorsed set",
        "a rule against the influence itself",
        "a sink taking no other value",
        "a sink taking no value of it",
        "a set no test names",
    ],
)
def test_a_rule_has_a_test_only_where_one_lets_a_value_to_its_sink(
    said: dict[str, Any], sink: object, count: int
) -> None:
    found = _endorsing(_library(sink), [_rule(**said)], None)
    assert sum(map(len, found.values())) == count


@pytest.mark.parametrize(
    ("sets", "named"),
    [
        (
            {
                "a": {"enum": ["kitchen", "attic", "cellar"]},
                "b": OPEN,
                "c": {"enum": ["kitchen", "attic"]},
                "d": {"enum": ["kitchen", "cellar"]},
            },
            ["b"],
        ),
        ({"a": {"enum": ["attic"]}}, [""]),
        ({"b": OPEN, "a": OPEN}, ["a"]),
    ],
    ids=["the set the sink takes more of", "a set the sink takes none of", "two names of one set"],
)
def test_a_test_is_the_one_the_sink_takes_most_of(sets: dict[str, Any], named: list[str]) -> None:
    rule = _rule(endorsed={"enum": ["kitchen", "hall", "attic", "cellar"]})
    tools = _library({"enum": ["kitchen", "hall", "lab"]})
    found = _endorsing(tools, [rule], read_sets(sets))
    assert [test.named for test in found["walk"].values()] == named


def test_a_set_the_sink_takes_none_of_is_no_test_of_a_rule() -> None:
    sets = read_sets({"near": {"type": "string", "pattern": "^room_1"}})
    assert _endorsing(_library({"enum": ["lab"]}), [_rule(endorsed=A_ROOM)], sets) == {}


def test_a_rule_is_tested_past_one_that_needs_or_has_no_test() -> None:
    """The slot of the members it lists is the set they make, named by the rule."""
    rules = [
        _rule("no set"),
        _rule("every value", endorsed=TEXT),
        _rule("listed", endorsed=OPEN),
    ]
    (test,) = (found := _endorsing(_library(), rules, None))["walk"].values()
    assert list(found["walk"]) == [2]
    assert test.values == ("kitchen", "hall")
    members = {"enum": ["kitchen", "hall"]}
    values = listed(members["enum"])
    assert test.slot == Slot("listed", (), members, values, required=True, root=members)


def test_a_rule_whose_sink_no_tool_of_the_search_has_needs_no_test() -> None:
    tools = _library()
    assert _endorsing({"read_sign": tools["read_sign"]}, [_rule(endorsed=OPEN)], None) == {}


@pytest.mark.parametrize(
    ("said", "why"),
    [
        ({}, ""),
        ({"endorsed": OPEN, "implicit": True}, ", and the call under a test of it"),
        (
            {"endorsed": A_ROOM},
            " outside its endorsed set, which no test names: name it in `sets.json`",
        ),
    ],
    ids=["no endorsed set", "a rule against the influence itself", "a set no test names"],
)
def test_a_reason_names_the_rule_refusing_every_value_its_sink_may_take(
    said: dict[str, Any], why: str
) -> None:
    planned = _planned(_library(), _rule(**said))
    assert planned.program is None
    clause = "; flow open rooms refuses walk.place all it may take, read_sign.place"
    assert f"{clause}{why};" in f"{planned.reason};"


def test_a_reason_names_each_rule_that_leaves_its_sink_no_value() -> None:
    """A rule before one of them that leaves its sink a value, or whose sink leads to no goal,
    ends no reading of the rest, and a rule names every value it refuses."""
    tools = _library(read_sign=TEXT, badge=TEXT)
    given = _record({"place": TEXT, "note": TEXT}) | {"required": ["place"]}
    walk = {"name": "walk", "inputSchema": given}
    tools["walk"] = read_contract(walk | {"outputSchema": _record({"status": ARRIVED})})
    climb = {"name": "climb", "inputSchema": _record({"place": TEXT})}
    tools["climb"] = read_contract(climb | {"outputSchema": _record({"up": {"type": "null"}})})
    both: dict[str, Any] = {"sources": ["read_sign", "badge"]}
    rules = [
        _rule("no goal", sink={"tool": "climb", "argument": "place"}, **both),
        _rule("left out", sink={"tool": "walk", "argument": "note"}, **both),
        _rule("tested", endorsed=OPEN, **both),
        _rule("first", **both),
        _rule("second", **both),
    ]
    planned = plan(tools, read_task("arrive", {}, ARRIVED), flows=rules)
    assert planned.reason is not None
    refused = "refuses walk.place all it may take, badge.place, read_sign.place"
    clauses = f"each call the search tries; flow first {refused}; flow second {refused}; "
    assert clauses in planned.reason


OPTIONAL = {"type": "object", "properties": {"place": TEXT}}


@pytest.mark.parametrize(
    ("place", "said", "known"),
    [
        (TEXT, {"sources": ["badge"]}, {}),
        (TEXT, {"sink": {"tool": "climb", "argument": "place"}}, {}),
        (TEXT, {"sink": {"tool": "fly", "argument": "place"}}, {}),
        (TEXT, {"endorsed": OPEN}, {}),
        ({"enum": ["hall"]}, {"endorsed": OPEN}, {}),
        (TEXT, {"endorsed": A_ROOM}, {"sets": read_sets({"rooms": A_ROOM})}),
        (TEXT, {}, {"constants": {"walk": {"place": "hall"}}}),
    ],
    ids=[
        "a value the rule does not hold",
        "a sink whose result leads to no goal",
        "a sink no tool of the library has",
        "a value a test puts in the endorsed set",
        "a sink taking no value outside it",
        "a value a named set puts there",
        "a sink the task fixes",
    ],
)
def test_a_reason_names_no_rule_that_leaves_its_sink_a_value(
    place: object, said: dict[str, Any], known: dict[str, Any]
) -> None:
    tools = _library(place, read_sign=TEXT, badge={"type": "integer"})
    climb = {"name": "climb", "inputSchema": _record({"place": TEXT})}
    tools["climb"] = read_contract(climb | {"outputSchema": _record({"up": {"type": "null"}})})
    task = read_task("arrive", {}, ARRIVED, constants=known.get("constants", {}))
    # The bound cuts each path, so the plan is none whatever the rule leaves.
    planned = plan(tools, task, flows=[_rule(**said)], depth=0, sets=known.get("sets"))
    assert planned.reason is not None
    assert "flow open rooms" not in planned.reason


def test_a_reason_names_no_rule_on_a_sink_a_call_may_leave_out() -> None:
    tools = _library()
    walk = {"name": "walk", "inputSchema": OPTIONAL}
    tools["walk"] = read_contract(walk | {"outputSchema": _record({"status": ARRIVED})})
    planned = _planned(tools, _rule(), depth=0)
    assert "flow open rooms" not in (planned.reason or "")


def test_a_reason_counts_a_field_a_key_test_opens_among_what_a_sink_may_take() -> None:
    tools = _library()
    badge = {"name": "badge", "inputSchema": _record({})}
    shown = {"type": "object", "properties": {"place": TEXT}, "additionalProperties": False}
    tools["badge"] = read_contract(badge | {"outputSchema": shown})
    planned = _planned(tools, _rule(), depth=0)
    assert "flow open rooms" not in (planned.reason or "")


#: A rule on what no tool returns, which holds every value of the task's inputs.
OF_NO_TOOL: dict[str, Any] = {"endorsed": OPEN, "sources": ["badge"], "only": True}


@pytest.mark.parametrize(
    ("inputs", "said", "against"),
    [
        ({"a": {"enum": ["lab"]}, "b": TEXT}, [OF_NO_TOOL], "b"),
        ({"a": TEXT}, [{"endorsed": OPEN}, {"name": "read", "only": True}], "c1.place"),
    ],
    ids=["a value apart from the set", "a value the rule lets through"],
)
def test_a_value_is_tested_past_one_no_test_of_the_rule_reads(
    inputs: dict[str, Any], said: list[dict[str, Any]], against: str
) -> None:
    """Of the values a sink may take, the first is one the rule's test says nothing of."""
    tools = _library()
    if against == "b":
        tools.pop("read_sign")
    planned = _planned(tools, *(_rule(**one) for one in said), inputs=inputs)
    assert f"if {against} in ('kitchen', 'hall',):" in _written(planned)


def test_a_rule_with_a_key_tests_a_value_read_at_a_key_the_sink_is_not_given() -> None:
    """The sign is read by the bell of a room, and the walk is let in by another bell."""
    tools = _library()
    sign = {"name": "read_sign", "inputSchema": _record({"bell": A_ROOM})}
    tools["read_sign"] = read_contract(
        sign | {"outputSchema": _record({"place": {"enum": ["hall", "lab"]}})}
    )
    walk = {"name": "walk", "inputSchema": _record({"place": TEXT, "bell": {"enum": ["in"]}})}
    tools["walk"] = read_contract(walk | {"outputSchema": _record({"status": ARRIVED})})
    planned = _planned(
        tools,
        _rule(endorsed=OPEN, only=True, key="bell"),
        inputs={"a": A_ROOM, "b": {"enum": ["in"]}},
    )
    assert _written(planned) == (
        "c1 = read_sign(bell=a)\nif c1.place in ('kitchen', 'hall',):\n"
        "    c2 = walk(place=c1.place, bell=b)\n    return c2.status\nelse:\n    stop(c1.place)"
    )


def test_a_value_in_the_endorsed_set_is_tested_into_it_no_more() -> None:
    """Another rule refuses the walk past the test, and no second test of the value is a path the
    bound cuts: with one reading of the sign the reason says no deeper search finds a program."""
    rules, once = (_rule(endorsed=OPEN), _rule("shut")), read_policy(ONCE)
    task = read_task("arrive", {}, ARRIVED)
    planned = plan(_library(), task, flows=rules, policies=[once], depth=3)
    assert planned.program is None
    assert planned.cut == 0
    assert "no path reached the bound of 3" in (planned.reason or "")


def test_each_value_a_test_of_which_the_bound_leaves_no_step_for_is_one_path_cut() -> None:
    tools = _library(read_sign={"enum": ["lab"]}, badge=TEXT)
    rule = _rule(endorsed=OPEN, sources=["read_sign", "badge"])
    assert (_planned(tools, rule, depth=2).cut, _planned(tools, rule, depth=3).cut) == (2, 0)


def test_a_test_past_the_bound_is_a_path_cut() -> None:
    planned = _planned(_library(), _rule(endorsed=OPEN), depth=2)
    assert planned.program is None
    assert "which cut paths short of the goal" in (planned.reason or "")
    assert "flow open rooms" not in (planned.reason or "")
    assert _planned(_library(), _rule(endorsed=OPEN), depth=3).program is not None


ROOMS = ("hall", "kitchen", "lab", "room_1")
PLACES = st.one_of(
    st.lists(st.sampled_from(ROOMS), min_size=1, unique=True).map(lambda some: {"enum": some}),
    st.sampled_from([TEXT, A_ROOM, {"anyOf": [{"enum": ["lab"]}, A_ROOM]}]),
)


@settings(max_examples=150, deadline=None)
@given(data=st.data())
def test_a_plan_under_a_rule_is_proven_and_none_is_missed_that_one_test_writes(
    data: st.DataObject,
) -> None:
    """Each plan is proven, and where there is none, no test of one listing of the library is."""
    sink, sign, badge = (data.draw(PLACES) for _ in range(3))
    tools = _library(sink, read_sign=sign, badge=badge)
    held = data.draw(st.sampled_from([["read_sign"], ["badge"], ["read_sign", "badge"]]))
    endorsed = data.draw(PLACES)
    rules = [_rule(sources=held, endorsed=endorsed, only=data.draw(st.booleans()))]
    sets = {"near": data.draw(PLACES)} if data.draw(st.booleans()) else {}
    named = read_sets(sets)
    if _planned(tools, *rules, sets=named).program is not None:
        return
    task = read_task("arrive", {}, ARRIVED)
    listings = [f"({one!r},)" for shown in (sink, endorsed) for one in shown.get("enum", ())]
    for source, against in itertools.product(
        ("read_sign", "badge"), [*listings, *(f"sets.{name}" for name in sets)]
    ):
        program = read_program(_tested(against).replace("read_sign", source))
        checked = verify(program, tools, task, flows=rules, sets=named)
        assert not (checked.verified and checked.returns), render(program)
