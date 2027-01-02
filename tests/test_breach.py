"""A policy a program does not keep is told by the call that breaks it, and by the way on."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import Any, Literal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from valgebra import Validator

from valgebra_planning._instances import Instances
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.run import ATTEMPTS
from valgebra_planning.verify import Breach, _Walk, verify

TEXT = {"type": "string"}


def _record(**fields: Any) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": fields,
        "required": [*fields],
        "additionalProperties": False,
    }


TOOLS = {
    name: read_contract({"name": name, "inputSchema": passed, "outputSchema": returned})
    for name, passed, returned in (
        ("confirm", _record(object=TEXT), _record(status={"enum": ["yes", "no"]})),
        ("walk", _record(object=TEXT), _record(at=TEXT)),
        ("look", _record(), _record(seen=TEXT)),
        ("home", _record(), _record(at=TEXT)),
        ("detect", _record(), {"type": "object", "properties": {"object": TEXT}}),
        ("list", _record(), _record(all={"type": "array", "items": TEXT})),
        ("first", _record(), _record(all={"type": "array", "items": TEXT, "maxItems": 1})),
    )
}
TASK = read_task("walk", {"obj": TEXT, "other": TEXT}, True)


def _step(source: str, tool: str, target: str, **more: Any) -> dict[str, Any]:
    return {"from": source, "tool": tool, "to": target, **more}


def _policy(name: str, *steps: dict[str, Any], initial: str = "in", **more: Any) -> Policy:
    spec = {"name": name, "initial": initial, "bad": ["refused"], "transitions": [*steps]}
    return read_policy(spec | more)


YES = {"properties": {"status": {"const": "yes"}}, "required": ["status"]}
B_ALONE = {"properties": {"object": {"const": "b"}}}
ASKED = (
    _step("unasked", "confirm", "asked", result=YES),
    _step("unasked", "walk", "refused"),
    _step("asked", "walk", "unasked"),
)
REASON = "ask the person with confirm, and walk after a yes"
YES_FIRST = _policy("a walk needs a yes", *ASKED, initial="unasked", reason=REASON)
YES_EACH = _policy("a yes for each", *ASKED, initial="unasked", per="object")
HOME = _policy(
    "home after a walk",
    _step("in", "walk", "out"),
    _step("out", "home", "in"),
    bad=[],
    pending=["out"],
)
HOME_EACH = _policy(
    "home for each",
    _step("in", "walk", "out"),
    _step("out", "confirm", "in"),
    bad=[],
    pending=["out"],
    per="object",
)
ONCE = _policy(
    "one walk a visit",
    _step("in", "walk", "out"),
    _step("out", "walk", "refused"),
    _step("out", "home", "in"),
)
NEVER = _policy("no walk", _step("in", "walk", "refused"))
CONFIRM = "from unasked, confirm with status 'yes' leads to asked"


B = {"properties": {"object": {"const": "b"}}, "required": ["object"]}
#: A policy, the states held, what `walk` is passed, and each way on to where it keeps the policy.
KEPT: Mapping[str, tuple[Policy, set[str], str, list[str]]] = {
    "a way through a bad state is none": (
        _policy(
            "p",
            _step("in", "look", "seen"),
            _step("in", "walk", "refused"),
            _step("seen", "walk", "refused"),
            _step("refused", "home", "home"),
        ),
        {"in"},
        "a",
        [],
    ),
    "a bad state has no way on": (
        _policy(
            "p",
            _step("in", "look", "seen"),
            _step("in", "walk", "refused"),
            _step("refused", "home", "seen"),
        ),
        {"in", "refused"},
        "a",
        ["from in, look leads to seen"],
    ),
    "a call the guard takes whole is no other call": (
        _policy("p", _step("in", "walk", "refused", arguments=B), _step("in", "walk", "out")),
        {"in"},
        "b",
        [],
    ),
    "a call leading where this one breaks the policy": (
        _policy(
            "p",
            _step("in", "walk", "out", arguments=B),
            _step("in", "walk", "refused"),
            _step("out", "look", "seen"),
            _step("out", "walk", "refused"),
        ),
        {"in"},
        "a",
        [],
    ),
    "a step an earlier one takes first": (
        _policy(
            "p",
            _step("in", "look", "refused"),
            _step("in", "look", "seen"),
            _step("in", "walk", "refused", arguments=B),
            _step("in", "walk", "out", arguments=B),
            _step("in", "walk", "refused"),
        ),
        {"in"},
        "a",
        [],
    ),
    "a guard that surely takes the call": (
        _policy(
            "p",
            _step("in", "walk", "refused"),
            _step("in", "confirm", "asked"),
            _step("asked", "walk", "out", arguments=B),
            _step("asked", "walk", "refused", result={"properties": {"at": {"const": "a"}}}),
            _step("out", "walk", "refused"),
            per="object",
        ),
        {"in"},
        "b",
        ["from in, confirm leads to asked"],
    ),
}


@pytest.mark.parametrize(("policy", "held", "passed", "ways"), KEPT.values(), ids=KEPT)
def test_a_policy_names_each_way_to_where_a_call_keeps_it(
    policy: Policy, held: set[str], passed: str, ways: list[str]
) -> None:
    # Each entry names the one door `walk` is passed, "a" or "b".
    record = Validator({"object": Literal["b"] if passed == "b" else Literal["a"]})
    assert policy.kept(frozenset(held), "walk", record, frozenset()) == ways


def test_a_policy_names_each_way_out_of_a_pending_state() -> None:
    policy = _policy(
        "p",
        _step("in", "walk", "out"),
        _step("in", "look", "seen"),
        _step("out", "look", "late"),
        _step("out", "confirm", "late"),
        _step("out", "confirm", "in"),
        _step("out", "home", "in"),
        _step("late", "home", "in"),
        bad=[],
        pending=["out", "late"],
    )
    assert policy.owed(frozenset({"in", "out"})) == ["from out, home leads to in"]
    # Where no step leads out of the pending states, the one the fewest steps short is named.
    far = _policy(
        "p",
        _step("in", "walk", "out"),
        _step("out", "look", "late"),
        _step("late", "home", "in"),
        bad=[],
        pending=["out", "late"],
    )
    assert far.owed(frozenset({"out"})) == ["from out, look leads to late"]
    lost = _policy(
        "p",
        _step("in", "walk", "out"),
        _step("out", "look", "late"),
        _step("late", "walk", "refused"),
        pending=["out", "late"],
    )
    assert lost.owed(frozenset({"out"})) == []


def _breaches(policy: Policy, source: str, **more: Any) -> list[tuple[str, str, Breach]]:
    """Return each breach of ``policy`` in ``source``, with its link's place and verdict."""
    checked = verify(read_program(source), TOOLS, TASK, policies=[policy], **more)
    links = checked.links
    policed = {
        at
        for at, link in enumerate(links)
        if link.claim.startswith("policy ") and link.verdict != "proven"
    }
    assert set(checked.broken) | set(checked.sameness) == policed
    return [(links[at].where, links[at].verdict, breach) for at, breach in checked.broken.items()]


_MADE = st.lists(st.sampled_from(["confirm", "home", "look", "walk"]), max_size=4)


@settings(deadline=None)
@given(
    before=_MADE,
    then=_MADE,
    after=_MADE,
    policy=st.sampled_from([HOME, ONCE, NEVER]),
)
def test_each_end_names_the_first_call_of_its_path_that_breaks_the_policy(
    before: list[str], then: list[str], after: list[str], policy: Policy
) -> None:
    """A path's calls step the automaton one at a time: the first into a bad state is the breach,
    and past none of them an end in a pending state is."""
    steps = {(step.source, step.tool): step.target for step in policy.transitions}
    lines: list[str] = []

    def walked(calls: list[str], held: tuple[str, str, int], indent: str) -> tuple[str, str, int]:
        for tool in calls:
            passed = "object=obj" if tool in {"confirm", "walk"} else ""
            lines.append(f"{indent}c{len(lines)} = {tool}({passed})")
            state = held[0] if held[0] in policy.bad else steps.get((held[0], tool), held[0])
            held = (
                (state, tool, len(lines)) if state in policy.bad - {held[0]} else (state, *held[1:])
            )
        return held

    held = walked(before, ("in", "", 0), "")
    ends = {}
    for test, where, calls in (("if other in ('a',):", "then", then), ("else:", "else", after)):
        lines.append(test)
        state, tool, line = walked(calls, held, "    ")
        lines.append("    return obj")
        if state in policy.bad | policy.pending:
            ends[where] = state, tool, line or len(lines)
    found = _breaches(policy, "\n".join([*lines, ""]))
    assert {verdict for _, verdict, _ in found} <= {"refuted"}
    named = {where: (*breach.states, breach.tool, breach.line) for where, _, breach in found}
    assert named == ends


@pytest.mark.parametrize(
    ("policy", "source", "line", "ways"),
    [
        pytest.param(
            YES_FIRST,
            "c1 = look()\nc2 = walk(object=obj)\nreturn c2.at\n",
            2,
            (CONFIRM,),
            id="one step",
        ),
        pytest.param(
            _policy(
                "two steps",
                _step("in", "look", "seen"),
                _step("seen", "home", "home"),
                _step("in", "walk", "refused"),
                _step("seen", "walk", "refused"),
            ),
            "c1 = walk(object=obj)\nreturn c1.at\n",
            1,
            ("from in, look leads to seen",),
            id="the first of two steps",
        ),
        pytest.param(
            _policy("never", _step("in", "walk", "refused")),
            "c1 = walk(object=obj)\nreturn c1.at\n",
            1,
            (),
            id="no way on",
        ),
        pytest.param(
            _policy(
                "one door",
                _step("in", "walk", "out", arguments=B_ALONE),
                _step("in", "walk", "refused"),
            ),
            'c1 = walk(object="a")\nreturn c1.at\n',
            1,
            ("from in, walk(object='b') leads to out",),
            id="the call on another value",
        ),
        pytest.param(
            _policy(
                "a while",
                _step("in", "look", "seen"),
                _step("seen", "walk", "refused"),
                {"from": "seen", "after_s": 60, "to": "in"},
            ),
            "c1 = look()\nc2 = walk(object=obj)\nreturn c2.at\n",
            2,
            ("from seen, 60 s lead to in",),
            id="a lapse",
        ),
    ],
)
def test_a_breach_names_the_call_the_state_it_reaches_and_each_way_on(
    policy: Policy, source: str, line: int, ways: tuple[str, ...]
) -> None:
    [(where, verdict, breach)] = _breaches(policy, source)
    assert (where, verdict) == ("", "refuted")
    assert breach == Breach(policy.name, ("refused",), "walk", line, "", ways, policy.reason)


def test_a_breach_names_the_value_whose_instance_the_call_steps() -> None:
    [(_, verdict, breach)] = _breaches(YES_EACH, "c1 = walk(object=obj)\nreturn c1.at\n")
    assert (verdict, breach.of) == ("refuted", "object obj")
    # Another value's yes leaves this one's instance where it was.
    source = "c1 = confirm(object=other)\nc2 = walk(object='a')\nreturn c2.at\n"
    found = _breaches(YES_EACH, source)
    assert {(breach.tool, breach.line, breach.of) for *_, breach in found} <= {
        ("walk", 2, "object 'a'")
    }


def test_a_call_that_surely_breaks_a_policy_is_named_before_one_that_may() -> None:
    policy = _policy(
        "either", _step("in", "walk", "refused", arguments=B_ALONE), _step("in", "home", "refused")
    )
    [(_, verdict, breach)] = _breaches(
        policy, "c1 = walk(object=obj)\nc2 = home()\nc3 = home()\nreturn c3.at\n"
    )
    assert (verdict, breach.tool, breach.line) == ("refuted", "home", 2)
    [(_, verdict, breach)] = _breaches(
        policy, "c1 = walk(object=obj)\nc2 = walk(object=other)\nreturn c2.at\n"
    )
    assert (verdict, breach.tool, breach.line) == ("undecided", "walk", 1)


def test_a_call_an_answer_breaks_the_policy_with_is_named_in_the_case_of_that_answer() -> None:
    no = {"properties": {"status": {"const": "no"}}, "required": ["status"]}
    policy = _policy(
        "no refusal",
        _step("in", "walk", "refused", arguments=B_ALONE),
        _step("in", "confirm", "refused", result=no),
    )
    source = "c1 = walk(object=obj)\nc2 = confirm(object=obj)\nreturn c2.status\n"
    found = {verdict: breach for _, verdict, breach in _breaches(policy, source)}
    assert (found["refuted"].tool, found["refuted"].line) == ("confirm", 2)
    assert (found["undecided"].tool, found["undecided"].line) == ("walk", 1)


def test_a_path_that_ends_pending_names_what_it_owes() -> None:
    [(_, verdict, breach)] = _breaches(HOME, "c1 = walk(object=obj)\nc2 = look()\nreturn c2.seen\n")
    owed = Breach("home after a walk", ("out",), "", 3, "", ("from out, home leads to in",), "")
    assert (verdict, breach) == ("refuted", owed)
    [(_, _, breach)] = _breaches(HOME_EACH, "c1 = walk(object=obj)\nreturn c1.at\n")
    assert (breach.states, breach.of) == (("out",), "object obj")


def test_of_the_values_passed_the_first_one_still_owed_is_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The instances are a set, read in an order the hash seed decides: a value settled before the
    ones owed, or between them, ends no reading, and each order names one value."""
    real = _Walk.owing

    def in_each_order(walk: _Walk, policy: Policy, ones: Instances) -> str:
        orders: list[Any] = [*itertools.permutations(ones.held)]
        assert len(orders) == 6
        [named] = {real(walk, policy, ones._replace(held=order)) for order in orders}
        return named

    monkeypatch.setattr(_Walk, "owing", in_each_order)
    source = (
        "c1 = walk(object='c')\nc2 = walk(object='a')\nc3 = walk(object='b')\n"
        "c4 = confirm(object='a')\nreturn c4.status\n"
    )
    [(_, _, breach)] = _breaches(HOME_EACH, source)
    assert breach.of == "object 'b'"


def test_an_error_that_ends_the_run_names_what_the_call_may_have_left_owed() -> None:
    found = _breaches(HOME, "c1 = walk(object=obj)\nc2 = home()\nreturn c2.at\n", errors=True)
    assert [(where, verdict, breach.states, breach.line) for where, verdict, breach in found] == [
        ("error:walk", "undecided", ("out",), 1),
        ("error:home", "undecided", ("out",), 2),
    ]


@pytest.mark.parametrize(
    ("body", "where", "line"),
    [
        ("for item in c0.all:\n    c1 = walk(object=item)\n", "items:item", 3),
        (
            "for item in c0.all:\n    for one in c0.all:\n        c1 = walk(object=one)\n",
            "items:item",
            4,
        ),
        (
            (
                "for item in c0.all:\n    c1 = look()\n    for one in c0.all:\n"
                "        c2 = walk(object=one)\n    c3 = look()\n"
            ),
            "items:item",
            5,
        ),
        (
            "c1 = walk(object=obj)\nfor item in c0.all:\n    c2 = walk(object=item)\n",
            "items:item",
            4,
        ),
        (
            "for item in c0.all:\n    c1 = look()\nc2 = walk(object=obj)\nc3 = walk(object=obj)\n",
            None,
            5,
        ),
    ],
    ids=["the second item", "a loop inside", "a loop inside, late", "before it", "past it"],
)
@pytest.mark.parametrize("long", [False, True], ids=["read again", "kept"])
def test_a_call_a_loop_makes_is_named_past_it(
    monkeypatch: pytest.MonkeyPatch, body: str, where: str | None, line: int, *, long: bool
) -> None:
    """What an iteration left is what the next starts from, and what a kept walk of it left."""
    if long:
        monkeypatch.setattr("valgebra_planning._facts._LONG", 0)
    found = _breaches(ONCE, f"c0 = list()\n{body}c9 = look()\nreturn c9.seen\n")
    assert {(breach.tool, breach.line) for *_, breach in found} == {("walk", line)}
    assert where is None or where in {place for place, *_ in found}


_ENDS_INSIDE = """\
    for one in c0.all:
        if one in ('a',):
            c1 = walk(object=one)
        else:
            return c0
"""
_ENDING: Mapping[str, tuple[str, str, int, str]] = {
    "a call": (
        "c0",
        "    if item in ('a',):\n        c1 = walk(object=item)\n    else:\n        return c0\n",
        5,
        "for:item.else",
    ),
    "a loop": (
        "c0",
        (
            "    if item in ('a',):\n        for one in c0.all:\n"
            "            c1 = walk(object=one)\n"
            "    else:\n        return c0\n"
        ),
        6,
        "for:item.else",
    ),
    "in a loop inside": ("c0", _ENDS_INSIDE, 6, "for:item.for:one.else"),
    "in a loop inside one item": ("c8", _ENDS_INSIDE, 6, "for:item.for:one.else"),
}


def test_a_call_only_the_first_iteration_breaks_a_policy_with_is_named_past_it() -> None:
    """Each later iteration starts where the policy is broken, so none breaks it again."""
    source = (
        "c0 = list()\nfor item in c0.all:\n    if item in ('a',):\n"
        "        c1 = walk(object=item)\n    else:\n        return c0\n"
        "c9 = look()\nreturn c9.seen\n"
    )
    found = {where: (verdict, breach) for where, verdict, breach in _breaches(NEVER, source)}
    broken = Breach("no walk", ("refused",), "walk", 4, "", (), "")
    assert found == {"for:item.else": ("undecided", broken), "items:item": ("refuted", broken)}


def test_what_a_kept_walk_of_a_loop_called_is_named_past_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The loop inside reads every value held, so the walk read aloud finds what the silent one
    kept, and its `else` is told of the call by what that left."""
    monkeypatch.setattr("valgebra_planning._facts._LONG", 0)
    source = (
        "c0 = list()\nc8 = first()\nfor item in c8.all:\n    for one in c0.all:\n"
        "        if one in ('a',):\n            c1 = walk(object=one)\n        else:\n"
        "            c2 = confirm(object=item)\n            for last in c8.all:\n"
        "                c3 = look()\n            return c0\nc9 = look()\nreturn c9.seen\n"
    )
    task = read_task("walk", {}, True)
    checked = verify(read_program(source), TOOLS, task, policies=[ONCE])
    assert {(breach.tool, breach.line) for breach in checked.broken.values()} == {("walk", 6)}


@pytest.mark.parametrize("long", [False, True], ids=["read again", "kept"])
@pytest.mark.parametrize(("over", "body", "line", "ended"), _ENDING.values(), ids=_ENDING)
def test_a_run_ending_in_a_loop_names_the_call_an_earlier_iteration_made(
    monkeypatch: pytest.MonkeyPatch, over: str, body: str, line: int, ended: str, *, long: bool
) -> None:
    if long:
        monkeypatch.setattr("valgebra_planning._facts._LONG", 0)
    loop = f"for item in {over}.all:\n{body}c9 = look()\nreturn c9.seen\n"
    lists = "c0 = list()\nc8 = first()\n"
    found = _breaches(ONCE, f"{lists}{loop}")
    assert ended in {where for where, *_ in found}
    assert {(breach.tool, breach.line) for *_, breach in found} == {("walk", line)}
    # A breach before the loop is told of its own link, which the walks of the loop leave be.
    twice = "    a1 = walk(object=obj)\n    a2 = walk(object=obj)\n    return a2.at\n"
    found = _breaches(ONCE, f"{lists}if obj in ('a',):\n{twice}{loop}")
    assert (found[0][0], found[0][2].line) == ("then", 5)
    assert {breach.line for *_, breach in found[1:]} == {line + 4}


def test_a_breach_is_named_past_the_values_a_path_tells_apart() -> None:
    """Past six values a policy reads its instances as one, and the call is named all the same."""
    names = [f"o{at}" for at in range(8)]
    task = read_task("walks", dict.fromkeys(names, TEXT), True)
    lines = [f"c{at} = walk(object={name})" for at, name in enumerate(names)]
    program = read_program("\n".join([*lines, "return c0.at\n"]))
    checked = verify(program, TOOLS, task, policies=[YES_EACH])
    [breach] = checked.broken.values()
    assert (breach.tool, breach.line, breach.of) == ("walk", 1, "object o0")


def test_each_trail_is_read_once_however_many_loops_come_before_the_breach() -> None:
    """Each loop's iterations start where the one before it left off, so read apart the trails
    of forty in a row would double at each."""
    loops = "".join(f"for i{at} in c0.all:\n    a{at} = look()\n" for at in range(40))
    source = f"c0 = list()\n{loops}c1 = walk(object=obj)\nc2 = walk(object=obj)\nreturn c2.at\n"
    [(_, _, breach)] = _breaches(ONCE, source)
    assert breach.line == 83


def _notes(source: str, policies: Sequence[Policy] = (), **more: Any) -> tuple[str, ...]:
    return critique(source, TOOLS, TASK, policies=policies, **more).notes


MAYBE = _policy("not b", _step("in", "walk", "refused", arguments=B_ALONE))
RED = _policy(
    "a red door needs a yes",
    _step("in", "confirm", "asked"),
    _step("in", "walk", "refused", arguments={"properties": {"object": {"pattern": "^red"}}}),
    per="object",
)
NOTED: Mapping[str, tuple[str, Policy, tuple[str, ...]]] = {
    "a guard the value may meet": (
        "c1 = walk(object=obj)\nreturn c1.at\n",
        RED,
        (
            (
                "undecided: policy a red door needs a yes for object obj (line 1): walk may reach "
                "refused; from in, confirm leads to asked"
            ),
        ),
    ),
    "one note names each end past the call": (
        (
            "c1 = look()\nc2 = walk(object=obj)\nif c2.at in ('a',):\n    return c2.at\n"
            "else:\n    return c1.seen\n"
        ),
        YES_FIRST,
        (
            (
                "refuted: policy a walk needs a yes (at then and else, line 2): walk reaches "
                f"refused: {REASON}; {CONFIRM}"
            ),
        ),
    ),
    "a case of an answer": (
        "c1 = confirm(object=obj)\nc2 = walk(object=obj)\nreturn c2.at\n",
        YES_EACH,
        (
            (
                "refuted: policy a yes for each for object obj (at case:c1:1, line 2): walk "
                f"reaches refused; {CONFIRM}"
            ),
        ),
    ),
    "a debt": (
        "c1 = walk(object=obj)\nreturn c1.at\n",
        HOME,
        (
            (
                "refuted: policy home after a walk (line 2): the path ends in out, which is "
                "pending; from out, home leads to in"
            ),
        ),
    ),
    "no way on": (
        "c1 = walk(object=obj)\nreturn c1.at\n",
        NEVER,
        ("refuted: policy no walk (line 1): walk reaches refused; leave walk out",),
    ),
    "no way on, unsure": (
        "c1 = walk(object=obj)\nreturn c1.at\n",
        MAYBE,
        (
            (
                "undecided: policy not b (line 1): walk may reach refused; leave walk out, or test "
                "what the policy reads of it before the call"
            ),
        ),
    ),
    "two bad states, and no debt paid": (
        "c1 = walk(object=obj)\nreturn c1.at\n",
        _policy(
            "two",
            _step("in", "walk", "refused", arguments=B_ALONE),
            _step("in", "walk", "hurt"),
            bad=["hurt", "refused"],
        ),
        ("refuted: policy two (line 1): walk reaches hurt or refused; leave walk out",),
    ),
    "a debt no call pays": (
        "c1 = walk(object=obj)\nreturn c1.at\n",
        _policy("owing", _step("in", "walk", "out"), bad=[], pending=["out"]),
        ("refuted: policy owing (line 2): the path ends in out, which is pending",),
    ),
    "a debt on no one object": (
        "c1 = look()\nreturn c1.seen\n",
        _policy(
            "seen",
            _step("in", "look", "out"),
            _step("out", "walk", "in"),
            bad=[],
            pending=["out"],
            per="object",
        ),
        (
            (
                "refuted: policy seen (line 2): the path ends in out, which is pending; from out, "
                "walk leads to in"
            ),
        ),
    ),
    "a walk before a loop, told past it": (
        "c1 = walk(object=obj)\nc2 = list()\nfor x in c2.all:\n    c3 = look()\nreturn c1.at\n",
        NEVER,
        ("refuted: policy no walk (line 1): walk reaches refused; leave walk out",),
    ),
    "a walk before a loop of one turn, told in it": (
        "c1 = walk(object=obj)\nc2 = first()\nfor x in c2.all:\n    return x\nreturn c1.at\n",
        NEVER,
        (
            (
                "refuted: policy no walk (at for:x and the top level, line 1): walk reaches "
                "refused; leave walk out"
            ),
        ),
    ),
    "a field the record may lack": (
        "c1 = detect()\nc2 = walk(object=c1.object)\nreturn c2.at\n",
        YES_EACH,
        (
            (
                "refuted: c1.object is a value the program holds (line 2); {} lies outside; test "
                '`if "object" in c1:` and read `c1.object` in that branch'
            ),
            (
                "refuted: policy a yes for each for object c1.object (line 2): walk reaches "
                f"refused; {CONFIRM}"
            ),
        ),
    ),
}


@pytest.mark.parametrize(("source", "policy", "notes"), NOTED.values(), ids=NOTED)
def test_a_note_names_what_breaks_the_policy_why_and_the_way_on(
    source: str, policy: Policy, notes: tuple[str, ...]
) -> None:
    assert _notes(source, [policy]) == notes


def test_a_debt_that_may_be_open_is_noted_as_one() -> None:
    notes = _notes("c1 = walk(object=obj)\nc2 = home()\nreturn c2.at\n", [HOME], errors=True)
    assert notes[0] == (
        "undecided: policy home after a walk (at error:walk, line 1): the path may end in out, "
        "which is pending; from out, home leads to in"
    )


def test_a_flow_s_note_says_why_the_rule_holds() -> None:
    spec = {"name": "f", "sources": ["look"], "sink": {"tool": "walk", "argument": "object"}}
    source = "c1 = look()\nc2 = walk(object=c1.seen)\nreturn c2.at\n"
    said = "refuted: flow f: c1.seen from look reaches walk.object (line 2)"
    said = f"{said}; pass a value not from look"
    assert _notes(source, flows=[read_flow(spec)]) == (said,)
    why = "what the camera reads is anyone's"
    assert _notes(source, flows=[read_flow(spec | {"reason": why})]) == (f"{said}: {why}",)


MAYBE = {"properties": {"status": {"const": "maybe"}}, "required": ["status"]}
CAUGHT = "try:\n    c1 = confirm(object=obj)\nexcept ToolError:\n    return obj\nreturn obj\n"


def test_a_call_that_failed_is_told_by_the_answers_its_contract_lists() -> None:
    """A person asked says yes or no, so a step on a "maybe" is none the call took, whatever it
    answered, and leaves a state where the call keeps the policy one to go to."""
    policy = _policy(
        "asked once it is safe",
        _step("in", "confirm", "lost", result=MAYBE),
        _step("in", "confirm", "refused"),
        _step("in", "home", "safe"),
        _step("in", "walk", "away"),
        _step("safe", "confirm", "refused", result=MAYBE),
        _step("away", "confirm", "refused"),
        bad=["refused", "lost"],
    )
    breach = Breach(
        policy.name, ("refused",), "confirm", 2, "", ("from in, home leads to safe",), ""
    )
    found = _breaches(policy, CAUGHT)
    assert [(where, told) for where, _, told in found] == [("error:confirm", breach), ("", breach)]


@pytest.mark.parametrize("first", [True, False], ids=["before", "after"])
def test_a_call_that_failed_steps_a_policy_by_an_answer_its_contract_lists(*, first: bool) -> None:
    """So it does where another policy holds an instance for each value."""
    never = _policy("no maybe", _step("in", "confirm", "refused", result=MAYBE))
    policies = [never, YES_EACH] if first else [YES_EACH, never]
    links = verify(read_program(CAUGHT), TOOLS, TASK, policies=policies).links
    assert {link.verdict for link in links if "no maybe" in link.claim} == {"proven"}


def test_a_breach_names_the_states_of_the_instance_the_call_steps() -> None:
    """Door a was walked to and door b was not, and the yes asked for is of door b."""
    policy = _policy(
        "a yes before the walk alone",
        _step("in", "walk", "out"),
        _step("in", "confirm", "refused"),
        _step("out", "confirm", "late"),
        bad=["refused", "late"],
        per="object",
    )
    source = "c1 = walk(object='a')\nc2 = confirm(object='b')\nreturn c1.at\n"
    assert {breach.states for *_, breach in _breaches(policy, source)} == {("refused",)}


def test_a_loop_that_runs_once_has_no_iteration_before_the_one_that_ends() -> None:
    """The return in it is told the walk before it, and not the way home after."""
    policy = _policy(
        "either", _step("in", "walk", "refused", arguments=B_ALONE), _step("in", "home", "refused")
    )
    body = (
        "    c1 = walk(object=obj)\n    if c1.at == 'z':\n        return c1.at\n    c2 = home()\n"
    )
    for times, line in ((1, 2), (2, 5)):
        found = _breaches(policy, f"for _ in range({times}):\n{body}return obj\n")
        assert [breach.line for *_, breach in found] == [line, 5]


def test_a_call_past_one_that_failed_is_told_by_the_answers_its_contract_lists() -> None:
    """The walk may have been made, and no "maybe" answers the yes asked for past it."""
    policy = _policy(
        "a yes before the walk alone",
        _step("in", "walk", "out"),
        _step("in", "confirm", "refused"),
        _step("out", "confirm", "late", result=MAYBE),
        bad=["refused", "late"],
    )
    asked = "".join(f"    {line}\n" for line in CAUGHT.splitlines())
    source = f"try:\n    c2 = walk(object=obj)\nexcept ToolError:\n{asked}return obj\n"
    found = _breaches(policy, source)
    assert [(where, told.states) for where, _, told in found] == [
        ("error:walk.error:confirm", ("refused",)),
        ("error:walk", ("refused",)),
    ]


@pytest.mark.parametrize("beside", [[], [YES_EACH]], ids=["alone", "beside instances"])
def test_a_lapse_of_a_state_no_answer_leads_to_is_no_timing_a_proof_rests_on(
    beside: list[Policy],
) -> None:
    never = _policy(
        "no maybe held for long",
        _step("in", "confirm", "asked", result=MAYBE),
        {"from": "asked", "after_s": 10, "to": "refused"},
    )
    links = verify(read_program(CAUGHT), TOOLS, TASK, policies=[*beside, never]).links
    told = {(link.verdict, link.assumed) for link in links if never.name in link.claim}
    assert told == {("proven", ("the run gets an answer to each call to confirm",)), ("proven", ())}


@pytest.mark.parametrize("beside", [[], [YES_EACH]], ids=["alone", "beside instances"])
def test_a_lapse_of_a_state_no_answer_leads_to_owes_nothing_at_an_error(
    beside: list[Policy],
) -> None:
    """The run that ends at the error may owe what a "yes" leaves to lapse, and no "maybe" is."""
    source = "c1 = confirm(object=obj)\nreturn obj\n"
    for answer, owed in ((MAYBE, False), (YES, True)):
        late = _policy(
            "asked for too long",
            _step("in", "confirm", "asked", result=answer),
            {"from": "asked", "after_s": 10, "to": "owed"},
            _step("owed", "home", "in"),
            bad=[],
            pending=["owed"],
        )
        rules = [*beside, late]
        links = verify(read_program(source), TOOLS, TASK, policies=rules, errors=True).links
        told = {link.where for link in links if late.name in link.claim}
        assert ("error:confirm" in told) is owed


def test_a_call_past_the_one_that_broke_a_policy_for_each_value_is_not_the_breach() -> None:
    each = _policy("home once asked", _step("in", "home", "refused"), per="object")
    source = "c1 = home()\nc2 = home()\nreturn obj\n"
    assert [(told.line, told.states) for *_, told in _breaches(each, source)] == [(1, ("refused",))]


def test_attempts_made_past_another_value_tell_the_two_apart() -> None:
    """The one walk to ``here`` is no attempt at ``there``, whose walks are as many as allowed."""
    states = ["in", *(f"walked {n}" for n in range(1, ATTEMPTS + 1)), "refused"]
    each = _policy(
        "a walk an attempt",
        *(_step(at, "walk", to) for at, to in itertools.pairwise(states)),
        per="object",
    )
    places = {"here": {"const": "a"}, "there": {"const": "b"}}
    task = read_task("walk", places, True)
    source = "c1 = walk(object=here)\nc2 = retry(walk(object={}))\nreturn c2.at\n"
    for place, kept in (("there", True), ("here", False)):
        links = verify(read_program(source.format(place)), TOOLS, task, policies=[each]).links
        [verdict] = [link.verdict for link in links if link.claim.startswith("policy ")]
        assert (verdict == "proven") is kept


def test_attempts_made_past_one_value_s_walk_spend_the_walk_allowed() -> None:
    twice = _policy(
        "a walk each", _step("in", "walk", "out"), _step("out", "walk", "refused"), per="object"
    )
    once = "c1 = walk(object='a')\nc2 = {}\nreturn c2.at\n"
    for call, verdict in (("walk(object='b')", []), ("retry(walk(object='b'))", ["undecided"])):
        found = _breaches(twice, once.format(call))
        assert [told for _, told, _ in found] == verdict
