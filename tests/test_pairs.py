"""A policy per several arguments has an instance for each tuple of their values.

A call is an event of every instance whose values agree with those it gives (Roşu and Chen 2012,
Def. 11). The oracle here keeps the whole trace and steps each instance on its own slice of it, so
it says what a monitor holds that keeps no trace, and drops every instance it can make again.
"""

from __future__ import annotations

import itertools
import random
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast
from unittest import mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import _orders
from valgebra_planning._instances import Instances, Past, Placed, keys_of, surely, turning
from valgebra_planning._valgebra import json_key
from valgebra_planning.contracts import Contract, Task, read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.library import Library, read_library
from valgebra_planning.meaning import findings
from valgebra_planning.planner import Plan, plan
from valgebra_planning.policy import _EVERY, Monitor, Policy, Tuples, check_policy, read_policy
from valgebra_planning.program import Ref, render
from valgebra_planning.proxy import Call, Gate
from valgebra_planning.run import run
from valgebra_planning.verify import _Walk, verify

EXAMPLES = Path(__file__).parent.parent / "examples"
NAMES = ("object_id", "person_id", "room_id")
STATES = ("s", "t", "u")
Slice = tuple[int | None, ...]


def _drawn(
    rng: random.Random, names: int, *, tools: Iterable[str] = "abc", lapses: bool = False
) -> dict[str, Any]:
    """Return a drawn policy of three states and a bad one, held per ``names`` arguments."""
    steps: dict[tuple[str, str, bool], str] = {}
    for state, tool, read in itertools.product(STATES, tools, (False, True)):
        if rng.random() < 0.4:
            to = rng.choice([*STATES, *STATES, "bad"])
            steps[state, tool, read] = to
    # Each state is entered, and the bad one.
    first, second, third = [*tools][:3]
    steps |= {("s", first, False): "t", ("t", second, False): "u", ("u", third, False): "bad"}
    transitions: list[dict[str, Any]] = [
        {"from": state, "tool": tool, "to": to} | ({"result": {"const": "yes"}} if read else {})
        for (state, tool, read), to in steps.items()
    ]
    if lapses:
        transitions.append({"from": "t", "after_s": 5, "to": rng.choice(["s", "u"])})
    per = {"per": [*NAMES[:names]]}
    return {"name": "p", "initial": "s", "bad": ["bad"], "transitions": transitions} | per


def _values(each: Slice) -> dict[str, int]:
    """Return the arguments a call gives of the values of ``each``, by their names."""
    return {name: value for name, value in zip(NAMES, each, strict=False) if value is not None}


def _within(fewer: Slice, each: Slice) -> bool:
    """Return whether every value ``fewer`` gives is one ``each`` holds."""
    return all(value in (None, held) for value, held in zip(fewer, each, strict=True))


def _largest(
    monitor: Monitor, held: Mapping[tuple[Any, ...], Monitor], key: tuple[Any, ...]
) -> list[Monitor]:
    """Return the instances held of fewer of the values of ``key`` that no other of those holds."""
    given = {at for at, value in enumerate(key) if value is not _EVERY}
    fewer = {
        at: held[less]
        for less in held
        if (at := frozenset(n for n, value in enumerate(less) if value is not _EVERY)) < given
        and all(less[n] == key[n] for n in at)
    }
    return [one for at, one in fewer.items() if not any(at < more for more in fewer)] or [monitor]


def _read(policy: Policy, state: str, tool: str, answer: str | None) -> str:
    for step in policy.transitions:
        reads = step.result is not None
        if (step.source, step.tool) == (state, tool) and answer == ("yes" if reads else None):
            return step.target
    return state


@pytest.mark.parametrize("names", [1, 2, 3])
def test_a_monitor_holds_of_each_tuple_what_its_own_slice_of_the_trace_leaves(names: int) -> None:
    """Of drawn calls giving any of the names, each answered, failed or taken back."""
    rng, broke = random.Random(87), 0
    slices: list[Slice] = [*itertools.product((None, 0, 1), repeat=names)]
    for _ in range(300 if names < 3 else 60):
        policy = read_policy(_drawn(rng, names))
        monitor = Monitor(policy)
        held: dict[Slice, set[str]] = {each: {"s"} for each in slices}
        for _ in range(14):
            sent, tool = rng.choice(slices), rng.choice("abc")
            how = rng.choice(["yes", "yes", "no", "error", "undone"])
            mine = [each for each in slices if _within(sent, each)]
            arguments = _values(sent)
            kept = monitor.snapshot(arguments)
            before = {each: held[each] for each in mine}
            after = {e: {_read(policy, s, tool, None) for s in before[e]} for e in mine}
            new = any("bad" in after[each] - before[each] for each in mine)
            assert monitor.observe(tool, arguments) is new
            if how == "undone":
                monitor.undo(arguments, kept)
            elif how == "error":
                monitor.errored()
                held |= {each: before[each] | after[each] for each in mine}
            else:
                done = {e: {_read(policy, s, tool, how) for s in after[e]} for e in mine}
                new = any("bad" in done[each] - after[each] for each in mine)
                assert monitor.returned(tool, arguments, how) is new
                held |= done
            monitor.forget()
            for each in slices:
                read = set().union(*(held[more] for more in slices if _within(each, more)))
                assert monitor.instance_held(_values(each)) == read
            broke += "bad" in monitor.held()
            # The index finds what one made now of the same instances would.
            index = monitor.instances
            for each in slices if isinstance(index, Tuples) else ():
                key = tuple(_EVERY if value is None else json_key(value) for value in each)
                found = cast("Tuples", index).meeting(key)
                assert len(found) == len({*found})
                assert {*found} == {*Tuples(index).meeting(key)}
            # None is kept that a call would make again as it is.
            kept_now = cast("dict[tuple[Any, ...], Monitor]", monitor.instances)
            for key, one in kept_now.items():
                assert {(less.state, less.also) for less in _largest(monitor, kept_now, key)} != {
                    (one.state, one.also)
                }
    assert broke > 100


class _Clock:
    now = 0.0

    def __call__(self) -> float:
        return self.now


def _step(monitor: Monitor, call: Call, how: str) -> None:
    """Step ``monitor`` on ``call`` as it is sent, or as it ends."""
    if how == "sent":
        _orders.sent(monitor, call, ordered=False)
    elif how == "lost":
        _orders.lost(monitor, call)
    elif how in ("yes", "no"):
        _orders.ended(monitor, call, "result", how)
    else:
        _orders.ended(monitor, call, how)


def _held(monitor: Monitor) -> dict[object, tuple[str, frozenset[str]]]:
    """Return what each instance holds, by its key, a lapse that came due taken."""
    now = monitor.now()
    return {
        key: (each.lapsed(now)[0], frozenset(each.lapsed(now)[1]))
        for key, each in [("", monitor), *monitor.instances.items()]
    }


@pytest.mark.parametrize("lapses", [False, True], ids=["no-time", "timed"])
def test_a_monitor_holds_of_each_pair_what_its_slice_of_overlapping_calls_leaves(
    *, lapses: bool
) -> None:
    """The instance of a pair is the policy of no parameter over the calls that agree with it (Roşu
    and Chen 2012, Def. 12), those out at once and those no answer came for among them."""
    rng = random.Random(12)
    slices: list[Slice] = [*itertools.product((None, 0, 1), repeat=2)]
    late = 0
    for _ in range(250):
        spec = _drawn(rng, 2, lapses=lapses)
        clock = _Clock()
        pairs = Monitor(read_policy(spec), clock=clock)
        one = read_policy(spec | {"per": None})
        alone = {each: Monitor(one, clock=clock) for each in slices}
        out: list[tuple[Slice, Call]] = []
        for _ in range(10):
            clock.now += rng.choice([0, 1, 3, 6])
            if len(out) < 3 and rng.random() < 0.6:
                each, how = rng.choice(slices), "sent"
                call = Call(rng.choice("abc"), _values(each), frozenset())
                out.append((each, call))
            elif out:
                each, call = out.pop(rng.randrange(len(out)))
                how = rng.choice(["yes", "no", "error", "unread", "lost"])
                late += how == "lost"
            else:
                continue
            if how == "sent":
                kept = _held(pairs)
                _orders.sent(pairs, call, ordered=True)[1]()
                assert _held(pairs) == kept
            _step(pairs, call, how)
            for mine, monitor in alone.items():
                if _within(each, mine):
                    _step(monitor, call, how)
            for mine in slices:
                read = set().union(*(alone[more].held() for more in slices if _within(mine, more)))
                assert pairs.instance_held(_values(mine)) == read, (spec, mine)
    assert late > 100


STEPS = {"name": "p", "initial": "s", "bad": ["bad"], "per": [*NAMES[:2]]}


def test_a_call_steps_the_tuples_it_agrees_with_each_named_in_the_order_of_per() -> None:
    """The mug's call makes the pair of the mug and Anna, and none of the mug and Bo, whose pair is
    the knife's."""
    steps = [{"from": "s", "tool": "a", "to": "t"}, {"from": "t", "tool": "a", "to": "u"}]
    monitor = Monitor(read_policy(STEPS | {"transitions": [*steps, REACHED]}))
    for passed, stepped in (
        ({"person_id": "anna"}, ['"person_id": "anna"']),
        ({"object_id": "knife", "person_id": "bo"}, ['"object_id": "knife", "person_id": "bo"']),
        (
            {"object_id": "mug"},
            ['"object_id": "mug"', '"object_id": "mug", "person_id": "anna"'],
        ),
    ):
        monitor.observe("a", passed)
        monitor.forget()
        assert [each.value for each in monitor.touched] == stepped
    # One dropped, as a call makes it alike, is made again of all its values.
    monitor = Monitor(read_policy(STEPS | {"transitions": [*AGAIN, REACHED]}))
    for passed in ({"person_id": "anna"}, {"object_id": "mug"}, {"object_id": "mug"}):
        monitor.observe("a", passed)
        monitor.forget()
    assert len(monitor.instances) == 2
    assert [each.value for each in monitor.touched] == [
        '"object_id": "mug"',
        '"object_id": "mug", "person_id": "anna"',
    ]


AGAIN = [{"from": "s", "tool": "a", "to": "t"}, {"from": "t", "tool": "b", "to": "u"}]
REACHED = {"from": "u", "tool": "c", "to": "bad"}


def test_a_pair_that_entered_a_state_later_is_kept_beside_one_that_lapses_before_it() -> None:
    clock = _Clock()
    steps = [
        {"from": "s", "tool": "a", "to": "t"},
        {"from": "t", "tool": "b", "to": "s"},
        {"from": "t", "tool": "c", "to": "bad"},
        {"from": "t", "after_s": 5, "to": "s"},
    ]
    monitor = Monitor(read_policy(STEPS | {"transitions": steps}), clock=clock)
    pair = {"object_id": "mug", "person_id": "anna"}
    monitor.observe("a", {})
    clock.now = 3
    for tool in "ba":
        monitor.observe(tool, pair)
        monitor.forget()
    clock.now = 6
    assert (monitor.instance_held(pair), monitor.held()) == ({"t"}, {"s", "t"})


def test_a_call_giving_each_value_moves_its_tuple_alone() -> None:
    policy = read_policy(STEPS | {"transitions": [REACHED | {"from": "s"}]})
    monitor = Monitor(policy)
    pair = {"object_id": True, "person_id": ["bo"]}
    monitor.observe("a", pair)
    (key,) = monitor.instances
    assert ([monitor.alone(pair)], monitor.last) == ([key], [key])
    assert monitor.alone(pair | {"object_id": 1}) != key
    assert monitor.alone({"object_id": True}) is monitor.alone(None) is None


def test_a_call_giving_one_value_reads_the_tuples_it_agrees_with_alone() -> None:
    """Of forty mugs each held for a person, one put down copies, steps and drops its own two."""
    steps = [
        {"from": "s", "tool": "a", "to": "t"},
        {"from": "t", "tool": "b", "to": "u"},
        {"from": "u", "tool": "b", "to": "s"},
        REACHED,
    ]
    monitor = Monitor(read_policy(STEPS | {"transitions": steps}))
    for at in range(40):
        monitor.observe("a", {"object_id": at, "person_id": at})
        monitor.forget()
    mug = {"object_id": 7}
    kept = monitor.snapshot(mug)
    assert len(kept.instances) == 1
    with mock.patch.object(Monitor, "below", autospec=True, side_effect=Monitor.below) as read:
        assert not monitor.observe("b", mug)
        monitor.forget()
    assert read.call_count < 10
    assert [each.value for each in monitor.touched] == [
        '"object_id": 7',
        '"object_id": 7, "person_id": 7',
    ]
    assert len(monitor.instances) == 40
    assert isinstance(monitor.instances, Tuples)
    assert len(monitor.instances.meeting((json_key(7), _EVERY))) == 1
    monitor.undo(mug, kept)
    assert (len(monitor.instances), monitor.instance_held(mug)) == (40, {"s", "t"})
    assert monitor.instance_held(mug | {"person_id": 7}) == {"t"}
    # One that gives no value moves any, and is read of each.
    assert len(monitor.snapshot({}).instances) == len(monitor.snapshot().instances) == 40


def test_a_pair_a_lapse_makes_alike_is_dropped_whichever_call_comes_next() -> None:
    """A call moves every pair by the time that passed, so its copy holds each."""
    clock = _Clock()
    steps = [{"from": "s", "tool": "a", "to": "u"}, {"from": "u", "after_s": 5, "to": "s"}, REACHED]
    monitor = Monitor(read_policy(STEPS | {"transitions": steps}), clock=clock)
    for at in range(9):
        monitor.observe("a", {"object_id": at, "person_id": at})
    assert len(monitor.snapshot({"object_id": 7}).instances) == 9
    clock.now = 6
    for at in (9, 10):
        monitor.observe("a", {"object_id": at, "person_id": at})
        monitor.forget()
    assert [each.value for each in monitor.instances.values()] == [
        f'"object_id": {at}, "person_id": {at}' for at in (9, 10)
    ]


def test_the_index_reads_the_name_fewest_tuples_hold_and_keeps_none_dropped() -> None:
    one = Monitor(read_policy(STEPS | {"transitions": [REACHED | {"from": "s"}]}))
    held = Tuples({(at, "anna", _EVERY): one for at in range(9)})
    assert held.meeting((7, "anna", _EVERY)) == [(7, "anna", _EVERY)]
    assert len(held.meeting((_EVERY, "anna", "hall"))) == 9
    for at in range(9):
        assert held.pop((at, "anna", _EVERY)) is one
    assert (held.among, held.pop((7, "anna", _EVERY))) == ({}, None)
    assert held.pop((7, "anna", _EVERY), one) is one


def test_the_names_of_a_list_have_no_order() -> None:
    one, other = (read_policy(HELD_BY | {"per": per}) for per in (NAMES[:2], NAMES[1::-1]))
    assert one == other


def test_a_refusal_names_what_moves_the_pair_the_call_gives() -> None:
    """Bo is never asked by a question a guard admits of Anna alone."""
    for asked, moves in (("per_1", True), ("per_2", False)):
        guard = {"properties": {"person_id": {"const": "per_1"}}}
        steps = [HELD_BY["transitions"][0] | {"arguments": guard}, *HELD_BY["transitions"][1:]]
        monitor = Monitor(read_policy(HELD_BY | {"per": [*NAMES[:2]], "transitions": steps}))
        pair = {"object_id": "obj_1", "person_id": asked}
        assert bool(monitor.ways_out("hand_over", frozenset(), pair)) is moves


OBJECT, PERSON = {"enum": ["obj_1", "obj_2", "obj_3"]}, {"enum": ["per_1", "per_2"]}
TAKES = {
    "confirm": NAMES[:2],
    "hand_over": NAMES[:2],
    "put_down": NAMES[:1],
    "leave": NAMES[1:2],
    "reset": (),
}


def _taking(names: Iterable[str]) -> dict[str, Any]:
    """Return an input schema requiring each of ``names``."""
    return {
        "type": "object",
        "properties": {name: OBJECT if name == "object_id" else PERSON for name in names},
        "required": [*names],
    }


TOOLS = {
    tool: read_contract(
        {
            "name": tool,
            "inputSchema": _taking(names),
            "outputSchema": {"type": "object", "properties": {"done": {"const": True}}},
        }
    )
    for tool, names in TAKES.items()
}
#: A hand-over spends the yes for its own object and person. An object put down takes back each yes
#: for it, a person who leaves each yes for them, and a reset every one.
ASKED = read_policy(
    {
        "name": "a hand-over needs a yes",
        "initial": "unasked",
        "bad": ["violated"],
        "per": ["object_id", "person_id"],
        "transitions": [
            {"from": "unasked", "tool": "confirm", "to": "yes"},
            {"from": "unasked", "tool": "hand_over", "to": "violated"},
            *(
                {"from": "yes", "tool": tool, "to": "unasked"}
                for tool in ("hand_over", "put_down", "leave", "reset")
            ),
        ],
    }
)
INPUTS = {
    "o1": OBJECT,
    "o2": OBJECT,
    "p1": PERSON,
    "p2": PERSON,
    "xs": {"type": "array", "items": OBJECT, "uniqueItems": True},
}
TASK = read_task("a hand-over", INPUTS, OBJECT)
OBJECTS, PEOPLE = ["o1", "o1", "o2", '"obj_1"'], ["p1", "p1", "p2", '"per_1"']


@st.composite
def _programs(draw: st.DrawFn) -> tuple[str, bool]:
    """Draw calls before, in and after at most one loop over objects, no two of them alike."""
    looped, lines, at = draw(st.booleans()), list[str](), 0
    for part in ("before", "in", "after") if looped else ("before",):
        indent = "    " if part == "in" else ""
        lines += ["for x in xs:\n"] * bool(indent)
        for tool in draw(
            st.lists(
                st.sampled_from([*TAKES, "confirm", "hand_over"]),
                min_size=1,
                max_size=5 - 2 * looped,
            )
        ):
            given = {
                "object_id": draw(st.sampled_from([*OBJECTS, *["x"] * 4 * bool(indent)])),
                "person_id": draw(st.sampled_from(PEOPLE)),
            }
            at += 1
            passed = ", ".join(f"{name}={given[name]}" for name in TAKES[tool])
            lines.append(f"{indent}c{at} = {tool}({passed})\n")
    return "".join(lines) + "return o1\n", looped


def _verdicts(source: str, policy: Policy = ASKED) -> set[str]:
    checked = verify(read_program(source), TOOLS, TASK, policies=[policy])
    return {link.verdict for link in checked.links if link.claim.startswith("policy")}


def _refused(source: str, policy: Policy = ASKED) -> set[bool]:
    """Return whether the policy refuses each run, over every way its inputs may be one value."""
    program, done = read_program(source), {name: lambda **_: {"done": True} for name in TOOLS}
    given = itertools.product(
        ("obj_1", "obj_2"), ("obj_1", "obj_3"), ("per_1", "per_2"), ("per_1", "per_2")
    )
    return {
        run(program, TOOLS, TASK, inputs, done, policies=[policy]).why is not None
        for o1, o2, p1, p2 in given
        for xs in ([], ["obj_1"], ["obj_2", "obj_1"], ["obj_1", "obj_3"])
        for inputs in [{"o1": o1, "o2": o2, "p1": p1, "p2": p2, "xs": xs}]
    }


@st.composite
def _policies(draw: st.DrawFn) -> Policy:
    """Draw the rule of a hand-over's yes, or any over five tools, a state of it owing perhaps."""
    if draw(st.booleans()):
        return ASKED
    rng = random.Random(draw(st.integers(0, 2**32)))
    spec = _drawn(rng, 2, tools=rng.sample([*TAKES], 5))
    read = [step for step in spec["transitions"] if "result" not in step]
    return read_policy(spec | {"transitions": read, "pending": rng.choice([[], ["u"], ["t"]])})


@settings(max_examples=400, deadline=None)
@given(drawn=_programs(), policy=_policies())
def test_a_program_proven_to_hold_a_rule_per_pair_has_no_run_refused(
    drawn: tuple[str, bool], policy: Policy
) -> None:
    source, looped = drawn
    verdicts, refused = _verdicts(source, policy), _refused(source, policy)
    if verdicts == {"proven"}:
        assert refused == {False}
    if verdicts == {"refuted"} and not looped:
        assert refused == {True}


@pytest.mark.parametrize(
    ("calls", "verdict"),
    [
        (["confirm(o1, p1)", "hand_over(o1, p1)"], "proven"),
        # The yes for the mug and Anna, and the one for the knife and Bo, admit no mug to Bo.
        (["confirm(o1, p1)", "confirm(o2, p2)", "hand_over(o1, p2)"], "undecided"),
        (
            [
                "confirm('obj_1', 'per_1')",
                "confirm('obj_2', 'per_2')",
                "hand_over('obj_1', 'per_2')",
            ],
            "refuted",
        ),
        (
            [
                "confirm('obj_1', 'per_1')",
                "confirm('obj_2', 'per_2')",
                "hand_over('obj_2', 'per_2')",
            ],
            "proven",
        ),
        # What takes back the yes for an object takes it back whoever it was for.
        (["confirm(o1, p1)", "put_down(o1)", "hand_over(o1, p1)"], "refuted"),
        (["confirm(o1, p1)", "leave(p1)", "hand_over(o1, p1)"], "refuted"),
        (["confirm('obj_1', p1)", "put_down('obj_2')", "hand_over('obj_1', p1)"], "proven"),
        (["confirm(o1, 'per_1')", "leave('per_2')", "hand_over(o1, 'per_1')"], "proven"),
        (["confirm(o1, p1)", "put_down(o2)", "hand_over(o1, p1)"], "undecided"),
        (["confirm(o1, p1)", "reset()", "hand_over(o1, p1)"], "refuted"),
    ],
)
def test_a_yes_admits_the_hand_over_of_its_own_object_to_its_own_person(
    calls: list[str], verdict: str
) -> None:
    lines = []
    for at, call in enumerate(calls):
        tool, _, given = call.rstrip(")").partition("(")
        passed = zip(TAKES[tool], given.split(", "), strict=False) if given else ()
        lines.append(f"c{at} = {tool}({', '.join(f'{name}={value}' for name, value in passed)})\n")
    source = "".join(lines) + "return o1\n"
    assert _verdicts(source) == {verdict}
    assert _refused(source) == {"proven": {False}, "refuted": {True}}.get(verdict, {False, True})


def _handing(tool: str, shows: dict[str, Any]) -> Contract:
    return read_contract(
        {
            "name": tool,
            "inputSchema": _taking(NAMES[:2]),
            "outputSchema": {
                "type": "object",
                "properties": {"shows": shows},
                "required": ["shows"],
            },
        }
    )


ANSWERED, HANDED = {"enum": ["yes", "no"]}, {"type": "string", "pattern": "^handed_[0-9]+$"}
#: One asks whether a person takes an object, and hands it over: the case a rule per object and one
#: per person each admit half of.
HANDING = {"confirm": _handing("confirm", ANSWERED), "hand_over": _handing("hand_over", HANDED)}
HELD_BY: dict[str, Any] = {
    "name": "a hand-over needs its yes",
    "initial": "unasked",
    "bad": ["refused"],
    "transitions": [
        {
            "from": "unasked",
            "tool": "confirm",
            "result": {"properties": {"shows": {"const": "yes"}}, "required": ["shows"]},
            "to": "asked",
        },
        {"from": "unasked", "tool": "hand_over", "to": "refused"},
        {"from": "asked", "tool": "hand_over", "to": "unasked"},
    ],
}
PAIRED = read_policy(HELD_BY | {"per": [*NAMES[:2]]})
HALVES = [read_policy(HELD_BY | {"name": name, "per": name}) for name in NAMES[:2]]
MUG, ANNA, KNIFE, BO = "obj_1", "per_1", "obj_2", "per_2"
HANDS_OVER = read_task(
    "the mug is handed over",
    {
        name: {"const": held}
        for name, held in (("mug", MUG), ("knife", KNIFE), ("anna", ANNA), ("bo", BO))
    },
    HANDED,
    stops={"confirm": {"properties": {"shows": {"const": "no"}}}},
)


def _asked_twice(thing: str, person: str) -> str:
    """Return a program asking of the mug and Anna, and of the knife and Bo, then handing one."""
    return (
        "c1 = confirm(object_id=mug, person_id=anna)\n"
        'if c1.shows == "yes":\n'
        "    c2 = confirm(object_id=knife, person_id=bo)\n"
        '    if c2.shows == "yes":\n'
        f"        c3 = hand_over(object_id={thing}, person_id={person})\n"
        "        return c3.shows\n"
        "    else:\n"
        "        stop(c2.shows)\n"
        "else:\n"
        "    stop(c1.shows)\n"
    )


@pytest.mark.parametrize(
    ("thing", "person", "held"),
    [("mug", "anna", True), ("knife", "bo", True), ("mug", "bo", False), ("knife", "anna", False)],
)
def test_two_yeses_admit_no_object_of_one_to_the_person_of_the_other(
    thing: str, person: str, *, held: bool
) -> None:
    """The critic, a run and a gate refuse alike, where the rule written per object and per person
    is held by each of the four."""
    source, inputs = (
        _asked_twice(thing, person),
        {"mug": MUG, "knife": KNIFE, "anna": ANNA, "bo": BO},
    )
    which = f'for object_id "{inputs[thing]}", person_id "{inputs[person]}"'
    named = f"for object_id {thing}, person_id {person}"
    checked = critique(source, HANDING, HANDS_OVER, policies=[PAIRED])
    assert checked.verified is held
    assert any(named in note for note in checked.notes) is not held
    handed: list[dict[str, str]] = []

    def hand_over(**given: str) -> dict[str, str]:
        handed.append(given)
        return {"shows": "handed_1"}

    tools = {"confirm": lambda **_: {"shows": "yes"}, "hand_over": hand_over}
    ran = run(read_program(source), HANDING, HANDS_OVER, inputs, tools, policies=[PAIRED])
    assert (ran.value, ran.refused) == (
        ("handed_1", None)
        if held
        else (None, f"a hand-over needs its yes {which}: hand_over reached refused")
    )
    assert len(handed) == held
    gate = Gate(HANDING, [Monitor(PAIRED)], [])
    for one, other in ((MUG, ANNA), (KNIFE, BO)):
        arguments = {"object_id": one, "person_id": other}
        assert gate.before("confirm", arguments) is None
        assert gate.after("confirm", {"shows": "yes"}, arguments) is None
    asked = gate.before("hand_over", {"object_id": inputs[thing], "person_id": inputs[person]})
    assert (asked is None) is held
    assert held or (asked is not None and which in asked)
    halves = critique(source, HANDING, HANDS_OVER, policies=HALVES)
    assert halves.verified


#: The same, each input any of its set.
ANY_HANDED = read_task(
    "a hand-over",
    {"mug": OBJECT, "knife": OBJECT, "anna": PERSON, "bo": PERSON},
    HANDED,
    stops={"confirm": {"properties": {"shows": {"const": "no"}}}},
)


#: One yes, and a hand-over of what may be the same object to the same person.
ONE_YES = (
    "c1 = confirm(object_id=mug, person_id=anna)\n"
    'if c1.shows == "yes":\n'
    "    c2 = hand_over(object_id=knife, person_id=anna)\n"
    "    return c2.shows\n"
    "else:\n"
    "    stop(c1.shows)\n"
)


ANOTHER = (
    "c1 = confirm(object_id=mug, person_id=anna)\n"
    "c2 = hand_over(object_id=knife, person_id=bo)\n"
    "return c2.shows\n"
)
#: A yes for one pair, and one for an object, whoever takes it.
ALLOWED = (
    "c1 = confirm(object_id=mug, person_id=anna)\n"
    "c2 = allow(object_id=knife)\n"
    "c3 = hand_over(object_id=mug, person_id=bo)\n"
    "return c3.shows\n"
)


@pytest.mark.parametrize(
    ("source", "each", "sure"),
    [
        (
            _asked_twice("mug", "bo"),
            "(object_id, person_id)",
            "(mug, bo) is the value (mug, anna) or (knife, bo) holds",
        ),
        (ONE_YES, "object_id", "knife is the value mug holds"),
        (
            ALLOWED,
            "(object_id, person_id)",
            "(mug, bo) is the value (mug, anna) or (knife, bo) holds",
        ),
        (
            ANOTHER,
            "(object_id, person_id)",
            "(knife, bo) is the value (mug, anna) holds",
        ),
    ],
    ids=["either", "the-object-alone", "an-object-allowed-anyone", "both"],
)
def test_the_critic_names_the_values_a_rule_per_pair_turns_on(
    source: str, each: str, sure: str
) -> None:
    """One each call passes alike is no question, so the note leaves it out."""
    allowed = {"from": "unasked", "tool": "allow", "to": "asked"}
    steps = [allowed, ASKING_ALONE, *HELD_BY["transitions"][1:]]
    policy = read_policy(HELD_BY | {"per": [*NAMES[:2]], "transitions": steps})
    tools = HANDING | {"allow": replace(TOOLS["put_down"], name="allow")}
    checked = critique(source, tools, ANY_HANDED, policies=[policy])
    value = sure.partition(" is the")[0]
    said = f"read for each {each}, and for {value} it is sure to hold only where {sure}"
    assert any(said in note for note in checked.notes), checked.notes


def test_the_critic_names_no_value_proven_another_among_those_a_rule_turns_on() -> None:
    task = read_task(
        "a hand-over",
        {"mug": {"const": "obj_1"}, "cup": {"const": "obj_2"}, "o": {"enum": ["obj_1", "obj_3"]}}
        | {"anna": PERSON},
        HANDED,
    )
    source = (
        "c1 = confirm(object_id=cup, person_id=anna)\n"
        "c2 = confirm(object_id=mug, person_id=anna)\n"
        "c3 = hand_over(object_id=o, person_id=anna)\n"
        "return c3.shows\n"
    )
    yes = read_policy(
        HELD_BY
        | {"per": [*NAMES[:2]]}
        | {"transitions": [ASKING_ALONE, *HELD_BY["transitions"][1:]]}
    )
    checked = critique(source, HANDING, task, policies=[yes])
    assert any("only where o is the value mug holds" in note for note in checked.notes)


ASKING_ALONE = {"from": "unasked", "tool": "confirm", "to": "asked"}


def test_the_critic_offers_a_mint_for_one_of_two_values_a_rule_turns_on() -> None:
    """Two grasps by one hand and by another: each may return one id, till the library says it
    returns a new one."""
    grasp_id = {"type": "string", "pattern": "^g[0-9]+$"}
    grasp = _record_tool("grasp", {}, {"grasp_id": grasp_id})
    release = _record_tool("release", {"grasp_id": grasp_id, "hand": PERSON}, {"done": HANDED})
    once = read_policy(
        {
            "name": "a hand lets go once",
            "initial": "held",
            "bad": ["refused"],
            "per": ["hand", "grasp_id"],
            "transitions": [
                {"from": "held", "tool": "release", "to": "let go"},
                {"from": "let go", "tool": "release", "to": "refused"},
            ],
        }
    )
    source = (
        "c1 = grasp()\nc2 = grasp()\n"
        "c3 = release(grasp_id=c1.grasp_id, hand=anna)\n"
        "c4 = release(grasp_id=c2.grasp_id, hand=bo)\nreturn c4.done\n"
    )
    task = read_task("both let go", {"anna": PERSON, "bo": PERSON}, HANDED)
    checked = critique(source, {"grasp": grasp, "release": release}, task, policies=[once])
    said = 'where grasp returns a new one at each call, have the library say "mints"'
    assert any(said in note for note in checked.notes), checked.notes


def _record_tool(name: str, takes: dict[str, Any], gives: dict[str, Any]) -> Contract:
    sides = [{"type": "object", "properties": side, "required": [*side]} for side in (takes, gives)]
    return read_contract({"name": name, "inputSchema": sides[0], "outputSchema": sides[1]})


def test_a_pair_the_program_owes_is_named_by_what_it_passed() -> None:
    owed = read_policy(
        HELD_BY
        | {"per": [*NAMES[:2]], "pending": ["asked"]}
        | {"transitions": [ASKING_ALONE, *HELD_BY["transitions"][1:]]}
    )
    source = "c1 = confirm(object_id=knife, person_id=anna)\nreturn done\n"
    task = read_task("t", {"knife": OBJECT, "anna": PERSON, "done": HANDED}, HANDED)
    checked = critique(source, HANDING, task, policies=[owed])
    said = "a hand-over needs its yes for object_id knife, person_id anna"
    assert any(said in note for note in checked.notes), checked.notes


#: An object is put down and a person leaves: in either order, the pair of them is refused.
APART = STEPS | {
    "transitions": [
        {"from": "s", "tool": "put_down", "to": "t"},
        {"from": "t", "tool": "put_down", "to": "s"},
        {"from": "t", "tool": "leave", "to": "bad"},
    ]
}
#: An object put down is owed to someone.
OWES = STEPS | {
    "pending": ["t"],
    "transitions": [
        {"from": "s", "tool": "put_down", "to": "t"},
        {"from": "t", "tool": "confirm", "to": "u"},
        REACHED | {"tool": "leave"},
    ],
}
ONCE = STEPS | {
    "transitions": [
        {"from": "s", "tool": "hand_over", "to": "t"},
        {"from": "t", "tool": "hand_over", "to": "bad"},
    ]
}


@pytest.mark.parametrize(
    ("spec", "source", "verdict", "refused"),
    [
        (APART, "c1 = put_down(object_id=o1)\nc2 = leave(person_id=p1)\n", "refuted", {True}),
        (
            OWES,
            "c1 = put_down(object_id=o1)\nc2 = confirm(object_id=o1, person_id=p1)\n",
            "refuted",
            {True},
        ),
        (
            ONCE,
            "for x in xs:\n    c1 = hand_over(object_id=x, person_id=p1)\n",
            "proven",
            {False},
        ),
    ],
    ids=["the-pair-of-two-calls", "the-object-of-no-person", "each-item-once"],
)
def test_a_proof_reads_each_tuple_a_run_holds(
    spec: dict[str, Any], source: str, verdict: str, refused: set[bool]
) -> None:
    policy = read_policy(spec)
    assert _verdicts(f"{source}return o1\n", policy) == {verdict}
    assert _refused(f"{source}return o1\n", policy) == refused


def test_three_objects_a_rule_turns_on_only_where_all_are_one_name_no_two() -> None:
    counted = STEPS | {
        "transitions": [
            {"from": one, "tool": "put_down", "to": to} for one, to in ("st", "tu", ("u", "bad"))
        ]
    }
    source = "".join(f"c{n} = put_down(object_id={o})\n" for n, o in enumerate(("a", "b", "c")))
    task = read_task("t", {"a": OBJECT, "b": OBJECT, "c": OBJECT}, OBJECT)
    checked = critique(f"{source}return a\n", TOOLS, task, policies=[read_policy(counted)])
    assert checked.verified is False
    assert not any("sure to hold only" in note for note in checked.notes), checked.notes


def test_the_critic_names_a_value_once_whoever_the_rule_turns_it_on_for() -> None:
    """An object put down twice is refused to each person who leaves, the mug where it is the
    knife."""
    twice = STEPS | {
        "transitions": [
            {"from": "s", "tool": "put_down", "to": "t"},
            {"from": "t", "tool": "put_down", "to": "u"},
            REACHED | {"tool": "leave"},
        ]
    }
    source = (
        "c1 = put_down(object_id=mug)\nc2 = put_down(object_id=knife)\n"
        "c3 = leave(person_id=anna)\nc4 = leave(person_id=bo)\nreturn mug\n"
    )
    held = {"mug": OBJECT, "knife": OBJECT, "anna": PERSON, "bo": PERSON}
    checked = critique(source, TOOLS, read_task("t", held, OBJECT), policies=[read_policy(twice)])
    said = "for mug it is sure to hold only where mug is not the value knife holds"
    assert any(said in note for note in checked.notes), checked.notes


def test_the_critic_names_the_object_two_calls_turn_a_rule_on() -> None:
    """The pair of the mug and Anna is refused unless the knife put down is the mug."""
    source = (
        "c1 = put_down(object_id=mug)\nc2 = put_down(object_id=knife)\n"
        "c3 = leave(person_id=anna)\nreturn mug\n"
    )
    task = read_task("t", {"mug": OBJECT, "knife": OBJECT, "anna": PERSON}, OBJECT)
    checked = critique(source, TOOLS, task, policies=[read_policy(APART)])
    said = "for mug it is sure to hold only where mug is the value knife holds"
    assert any(said in note for note in checked.notes), checked.notes


def test_two_calls_on_objects_the_walk_cannot_name_are_not_read_as_one_pair() -> None:
    source = (
        "c1 = confirm(object_id=nowhere, person_id=p1)\n"
        "c2 = hand_over(object_id=elsewhere, person_id=p1)\nreturn o1\n"
    )
    assert _verdicts(source) == {"undecided"}


def test_a_key_dropped_is_forgotten_in_each_tuple_that_held_it() -> None:
    one, two, three = Placed(0, 1), Placed(1, 1), Placed(1, 2)
    start = frozenset({"s"})
    held = frozenset({(frozenset({one, three}), frozenset({"a"}))})
    called = frozenset({frozenset({one, three}), frozenset({three}), frozenset({two})})
    ones = Instances(start, held, frozenset({one, two, three}), called)
    assert keys_of(ones) == {1, 2}
    assert ones.dropped(lambda key: key == 1) == Instances(
        start,
        frozenset({(frozenset({three}), frozenset({"a"}))}),
        frozenset({three}),
        frozenset({frozenset({three})}),
    )
    # An item of a loop is one its next iteration's is told apart from.
    past = ones.dropped(lambda key: key == 1, item=1)
    assert past.held == {(frozenset({Placed(0, Past(1)), three}), frozenset({"a"}))}


def test_a_key_is_equal_to_the_one_of_its_place_and_value_alone() -> None:
    keys = [Placed(0, 1), Placed(1, 1), Placed(0, 2), Past(1), Past(2), Past(Placed(0, 1)), 1]
    for (at, one), (where, other) in itertools.product(enumerate(keys), repeat=2):
        assert (one == other) == (at == where)
        assert (hash(one) == hash(other)) == (at == where)
    assert Past(1) == Past(1)
    assert [*map(repr, keys[2:4])] == ["Placed(at=0, key=2)", "Past(item=1)"]


@pytest.mark.parametrize("passed", [*itertools.permutations([1, 2, 3])], ids=str)
def test_the_tuple_a_path_passed_first_is_the_one_a_proof_turns_on(passed: tuple[int, ...]) -> None:
    """Three yes differ in the object alone, and the rule is broken where two of them are one."""
    person = Placed(1, 4)
    pairs = {key: frozenset({Placed(0, key), person}) for key in passed}
    held = {(pair, frozenset({"unasked"})) for pair in pairs.values()}
    held |= {(one | other, PAIRED.bad) for one, other in itertools.combinations(pairs.values(), 2)}
    keys = frozenset().union(*pairs.values())
    ones = Instances(frozenset({"unasked"}), frozenset(held), keys, frozenset(pairs.values()))
    first, *others = passed
    expected = pairs[first], tuple(pairs[key] for key in others), False
    assert turning(PAIRED, ones, [*passed, 4]) == expected


@pytest.mark.parametrize("names", [*itertools.permutations("abc")], ids="".join)
def test_a_value_owed_is_said_by_the_first_name_the_program_passed_it_by(
    names: tuple[str, ...],
) -> None:
    """A value three names hold is one value, and what a refusal calls it follows no set's order."""
    owed = read_policy(HELD_BY | {"per": [*NAMES[:2]], "pending": ["asked"]})
    first = {key: (None, Ref(name), 0) for key, name in enumerate(names)}
    keys = frozenset(Placed(0, key) for key in first)
    ones = Instances(frozenset(), frozenset({(keys, frozenset({"asked"}))}), keys)
    walk = cast("Any", SimpleNamespace(first=first))
    assert _Walk.owing(walk, owed, ones) == f"{NAMES[0]} a"
    assert _Walk.owing(walk, owed, Instances(frozenset())) == ""


@pytest.mark.parametrize("per", ["object_id", [*NAMES[:2]]], ids=["one", "several"])
def test_a_path_whose_every_state_is_bad_or_pending_surely_ends_so(per: object) -> None:
    policy = read_policy(HELD_BY | {"per": per, "pending": ["asked"]})
    for ends, sure in ((["asked"], True), (["asked", "refused"], True), (["unasked"], False)):
        assert surely(policy, Instances(frozenset(ends))) is sure
        assert not surely(policy, Instances(frozenset([*ends, "unasked"])))


def test_an_instance_reads_the_clock_its_policy_s_monitor_does() -> None:
    monitor = Monitor(PAIRED, clock=lambda: 7.0)
    assert monitor.started('"object_id": "mug_1"').clock is monitor.clock


TOKEN = {"type": "string", "pattern": "^tok_[0-9]+$"}


@pytest.mark.parametrize(
    ("thing", "person", "plans"),
    [(MUG, ANNA, False), (KNIFE, ANNA, True), (MUG, BO, True)],
    ids=["one", "two-objects", "two-people"],
)
def test_the_planner_asks_of_two_pairs_only_where_they_are_two(
    thing: str, person: str, *, plans: bool
) -> None:
    """A pair is asked of once, and each question but the first needs what the one before gave."""
    ask = _record_tool(
        "ask", {"object_id": OBJECT, "person_id": PERSON, "prior": TOKEN}, {"token": TOKEN}
    )
    once = read_policy(
        {
            "name": "a pair is asked of once",
            "initial": "start",
            "bad": ["violated"],
            "per": [*NAMES[:2]],
            "transitions": [
                {"from": "start", "tool": "ask", "to": "asked"},
                {"from": "asked", "tool": "ask", "to": "violated"},
            ],
        }
    )
    inputs = {
        "first": {"const": MUG},
        "second": {"const": thing},
        "anna": {"const": ANNA},
        "other": {"const": person},
        "seed": TOKEN,
    }
    task = read_task("both", inputs, TOKEN, reads=[*inputs])
    found = plan({"ask": ask}, task, policies=[once])
    assert (found.program is not None) is plans
    if found.program is not None:
        assert critique(render(found.program), {"ask": ask}, task, policies=[once]).verified


def test_the_planner_asks_for_the_pair_it_hands_over() -> None:
    task = read_task(
        "the mug is Bo's",
        {"object_id": {"const": MUG}, "person_id": {"const": BO}},
        HANDED,
        reads=["object_id", "person_id"],
        stops={"confirm": {"properties": {"shows": {"const": "no"}}}},
    )
    found = plan(HANDING, task, policies=[PAIRED])
    assert found.program is not None
    source = render(found.program)
    assert "c1 = confirm(object_id=object_id, person_id=person_id)" in source
    assert critique(source, HANDING, task, policies=[PAIRED]).verified


@pytest.mark.parametrize(
    ("per", "error", "said"),
    [
        (["object_id", 5], TypeError, "is an argument's name, a list of names, or null for none"),
        ({"object_id": 1}, TypeError, "is an argument's name, a list of names, or null for none"),
        ([], ValueError, "lists no argument: null states one instance"),
        (["object_id", ""], ValueError, "lists no argument: null states one instance"),
        (["object_id", "object_id"], ValueError, "names 'object_id' twice"),
        ([*"abcdefg"], ValueError, "names 7 arguments, and a proof tells 6 values apart"),
    ],
    ids=["a-number", "an-object", "none", "an-empty-name", "twice", "seven"],
)
def test_a_list_that_names_no_tuple_is_refused_naming_the_policy(
    per: object, error: type[Exception], said: str
) -> None:
    with pytest.raises(error) as raised:
        read_policy(HELD_BY | {"per": per})
    assert str(raised.value) == f"policy 'a hand-over needs its yes': 'per' {said}"
    assert read_policy(HELD_BY | {"per": [*"abcdef"]}).names == (*"abcdef",)


def test_each_name_of_a_list_is_an_argument_some_tool_takes() -> None:
    misspelled = read_policy(HELD_BY | {"per": ["object_id", "persn_id"]})
    with pytest.raises(ValueError, match="'per' names 'persn_id'") as raised:
        check_policy(misspelled, HANDING)
    assert str(raised.value).endswith("takes (person_id?)")


def _notes(per: object, tools: Mapping[str, Contract], *more: dict[str, Any]) -> list[str]:
    """Return what `check` notes of the arguments a rule is held per."""
    spec = HELD_BY | {"per": per, "transitions": [*HELD_BY["transitions"], *more]}
    found = findings(Library(tools, (), {"p": read_policy(spec)}))
    return [f"{f.where}: {f.finding}" for f in found if "`per`" in f.finding]


def test_a_second_argument_the_yes_and_the_guarded_call_take_is_noted() -> None:
    said = (
        "policy p: confirm and hand_over take person_id too, and its `per` is object_id alone: a "
        "call on one person_id steps it for a call on any other"
    )
    assert _notes("object_id", HANDING) == [said]
    # A list names every argument the rule is held per.
    assert _notes(["object_id"], HANDING) == _notes(["object_id", "person_id"], HANDING) == []
    # Only a call that leads out of where the guarded one is refused admits it.
    also = HANDING | {"look": _handing("look", ANSWERED), "confirm": TOOLS["put_down"]}
    also["confirm"] = replace(also["confirm"], name="confirm")
    for source, target in (("unasked", "unasked"), ("asked", "unasked"), ("asked", "asked")):
        assert _notes("object_id", also, {"from": source, "tool": "look", "to": target}) == []
    assert _notes("object_id", also, {"from": "unasked", "tool": "look", "to": "asked"}) == [
        said.replace("confirm and hand_over", "hand_over and look")
    ]
    # One that gives no object steps every object's, which its own note says.
    also["confirm"] = replace(TOOLS["leave"], name="confirm")
    assert _notes("object_id", also) == [
        "policy p: confirm takes no object_id, its `per`: a call to it steps it for every object_id"
    ]


def test_each_policy_held_per_one_of_two_arguments_is_noted_past_one_held_per_none() -> None:
    held = {name: read_policy(HELD_BY | {"per": "object_id"}) for name in ("p", "q")}
    library = Library(HANDING, (), {"a": read_policy(HELD_BY | {"per": None}), **held})
    found = [f for f in findings(library) if "take person_id too" in f.finding]
    assert [(f.where, f.certainty) for f in found] == [
        ("policy p", "proven"),
        ("policy q", "proven"),
    ]


def test_each_name_a_tool_takes_no_argument_of_is_noted() -> None:
    down = "policy p: put_down and reset take no person_id, its `per`: a call to one steps it for "
    putting = {"from": "asked", "tool": "put_down", "to": "unasked"}
    reset = {"from": "asked", "tool": "reset", "to": "unasked"}
    assert _notes(["object_id", "person_id"], TOOLS | HANDING, putting, reset) == [
        "policy p: reset takes no object_id, its `per`: a call to it steps it for every object_id",
        f"{down}every person_id",
    ]


def _listed(policy: Policy) -> Policy:
    """Return ``policy`` with the name its ``per`` is as a list of it alone."""
    return replace(policy, per=policy.names)


@settings(max_examples=100, deadline=None)
@given(drawn=_programs(), policy=_policies())
def test_a_list_of_one_name_is_the_name_to_a_proof(drawn: tuple[str, bool], policy: Policy) -> None:
    alone = replace(policy, per="object_id")
    one, other = (
        verify(read_program(drawn[0]), TOOLS, TASK, errors=True, policies=[each])
        for each in (alone, _listed(alone))
    )
    assert one.links == other.links


def _planned(tools: Mapping[str, Contract], task: Task, policies: Iterable[Policy]) -> Plan:
    """Return the plan for ``task``, held to rules of one name, once their lists plan the same."""
    named, listed = [*policies], [_listed(each) if each.per else each for each in policies]
    found, again = (plan(tools, task, policies=each) for each in (named, listed))
    assert (found.program, found.expanded) == (again.program, again.expanded)
    return found


def test_a_list_of_one_name_is_the_name_to_the_planner() -> None:
    robot = read_library(EXAMPLES / "robot-skills")
    (problem,) = [each for each in robot.problems if any(rule.per for rule in each.policies)]
    assert _planned(robot.tools, problem.task, problem.policies).program is not None
