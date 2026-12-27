"""The walk and the planner hold a policy with ``per`` as its instances, by the keys of each."""

from __future__ import annotations

import itertools
from collections.abc import Iterable
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import _instances as instances
from valgebra_planning import verify as verifier
from valgebra_planning._instances import Instances
from valgebra_planning._valgebra import Validator, nothing
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.planner import plan
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.run import run
from valgebra_planning.verify import verify

OBJECT_ID = {"type": "string", "pattern": "^obj_[0-9]+$"}
DONE = {"type": "object", "properties": {"done": {"type": "boolean"}}, "required": ["done"]}


def _tool(name: str, *, takes: bool = True) -> Contract:
    inputs = {"object_id": OBJECT_ID} if takes else {}
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": inputs, "required": [*inputs]},
            "outputSchema": DONE,
        }
    )


TOOLS = {
    "confirm": _tool("confirm"),
    "grasp": _tool("grasp"),
    "reset": _tool("reset", takes=False),
    "clear": _tool("clear"),
    "mark": _tool("mark"),
    "flush": _tool("flush", takes=False),
}
#: A grasp spends its own object's yes; a reset, carrying no object, takes every yes back.
ASKED = read_policy(
    {
        "name": "a grasp needs its own yes",
        "initial": "unasked",
        "bad": ["violated"],
        "per": "object_id",
        "transitions": [
            {"from": "unasked", "tool": "confirm", "to": "yes"},
            {"from": "yes", "tool": "grasp", "to": "unasked"},
            {"from": "unasked", "tool": "grasp", "to": "violated"},
            {"from": "yes", "tool": "reset", "to": "unasked"},
        ],
    }
)
#: A mark is owed a clear of its own object, and a flush settles every one.
OWED = read_policy(
    {
        "name": "a mark is cleared",
        "initial": "idle",
        "bad": [],
        "pending": ["owed"],
        "per": "object_id",
        "transitions": [
            {"from": "idle", "tool": "mark", "to": "owed"},
            {"from": "owed", "tool": "clear", "to": "idle"},
            {"from": "owed", "tool": "flush", "to": "idle"},
        ],
    }
)
INPUTS = {"first": OBJECT_ID, "second": OBJECT_ID, "xs": {"type": "array", "items": OBJECT_ID}}
TASK = read_task("an object", INPUTS, OBJECT_ID)


def _verdicts(source: str, policy: Policy = ASKED, task: Any = TASK) -> dict[str, str]:
    checked = verify(read_program(source), TOOLS, task, errors=True, policies=[policy])
    return {link.where: link.verdict for link in checked.links if link.claim.startswith("policy")}


@pytest.mark.parametrize(
    ("source", "verdict"),
    [
        ("c1 = confirm(object_id=first)\nc2 = grasp(object_id=first)\nreturn first\n", "proven"),
        (
            "c1 = confirm(object_id=first)\nc2 = grasp(object_id=second)\nreturn first\n",
            "undecided",
        ),
        ("c2 = grasp(object_id=first)\nreturn first\n", "refuted"),
        ("c1 = grasp(object_id=first)\nc2 = reset()\nreturn first\n", "refuted"),
        (
            (
                "c1 = confirm(object_id=first)\nc2 = reset()\nc3 = grasp(object_id=first)\n"
                "return first\n"
            ),
            "refuted",
        ),
        (
            (
                'c1 = confirm(object_id="obj_1")\nc2 = grasp(object_id="obj_1")\n'
                'c3 = grasp(object_id="obj_2")\nreturn first\n'
            ),
            "refuted",
        ),
    ],
    ids=["its-own", "another-input", "none", "none-then-reset", "taken-back", "another-constant"],
)
def test_a_yes_admits_the_grasp_of_its_own_object(source: str, verdict: str) -> None:
    # One key holds one value, and a call carrying no object steps every instance: two inputs
    # of one set may be one object. A reset keeps the object a grasp carried named, so the
    # grasp it found unasked is refuted past it.
    assert set(_verdicts(source).values()) == {verdict}


def test_two_inputs_valgebra_proves_apart_are_two_objects() -> None:
    task = read_task(
        "an object",
        {"first": {"const": "obj_1"}, "second": {"const": "obj_2"}},
        {"type": "string"},
    )
    source = "c1 = confirm(object_id=first)\nc2 = grasp(object_id=second)\nreturn first\n"
    assert set(_verdicts(source, task=task).values()) == {"refuted"}


@pytest.mark.parametrize(
    "after",
    ["", "c3 = confirm(object_id=second)\nc4 = grasp(object_id=second)\n"],
    ids=["each-item", "and-one-more"],
)
def test_each_item_confirmed_and_grasped_is_proven(after: str) -> None:
    # The item's instance is its own within an iteration, and a past item's once it ends: the
    # one more object is told apart from every item.
    source = (
        "for x in xs:\n    c1 = confirm(object_id=x)\n    c2 = grasp(object_id=x)\n"
        f"{after}return first\n"
    )
    assert set(_verdicts(source).values()) == {"proven"}


def test_a_past_item_is_held_by_no_key_once_its_iteration_ends() -> None:
    # A mark of one item, then a stop at the next: the past item is owed, which a strong update
    # on the next item's key would have read as cleared.
    source = (
        "for x in xs:\n"
        "    c1 = clear(object_id=x)\n"
        '    if x in ("obj_2",):\n'
        "        stop(x)\n"
        "    c2 = mark(object_id=x)\n"
        "c3 = flush()\nreturn first\n"
    )
    assert _verdicts(source, OWED) == {
        "for:x.error:clear": "undecided",
        "for:x.then": "undecided",
        "for:x.else.error:mark": "undecided",
        "items:x.error:flush": "undecided",
        "empty:x": "proven",
        "items:x": "proven",
    }


def test_a_key_met_first_in_a_loop_holds_a_new_value_where_no_iteration_ran() -> None:
    source = (
        'for x in xs:\n    c1 = confirm(object_id="obj_1")\n'
        'c2 = grasp(object_id="obj_1")\nreturn first\n'
    )
    assert _verdicts(source) == {"empty:x": "refuted", "items:x": "proven"}


def test_an_error_block_holds_the_instances_before_the_call_and_after_it() -> None:
    # The confirmation that answered with an error may not have acted: the block's grasp is of
    # an object that may have no yes, on the side the key was not told apart before the call.
    source = (
        "try:\n"
        '    c1 = confirm(object_id="obj_1")\n'
        "except ToolError:\n"
        '    c2 = grasp(object_id="obj_1")\n'
        "    return first\n"
        'c3 = grasp(object_id="obj_1")\n'
        "return first\n"
    )
    assert _verdicts(source) == {"error:confirm": "undecided", "": "proven"}


def test_an_error_block_keeps_each_instance_its_call_does_not_carry() -> None:
    # The confirmation that answered with an error carried another object: the block's grasp is
    # of the one confirmed before it, whose yes stands on every side.
    source = (
        'c1 = confirm(object_id="obj_1")\n'
        "try:\n"
        '    c2 = confirm(object_id="obj_2")\n'
        "except ToolError:\n"
        '    c3 = grasp(object_id="obj_1")\n'
        "    return first\n"
        'c4 = grasp(object_id="obj_1")\n'
        "return first\n"
    )
    assert _verdicts(source) == {"error:confirm": "proven", "": "proven"}


@pytest.mark.parametrize(("objects", "verdict"), [(6, "proven"), (7, "undecided")])
def test_past_six_keys_the_policy_steps_as_one_set_of_states(objects: int, verdict: str) -> None:
    # The keys are bounded, and past the bound the walk forgets them soundly: it reads the
    # policy as it did with no instance.
    confirms = "".join(f'c{at} = confirm(object_id="obj_{at}")\n' for at in range(1, objects + 1))
    source = f'{confirms}c0 = grasp(object_id="obj_1")\nreturn first\n'
    assert set(_verdicts(source).values()) == {verdict}


def test_a_lapse_is_named_where_the_proof_rests_on_it() -> None:
    lapsing = read_policy(
        {
            "name": "a yes for two minutes",
            "initial": "unasked",
            "bad": ["violated"],
            "per": "object_id",
            "transitions": [
                {"from": "unasked", "tool": "confirm", "to": "yes"},
                {"from": "unasked", "tool": "grasp", "to": "violated"},
                {"from": "yes", "after_s": 120, "to": "unasked"},
            ],
        }
    )
    source = "c1 = confirm(object_id=first)\nc2 = grasp(object_id=first)\nreturn first\n"
    checked = verify(read_program(source), TOOLS, TASK, policies=[lapsing])
    (link,) = (link for link in checked.links if link.claim.startswith("policy"))
    assert link.verdict == "proven"
    assert "the run reaches grasp within 120 s of entering yes" in link.assumed


#: The values a run of a drawn program may hold: two objects for the inputs, three for items.
FIRSTS = ("obj_1", "obj_2")
ITEMS = ([], ["obj_1"], ["obj_2"], ["obj_1", "obj_2"], ["obj_2", "obj_1"], ["obj_3"])
ARGUMENTS = ("first", "second", '"obj_1"', '"obj_3"')


def _statement(tool: str, argument: str, at: int, indent: str) -> str:
    if tool == "reset":
        return f"{indent}c{at} = reset()\n"
    return f"{indent}c{at} = {tool}(object_id={argument})\n"


@st.composite
def _programs(draw: st.DrawFn) -> tuple[str, bool]:
    """Draw a program of the three tools: calls, at most one loop over ``xs``, and its return."""
    step = st.tuples(st.sampled_from(["confirm", "grasp", "reset"]), st.sampled_from(ARGUMENTS))
    before = draw(st.lists(step, max_size=3))
    looped = draw(st.booleans())
    body = (
        draw(
            st.lists(
                st.tuples(step.map(lambda s: s[0]), st.sampled_from([*ARGUMENTS, "x", "x"])),
                min_size=1,
                max_size=3,
            )
        )
        if looped
        else []
    )
    after = draw(st.lists(step, max_size=3))
    lines, at = [], 1
    for tool, argument in before:
        lines.append(_statement(tool, argument, at, ""))
        at += 1
    if looped:
        lines.append("for x in xs:\n")
        for tool, argument in body:
            lines.append(_statement(tool, argument, at, "    "))
            at += 1
    for tool, argument in after:
        lines.append(_statement(tool, argument, at, ""))
        at += 1
    return "".join(lines) + "return first\n", looped


def _refused_somewhere(source: str) -> tuple[bool, bool]:
    """Return whether some run of the program is refused by the policy, and whether every one is."""
    program = read_program(source)
    tools = {name: (lambda **_: {"done": True}) for name in TOOLS}
    outcomes = []
    for first, second in itertools.product(FIRSTS, FIRSTS):
        for xs in ITEMS:
            inputs = {"first": first, "second": second, "xs": xs}
            ended = run(program, TOOLS, TASK, inputs, tools, policies=[ASKED])
            outcomes.append(ended.why is not None and ended.why.check == "policy")
    return any(outcomes), all(outcomes)


@settings(max_examples=150, deadline=None)
@given(drawn=_programs())
def test_a_program_the_walk_proves_has_no_run_the_policy_refuses(drawn: tuple[str, bool]) -> None:
    source, looped = drawn
    verdicts = set(_verdicts(source).values())
    some, every = _refused_somewhere(source)
    if verdicts == {"proven"}:
        assert not some
    if not looped and verdicts == {"refuted"}:
        assert every


TOKEN = {"type": "string", "pattern": "^tok_[0-9]+$"}
ASK = read_contract(
    {
        "name": "ask",
        "inputSchema": {
            "type": "object",
            "properties": {"object_id": OBJECT_ID, "prior": TOKEN},
            "required": ["object_id", "prior"],
        },
        "outputSchema": {"type": "object", "properties": {"token": TOKEN}, "required": ["token"]},
    }
)
#: An object is asked of once: a second ask of one object is refused.
ONCE = read_policy(
    {
        "name": "an object is asked of once",
        "initial": "start",
        "bad": ["violated"],
        "per": "object_id",
        "transitions": [
            {"from": "start", "tool": "ask", "to": "asked"},
            {"from": "asked", "tool": "ask", "to": "violated"},
        ],
    }
)


@pytest.mark.parametrize(
    ("first", "second", "plans"),
    [(OBJECT_ID, OBJECT_ID, False), ({"const": "obj_1"}, {"const": "obj_2"}, True)],
    ids=["may-be-one", "proven-two"],
)
def test_the_planner_asks_of_two_inputs_only_where_they_are_two_objects(
    first: dict[str, Any], second: dict[str, Any], *, plans: bool
) -> None:
    # Two inputs of one set may be one object, which a second ask refuses on every run: the
    # planner holds the instance both may name, as the walk does.
    inputs = {"first": first, "second": second, "seed": TOKEN}
    task = read_task("both", inputs, TOKEN, reads=["first", "second"])
    found = plan({"ask": ASK}, task, policies=[ONCE])
    assert (found.program is not None) == plans
    if found.program is not None:
        checked = verify(found.program, {"ask": ASK}, task, policies=[ONCE])
        assert {link.verdict for link in checked.links if link.claim.startswith("policy")} == {
            "proven"
        }


TICKET = {"type": "string", "pattern": "^tkt_[0-9]+$"}
PICK = read_contract(
    {
        "name": "pick",
        "inputSchema": {
            "type": "object",
            "properties": {"object_id": OBJECT_ID},
            "required": ["object_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"ticket": TICKET},
            "required": ["ticket"],
        },
    }
)
#: The first object is never picked: a guard on the call's arguments.
NOT_THE_FIRST = read_policy(
    {
        "name": "obj_1 is never picked",
        "initial": "start",
        "bad": ["violated"],
        "per": "object_id",
        "transitions": [
            {
                "from": "start",
                "tool": "pick",
                "arguments": {"properties": {"object_id": {"const": "obj_1"}}},
                "to": "violated",
            }
        ],
    }
)


def test_the_planner_steps_an_instance_on_what_each_call_passes() -> None:
    # The call on an input that may be obj_1 may be refused, the one on obj_2 never: a step is
    # read for the values its arguments hold, each call's apart from another's of the same tool.
    inputs = {"first": OBJECT_ID, "second": {"const": "obj_2"}}
    task = read_task("a ticket", inputs, TICKET)
    found = plan({"pick": PICK}, task, policies=[NOT_THE_FIRST])
    assert found.program is not None
    checked = verify(found.program, {"pick": PICK}, task, policies=[NOT_THE_FIRST])
    assert {link.verdict for link in checked.links if link.claim.startswith("policy")} == {"proven"}


def test_two_calls_on_objects_the_walk_cannot_name_are_not_read_as_one_object() -> None:
    # Neither reference reaches a value, so either call may be any object's: the yes may be for
    # another object than the grasp's, which one key for both would have proven.
    source = "c1 = confirm(object_id=nowhere)\nc2 = grasp(object_id=elsewhere)\nreturn first\n"
    assert _verdicts(source) == {"": "undecided"}


def _confirmed(sides: tuple[Iterable[int], ...]) -> str:
    """Return a loop confirming each side's objects, a test on the item choosing the side."""
    lines = ["for x in xs:\n"]
    indent = "    "
    if len(sides) > 1:
        lines.append('    if x in ("obj_1",):\n')
        indent = "        "
    for at, objects in enumerate(sides):
        if at:
            lines.append("    else:\n")
        lines += [f'{indent}c{n} = confirm(object_id="obj_{n}")\n' for n in objects]
    return "".join(lines) + 'c0 = grasp(object_id="obj_1")\nreturn first\n'


@pytest.mark.parametrize(
    ("sides", "verdict"),
    [
        ((range(1, 7),), "proven"),
        ((range(1, 8),), "undecided"),
        ((range(1, 5), (1, 5, 6)), "proven"),
        ((range(1, 5), (1, 5, 6, 7)), "undecided"),
    ],
    ids=["six-in-a-body", "seven-in-a-body", "six-across-sides", "seven-across-sides"],
)
def test_past_six_keys_a_loop_s_iterations_step_the_policy_as_one_set_of_states(
    sides: tuple[Iterable[int], ...], verdict: str
) -> None:
    # Every iteration confirms obj_1, so the grasp after one is proven while the keys an iteration
    # tells apart, on one side or on both sides joined, stay within the bound; past it they are
    # forgotten soundly. With no iteration the grasp has no yes.
    assert _verdicts(_confirmed(sides)) == {"empty:x": "refuted", "items:x": verdict}


def test_two_sides_that_told_the_same_keys_apart_tell_none_apart_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A key each side told apart is told apart on both already: joining them resolves no key.
    def never(_: object, __: object) -> bool:
        return False

    one = instances.resolved(Instances(frozenset({"a"})), "k", never)
    other = instances.resolved(Instances(frozenset({"b"})), "k", never)
    expected = instances.joined(one, other, never)
    resolved: list[object] = []
    resolve = instances.resolved

    def counted(ones: Instances, key: object, apart: Any) -> Instances:
        resolved.append(key)
        return resolve(ones, key, apart)

    monkeypatch.setattr(instances, "resolved", counted)
    assert instances.joined(one, other, never) == expected
    assert resolved == []


def _two_values(_: object, __: object) -> bool:
    return True


def _keyed(base: str, held: dict[str, str], called: Iterable[str] = ()) -> Instances:
    """Return instances whose base is ``base`` and whose key ``k`` holds the state ``held[k]``."""
    return Instances(
        frozenset({base}),
        frozenset((frozenset({key}), frozenset({state})) for key, state in held.items()),
        frozenset(held),
        frozenset(called),
    )


def test_a_path_holding_no_instance_of_a_policy_joins_as_the_other() -> None:
    ones = _keyed("a", {"k": "x"}, called=["k"])
    assert instances.joined(None, ones, _two_values) == ones
    assert instances.joined(ones, None, _two_values) == ones
    assert instances.joined(None, None, _two_values) is None


def test_each_side_tells_apart_the_keys_only_the_other_told_apart() -> None:
    # `k` is told apart on one side alone and `j` on the other: each side's new key holds a
    # value no call there carried, whose instance is at the side's base. A key a call carried is
    # carried on the joined paths only where both carried it.
    one = _keyed("a", {"i": "x", "k": "v"}, called=["i"])
    other = _keyed("b", {"i": "z", "j": "y"}, called=["i", "j"])
    expected = Instances(
        frozenset({"a", "b"}),
        frozenset(
            {
                (frozenset({"i"}), frozenset({"x", "z"})),
                (frozenset({"j"}), frozenset({"a", "y"})),
                (frozenset({"k"}), frozenset({"b", "v"})),
            }
        ),
        frozenset({"i", "j", "k"}),
        frozenset({"i"}),
    )
    assert instances.joined(one, other, _two_values) == expected
    assert instances.joined(other, one, _two_values) == expected


def test_a_side_past_six_keys_joins_the_other_as_one_set_of_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A side past the bound holds its instances as one set of states: the join holds every state
    # either side holds, and tells none of the other side's keys apart.
    weak = Instances(frozenset({"a"}), weak=True)
    keyed = _keyed("b", {"k": "x"}, called=["k"])
    resolved: list[object] = []
    resolve = instances.resolved

    def counted(ones: Instances, key: object, apart: Any) -> Instances:
        resolved.append(key)
        return resolve(ones, key, apart)

    monkeypatch.setattr(instances, "resolved", counted)
    expected = Instances(frozenset({"a", "b", "x"}), weak=True)
    assert instances.joined(weak, keyed, _two_values) == expected
    assert instances.joined(keyed, weak, _two_values) == expected
    assert resolved == []


def test_two_sides_whose_keys_pass_six_together_join_as_one_set_of_states() -> None:
    # Four keys on one side and three on the other are seven once each side tells the other's
    # apart: both sides pass the bound, and the join holds every state either side holds.
    one = _keyed("a", dict.fromkeys(("k1", "k2", "k3", "k4"), "x"))
    other = _keyed("b", dict.fromkeys(("k5", "k6", "k7"), "y"))
    expected = Instances(frozenset({"a", "b", "x", "y"}), weak=True)
    assert instances.joined(one, other, _two_values) == expected
    assert instances.joined(other, one, _two_values) == expected


#: Splits a walk at every read-only call's result: one case holding `obj_1`, one any other.
SPLIT = read_policy(
    {
        "name": "a read is split",
        "initial": "read",
        "bad": [],
        "transitions": [
            {
                "from": "read",
                "hint": "readOnlyHint",
                "result": {"properties": {"object_id": {"const": "obj_1"}}},
                "to": "read",
            }
        ],
    }
)
LOOK = read_contract(
    {
        "name": "look",
        "inputSchema": {
            "type": "object",
            "properties": {"object_id": OBJECT_ID},
            "required": ["object_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"object_id": OBJECT_ID},
            "required": ["object_id"],
        },
        "annotations": {"readOnlyHint": True},
    }
)


def test_each_case_of_a_split_result_is_the_value_its_call_returned() -> None:
    """A case of a result a guard splits is the call's own value in one cell: two calls' cases
    are two values, which a grasp's instance does not take for one, and each is read from the
    input its call was given."""
    task = read_task("an object", INPUTS, OBJECT_ID, reads=["first"])
    source = (
        "c1 = look(object_id=first)\nc2 = look(object_id=second)\n"
        "c3 = confirm(object_id=c1.object_id)\nc4 = grasp(object_id=c2.object_id)\n"
        "return c1.object_id"
    )
    checked = verify(read_program(source), {**TOOLS, "look": LOOK}, task, policies=[ASKED, SPLIT])
    read, held = "return c1.object_id is read from first", "policy a grasp needs its own yes holds"
    found = {
        (link.where, link.claim): link.verdict
        for link in checked.links
        if link.claim in {read, held}
    }
    assert found == {
        (f"case:c1:{one}.case:c2:{other}", claim): verdict
        for one in (0, 1)
        for other in (0, 1)
        for claim, verdict in ((read, "proven"), (held, "undecided"))
    }


@pytest.mark.parametrize(
    ("confirmed", "grasped"),
    [('"obj_1"', '"obj_2"'), ("None", '"obj_2"'), ('"obj_2"', "None")],
    ids=["two-objects", "null-then-an-object", "an-object-then-null"],
)
def test_two_literals_json_tells_apart_are_two_objects(confirmed: str, grasped: str) -> None:
    source = f"c1 = confirm(object_id={confirmed})\nc2 = grasp(object_id={grasped})\nreturn first\n"
    assert set(_verdicts(source).values()) == {"refuted"}


#: Three keys, two inputs and a literal: three pairs.
THREE_KEYS = (
    "c1 = confirm(object_id=first)\nc2 = confirm(object_id=second)\n"
    'c3 = confirm(object_id="obj_1")\nc4 = grasp(object_id=second)\n'
    "c5 = grasp(object_id=first)\nreturn first\n"
)
#: Two keys, met in one order on one side of a test and in the other order on the other.
EITHER_ORDER = (
    'if first in ("obj_1",):\n'
    "    c1 = confirm(object_id=first)\n    c2 = grasp(object_id=second)\n    return first\n"
    "c3 = confirm(object_id=second)\nc4 = grasp(object_id=first)\nreturn first\n"
)


@pytest.mark.parametrize(
    ("source", "questions"),
    [(THREE_KEYS, 3), (EITHER_ORDER, 1)],
    ids=["three-keys", "two-keys-in-either-order"],
)
def test_a_walk_asks_whether_two_keys_hold_two_values_once_for_each_pair(
    monkeypatch: pytest.MonkeyPatch, source: str, questions: int
) -> None:
    """Two keys' sets are asked apart once a walk, whichever key it met first: three keys are
    three pairs, and two keys met in either order on two sides are one."""
    asked: list[Validator[Any]] = []
    inside = verifier.inside

    def counted(values: Validator[Any], target: Validator[Any]) -> str:
        if target is nothing:
            asked.append(values)
        return inside(values, target)

    monkeypatch.setattr(verifier, "inside", counted)
    verdicts = _verdicts(source)
    assert set(verdicts.values()) == {"undecided"}
    assert len(asked) == questions


#: A grasp is late once a minute passed after a yes: a lapse, in a policy with no ``per``.
SOON = read_policy(
    {
        "name": "a grasp soon after a yes",
        "initial": "idle",
        "bad": ["violated"],
        "transitions": [
            {"from": "idle", "tool": "confirm", "to": "waiting"},
            {"from": "waiting", "after_s": 60, "to": "stale"},
            {"from": "waiting", "tool": "grasp", "to": "done"},
            {"from": "stale", "tool": "grasp", "to": "violated"},
        ],
    }
)
#: A grasp follows a look that found `obj_1`: a guard on a result, in a policy with no ``per``.
FOUND = read_policy(
    {
        "name": "a grasp after a find",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {
                "from": "start",
                "tool": "look",
                "result": {"properties": {"object_id": {"const": "obj_1"}}},
                "to": "found",
            },
            {"from": "start", "tool": "grasp", "to": "violated"},
        ],
    }
)


@pytest.mark.parametrize(
    "confirmed",
    [
        "c1 = confirm(object_id=first)\n",
        "try:\n    c1 = confirm(object_id=first)\nexcept ToolError:\n    return first\n",
    ],
    ids=["a-call", "a-call-with-an-error-block"],
)
def test_a_lapse_beside_a_policy_with_per_may_come_due_before_each_call(confirmed: str) -> None:
    source = f"{confirmed}c2 = grasp(object_id=first)\nreturn first\n"
    checked = verify(read_program(source), TOOLS, TASK, policies=[ASKED, SOON])
    (link,) = (
        link
        for link in checked.links
        if link.claim == "policy a grasp soon after a yes holds" and not link.where
    )
    assert (link.verdict, link.assumed) == (
        "proven",
        ("the run reaches grasp within 60 s of entering waiting",),
    )


def test_a_guard_on_a_result_beside_a_policy_with_per_reads_each_case() -> None:
    source = (
        "c1 = look(object_id=first)\nc2 = confirm(object_id=first)\n"
        "c3 = grasp(object_id=first)\nreturn first\n"
    )
    checked = verify(read_program(source), {**TOOLS, "look": LOOK}, TASK, policies=[ASKED, FOUND])
    claim = "policy a grasp after a find holds"
    assert {link.where: link.verdict for link in checked.links if link.claim == claim} == {
        "case:c1:0": "proven",
        "case:c1:1": "refuted",
    }


#: A grasp spends a yes whose result says done, one for each object.
DONE_YES = read_policy(
    {
        "name": "a grasp needs a done yes",
        "initial": "unasked",
        "bad": ["violated"],
        "per": "object_id",
        "transitions": [
            {
                "from": "unasked",
                "tool": "confirm",
                "result": {"properties": {"done": {"const": True}}},
                "to": "yes",
            },
            {"from": "unasked", "tool": "grasp", "to": "violated"},
        ],
    }
)


def test_an_instance_steps_on_the_case_of_the_result_its_guard_reads() -> None:
    source = "c1 = confirm(object_id=first)\nc2 = grasp(object_id=first)\nreturn first\n"
    assert _verdicts(source, DONE_YES) == {"case:c1:0": "proven", "case:c1:1": "refuted"}


#: A confirmation of a name the program does not hold, whose key no reader can name.
UNNAMED_FIRST = (
    "c1 = confirm(object_id=c9)\nc2 = confirm(object_id=first)\n"
    "c3 = grasp(object_id=first)\nreturn first\n"
)


@pytest.mark.parametrize(
    ("source", "policies", "verdicts"),
    [
        (
            "c1 = confirm(object_id=first)\nc2 = grasp(object_id=first)\nreturn first\n",
            [SOON, ASKED],
            ["proven", "proven"],
        ),
        (
            UNNAMED_FIRST,
            [ASKED, OWED],
            ["undecided", "proven"],
        ),
        ("c1 = reset()\nreturn first\n", [ASKED, OWED], ["proven", "proven"]),
    ],
    ids=["a-policy-without-per-first", "a-key-no-reader-names-first", "a-call-carrying-none"],
)
def test_each_policy_with_per_reads_its_own_key_whatever_comes_before_it(
    source: str, policies: list[Policy], verdicts: list[str]
) -> None:
    checked = verify(read_program(source), TOOLS, TASK, policies=policies)
    assert [link.verdict for link in checked.links if link.claim.startswith("policy")] == verdicts


#: A grasp is late once five seconds passed after a yes.
FAST = read_policy(
    {
        "name": "a grasp at once after a yes",
        "initial": "idle",
        "bad": ["violated"],
        "transitions": [
            {"from": "idle", "tool": "confirm", "to": "waiting"},
            {"from": "waiting", "after_s": 5, "to": "stale"},
            {"from": "waiting", "tool": "grasp", "to": "done"},
            {"from": "stale", "tool": "grasp", "to": "violated"},
        ],
    }
)
#: A rest that lapses into nothing bad: no proof rests on its timing.
CALM = read_policy(
    {
        "name": "nothing lapses badly",
        "initial": "idle",
        "bad": [],
        "transitions": [
            {"from": "idle", "tool": "confirm", "to": "resting"},
            {"from": "resting", "after_s": 9, "to": "idle"},
        ],
    }
)
SOON_WITHIN = ("the run reaches grasp within 60 s of entering waiting",)
FAST_WITHIN = ("the run reaches grasp within 5 s of entering waiting",)


@pytest.mark.parametrize(
    ("policies", "looped", "assumed"),
    [
        ([SOON, FAST], False, [("", SOON_WITHIN), ("", FAST_WITHIN)]),
        (
            [SOON, FAST],
            True,
            [("empty:x", ()), ("empty:x", ()), ("items:x", SOON_WITHIN), ("items:x", FAST_WITHIN)],
        ),
        ([CALM, SOON], False, [("", ()), ("", SOON_WITHIN)]),
    ],
    ids=["two-lapses", "two-lapses-in-a-loop", "a-lapse-after-one-no-proof-rests-on"],
)
def test_each_lapsing_policy_names_the_timing_its_own_proof_rests_on(
    policies: list[Policy], *, looped: bool, assumed: list[tuple[str, tuple[str, ...]]]
) -> None:
    grasp = (
        "for x in xs:\n    c2 = grasp(object_id=x)\n" if looped else "c2 = grasp(object_id=first)\n"
    )
    source = f"c1 = confirm(object_id=first)\n{grasp}return first\n"
    checked = verify(read_program(source), TOOLS, TASK, policies=policies)
    links = [link for link in checked.links if link.claim.startswith("policy")]
    assert {link.verdict for link in links} == {"proven"}
    assert [(link.where, link.assumed) for link in links] == assumed


def test_each_lapsing_policy_beside_one_with_per_names_its_own_timing() -> None:
    source = "c1 = confirm(object_id=first)\nc2 = grasp(object_id=first)\nreturn first\n"
    checked = verify(read_program(source), TOOLS, TASK, policies=[ASKED, SOON, FAST])
    links = [link for link in checked.links if link.claim.startswith("policy")]
    assert [(link.verdict, link.assumed) for link in links] == [
        ("proven", ()),
        ("proven", SOON_WITHIN),
        ("proven", FAST_WITHIN),
    ]


def test_a_lapse_beside_a_policy_with_per_reads_the_hints_and_the_case_of_each_call() -> None:
    """A done yes is spent by a call whose hint says it may be made again, a minute at most past
    it, and one not done rests into nothing bad: only the proof of the first names the timing."""
    timed = read_policy(
        {
            "name": "a safe call soon after a done yes",
            "initial": "idle",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "idle",
                    "tool": "confirm",
                    "result": {"properties": {"done": {"const": True}}},
                    "to": "waiting",
                },
                {
                    "from": "idle",
                    "tool": "confirm",
                    "result": {"properties": {"done": {"const": False}}},
                    "to": "resting",
                },
                {"from": "resting", "after_s": 9, "to": "idle"},
                {"from": "resting", "hint": "idempotentHint", "to": "idle"},
                {"from": "waiting", "after_s": 60, "to": "stale"},
                {"from": "waiting", "hint": "idempotentHint", "to": "done"},
                {"from": "stale", "hint": "idempotentHint", "to": "violated"},
            ],
        }
    )
    safe = {**TOOLS["grasp"].listing, "annotations": {"idempotentHint": True}}
    source = "c1 = confirm(object_id=first)\nc2 = grasp(object_id=first)\nreturn first\n"
    tools = {**TOOLS, "grasp": read_contract(safe)}
    checked = verify(read_program(source), tools, TASK, policies=[ASKED, timed])
    hints = f"the annotation hints policy {timed.name} reads"
    claim = f"policy {timed.name} holds"
    links = {link.where: link for link in checked.links if link.claim == claim}
    assert {where: (link.verdict, link.assumed) for where, link in links.items()} == {
        "case:c1:0": ("proven", (hints, *SOON_WITHIN)),
        "case:c1:1": ("proven", (hints,)),
    }


def test_a_lapse_a_loop_s_body_waits_on_is_named_after_the_waits_before_it() -> None:
    source = (
        "c1 = confirm(object_id=first)\nc2 = confirm(object_id=second)\n"
        "for x in xs:\n    c3 = grasp(object_id=x)\nreturn first\n"
    )
    checked = verify(read_program(source), TOOLS, TASK, policies=[SOON])
    assert [
        (link.where, link.assumed) for link in checked.links if link.claim.startswith("policy")
    ] == [
        ("empty:x", ()),
        (
            "items:x",
            (
                "the run reaches confirm within 60 s of entering waiting",
                "the run reaches grasp within 60 s of entering waiting",
            ),
        ),
    ]


def test_a_program_starts_with_the_base_instance_of_each_policy_with_per_alone() -> None:
    per = read_policy(
        {
            "name": "per",
            "initial": "s",
            "bad": ["b"],
            "per": "object_id",
            "transitions": [{"from": "s", "tool": "t", "to": "b"}],
        }
    )
    plain = read_policy(
        {
            "name": "plain",
            "initial": "q",
            "bad": ["b"],
            "transitions": [{"from": "q", "tool": "t", "to": "b"}],
        }
    )
    assert instances.initial([per, plain]) == (Instances(frozenset({"s"})), None)


def test_a_key_dropped_is_forgotten_in_what_it_held_resolved_and_called() -> None:
    held = frozenset({(frozenset({1, 2}), frozenset({"a"}))})
    ones = Instances(frozenset({"s"}), held, frozenset({1, 2}), frozenset({1, 3}))
    assert ones.dropped(lambda key: key == 1) == Instances(
        frozenset({"s"}),
        frozenset({(frozenset({2}), frozenset({"a"}))}),
        frozenset({2}),
        frozenset({3}),
    )


def test_a_call_carrying_no_value_steps_every_value_never_named() -> None:
    """A reset carries no object and spends the yes of every object never marked, while the
    marked one holds no reset's way out: the run ends with each object never named violated,
    though the one it marked is not."""
    spent = read_policy(
        {
            "name": "a reset needs every object marked",
            "initial": "idle",
            "bad": ["violated"],
            "per": "object_id",
            "transitions": [
                {"from": "idle", "tool": "mark", "to": "marked"},
                {"from": "idle", "tool": "reset", "to": "violated"},
            ],
        }
    )
    source = "c1 = mark(object_id=first)\nc2 = reset()\nreturn first\n"
    assert set(_verdicts(source, spent).values()) == {"refuted"}


def test_a_call_carrying_no_value_tells_no_key_apart_and_counts_toward_no_bound() -> None:
    """Five objects are confirmed and a reset takes every yes back; the sixth object is the
    sixth key told apart, within the bound, so its own yes is held to its grasp."""
    confirmed = "".join(f'c{i} = confirm(object_id="obj_{i}")\n' for i in range(1, 6))
    source = (
        f'{confirmed}c6 = reset()\nc7 = confirm(object_id="obj_6")\n'
        'c8 = grasp(object_id="obj_6")\nreturn first\n'
    )
    assert set(_verdicts(source).values()) == {"proven"}
