"""What leaves a policy with ``per`` undecided: whether two values a program passed are one."""

from __future__ import annotations

import itertools
from collections.abc import Mapping
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.verify import Sameness, Verification, verify

DOOR = {"type": "string", "pattern": "^[a-z]"}
TEXT = {"type": "string"}
BOOLEAN = {"type": "boolean"}


def _tool(
    name: str,
    takes: Mapping[str, Any],
    gives: Mapping[str, Any],
    *,
    mints: tuple[str, ...] = (),
    **said: bool,
) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
            "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
            "annotations": said,
        },
        mints=mints,
    )


def _library(*tools: Contract) -> dict[str, Contract]:
    return {tool.name: tool for tool in tools}


DOORS = _library(
    _tool("allow", {"door": DOOR}, {"ok": BOOLEAN}),
    _tool("open_door", {"door": DOOR}, {"ok": BOOLEAN}),
    _tool("close", {"door": DOOR}, {"ok": BOOLEAN}),
)
OPEN = _tool("open_door", {"door": DOOR, "request": TEXT}, {"ok": BOOLEAN})


def _requests(request: Contract, *others: Contract) -> dict[str, Contract]:
    return _library(request, OPEN, *others)


REQUESTS = _requests(_tool("request", {"door": DOOR}, {"id": TEXT}))
#: A door opens once a yes was given for it.
ALLOWED = read_policy(
    {
        "name": "its own yes",
        "initial": "shut",
        "bad": ["violated"],
        "per": "door",
        "transitions": [
            {"from": "shut", "tool": "allow", "to": "allowed"},
            {"from": "shut", "tool": "open_door", "to": "violated"},
        ],
    }
)
#: A door opened is closed before the end.
CLOSED = read_policy(
    {
        "name": "a door is closed",
        "initial": "shut",
        "bad": [],
        "pending": ["open"],
        "per": "door",
        "transitions": [
            {"from": "shut", "tool": "open_door", "to": "open"},
            {"from": "open", "tool": "close", "to": "shut"},
        ],
    }
)
#: A request opens one door.
ONCE = read_policy(
    {
        "name": "a request opens once",
        "initial": "new",
        "bad": ["violated"],
        "per": "request",
        "transitions": [
            {"from": "new", "tool": "open_door", "to": "used"},
            {"from": "used", "tool": "open_door", "to": "violated"},
        ],
    }
)
#: A door whose name begins with r alone needs a yes.
RED = read_policy(
    {
        "name": "a red door needs a yes",
        "initial": "shut",
        "bad": ["violated"],
        "per": "door",
        "transitions": [
            {"from": "shut", "tool": "allow", "to": "allowed"},
            {
                "from": "shut",
                "tool": "open_door",
                "arguments": {"type": "object", "properties": {"door": {"pattern": "^r"}}},
                "to": "violated",
            },
        ],
    }
)
NAMES = ("mine", "x", "y", "z")
TASK = read_task(
    "a door",
    {
        **dict.fromkeys(NAMES, DOOR),
        **{key: {"type": "array", "items": DOOR} for key in ("xs", "ys")},
    },
    BOOLEAN,
)


def _checked(
    source: str, policy: Policy = ALLOWED, contracts: Mapping[str, Contract] = DOORS
) -> Verification:
    return verify(read_program(source), contracts, TASK, policies=[policy])


def _calls(*steps: tuple[str, str]) -> str:
    """Return the program making each call of ``steps``, a tool and the door it is passed."""
    lines = [f"c{at} = {tool}(door={door})\n" for at, (tool, door) in enumerate(steps)]
    return "".join(lines) + f"return c{len(steps) - 1}.ok\n"


@pytest.mark.parametrize(
    ("policy", "steps", "turns"),
    [
        (
            ALLOWED,
            [("allow", "x"), ("open_door", "mine")],
            Sameness("door", "mine", ("x",), one=True),
        ),
        (
            ALLOWED,
            [("allow", "x"), ("allow", "y"), ("open_door", "mine")],
            Sameness("door", "mine", ("x", "y"), one=True),
        ),
        (
            ALLOWED,
            [("allow", "x"), ("allow", "y"), ("open_door", "x"), ("open_door", "mine")],
            Sameness("door", "mine", ("x", "y"), one=True),
        ),
        (
            ALLOWED,
            [("allow", '"d"'), ("open_door", "mine")],
            Sameness("door", "mine", ("'d'",), one=True),
        ),
        (
            CLOSED,
            [("open_door", "x"), ("close", "mine")],
            Sameness("door", "x", ("mine",), one=True),
        ),
        (
            ALLOWED,
            [("allow", '"d"'), ("allow", "x"), ("open_door", '"e"')],
            Sameness("door", "'e'", ("x",), one=True),
        ),
        (RED, [("open_door", "mine")], None),
        (
            RED,
            [("allow", "x"), ("open_door", "mine")],
            Sameness("door", "mine", ("x",), one=True),
        ),
    ],
    ids=[
        "a yes",
        "two",
        "one of them opened",
        "a constant",
        "a debt",
        "two constants",
        "a guard",
        "a guard and a yes",
    ],
)
def test_an_undecided_policy_names_the_values_that_may_be_one(
    policy: Policy, steps: list[tuple[str, str]], turns: Sameness | None
) -> None:
    checked = _checked(_calls(*steps), policy)
    at = next(at for at, link in enumerate(checked.links) if link.claim.startswith("policy"))
    assert checked.links[at].verdict == "undecided"
    assert checked.sameness == ({} if turns is None else {at: turns})


#: Two requests asked for one door, each opening it once.
TWICE = (
    "m = request(door=mine)\nn = request(door=mine)\n"
    "a = open_door(door=mine, request=m.id)\nb = open_door(door=mine, request=n.id)\n"
    "return b.ok\n"
)


@pytest.mark.parametrize(
    ("request_tool", "mint"),
    [
        (_tool("request", {"door": DOOR}, {"id": TEXT}), ("request", "id")),
        (_tool("request", {"door": DOOR}, {"id": TEXT}, readOnlyHint=True), None),
        (_tool("request", {"door": DOOR}, {"id": TEXT}, idempotentHint=True), None),
        (_tool("request", {"door": DOOR}, {"id": TEXT}, readOnlyHint=False), ("request", "id")),
    ],
    ids=["no word", "read-only", "idempotent", "it acts"],
)
def test_two_results_of_one_field_name_what_a_library_may_say_of_it(
    request_tool: Contract, mint: tuple[str, str] | None
) -> None:
    checked = _checked(TWICE, ONCE, _requests(request_tool))
    assert [*checked.sameness.values()] == [
        Sameness("request", "m.id", ("n.id",), one=False, mint=mint)
    ]


def test_a_field_a_library_says_is_new_leaves_nothing_to_turn_on() -> None:
    minting = _tool("request", {"door": DOOR}, {"id": TEXT}, mints=("id",))
    checked = _checked(TWICE, ONCE, _requests(minting))
    assert checked.verified
    assert checked.sameness == {}


@pytest.mark.parametrize(
    ("asked", "passed", "others"),
    [
        ("n = ask(door=mine)", "n.id", ("n.id",)),
        ("n = request(door=mine)", "n.other", ("n.other",)),
        ("", "mine", ("mine",)),
        ("", '"d"', ("'d'",)),
    ],
    ids=["another tool", "another field", "an input", "a constant"],
)
def test_values_not_of_one_field_name_no_claim_a_library_may_make(
    asked: str, passed: str, others: tuple[str, ...]
) -> None:
    # A claim tells a field's values from each other alone, not from another field's.
    contracts = _requests(
        _tool("request", {"door": DOOR}, {"id": TEXT, "other": TEXT}),
        _tool("ask", {"door": DOOR}, {"id": TEXT}),
    )
    source = (
        f"m = request(door=mine)\n{asked}\n"
        f"a = open_door(door=mine, request=m.id)\nb = open_door(door=mine, request={passed})\n"
        "return b.ok\n"
    )
    checked = _checked(source, ONCE, contracts)
    assert [*checked.sameness.values()] == [Sameness("request", "m.id", others, one=False)]


def test_a_field_deep_in_a_result_is_named_as_a_library_names_it() -> None:
    nested = {"type": "object", "properties": {"the id": TEXT}, "required": ["the id"]}
    contracts = _requests(_tool("request", {"door": DOOR}, {"held": nested}))
    source = TWICE.replace("m.id", 'm.held["the id"]').replace("n.id", 'n.held["the id"]')
    (turns,) = _checked(source, ONCE, contracts).sameness.values()
    assert turns.mint == ("request", 'held["the id"]')
    said = _tool("request", {"door": DOOR}, {"held": nested}, mints=(turns.mint[1],))
    assert _checked(source, ONCE, _requests(said)).verified


def test_a_field_a_result_may_lack_names_no_claim_a_library_may_make() -> None:
    # A library is refused a claim on a field some result lacks (`contracts.minting`).
    lacking = read_contract(
        {
            "name": "request",
            "inputSchema": {"type": "object", "properties": {"door": DOOR}, "required": ["door"]},
            "outputSchema": {"type": "object", "properties": {"id": TEXT}},
        }
    )
    source = (
        "m = request(door=mine)\nn = request(door=mine)\n"
        'if "id" in m:\n    if "id" in n:\n'
        "        a = open_door(door=mine, request=m.id)\n"
        "        b = open_door(door=mine, request=n.id)\n"
        "        return b.ok\n    stop(n)\nstop(m)\n"
    )
    checked = _checked(source, ONCE, _requests(lacking))
    assert [*checked.sameness.values()] == [Sameness("request", "m.id", ("n.id",), one=False)]


def test_two_results_a_policy_holds_for_as_one_name_no_claim_that_they_are_two() -> None:
    found = _tool("find", {}, {"door": DOOR})
    source = "m = find()\nn = find()\na = allow(door=m.door)\nb = open_door(door=n.door)\n"
    checked = _checked(f"{source}return b.ok\n", contracts=_library(found, *DOORS.values()))
    assert [*checked.sameness.values()] == [Sameness("door", "n.door", ("m.door",), one=True)]


def test_a_value_of_a_call_that_failed_is_one_a_later_call_s_turns_on() -> None:
    # A call that answered with an error may have acted or not, so none is sure to have passed `x`.
    source = (
        "try:\n    a = open_door(door=mine, request=x)\nexcept ToolError:\n"
        "    b = open_door(door=mine, request=y)\n    return b.ok\nreturn a.ok\n"
    )
    assert [*_checked(source, ONCE, REQUESTS).sameness.values()] == [
        Sameness("request", "x", ("y",), one=False)
    ]


def test_a_name_bound_again_is_told_by_the_line_that_passed_it() -> None:
    source = (
        "m = request(door=mine)\na = open_door(door=mine, request=m.id)\n"
        "m = request(door=mine)\nb = open_door(door=mine, request=m.id)\n"
        "n = request(door=mine)\nc = open_door(door=mine, request=n.id)\n"
        "return c.ok\n"
    )
    (turns,) = _checked(source, ONCE, REQUESTS).sameness.values()
    assert (turns.value, turns.others) == ("m.id of line 2", ("m.id of line 4", "n.id"))
    # A value passed twice is told by the first.
    twice = (
        "m = find()\na = allow(door=m.door)\nb = allow(door=m.door)\n"
        "m = find()\nc = open_door(door=m.door)\nreturn c.ok\n"
    )
    found = _library(_tool("find", {}, {"door": DOOR}), *DOORS.values())
    (turns,) = _checked(twice, contracts=found).sameness.values()
    assert (turns.value, turns.others) == ("m.door of line 5", ("m.door of line 2",))


def test_past_the_values_read_apart_a_policy_names_none() -> None:
    task = read_task("a door", dict.fromkeys("abcdefg", DOOR), BOOLEAN)

    def turned(doors: str) -> dict[int, Sameness]:
        steps = [(tool, door) for door in doors for tool in ("allow", "open_door")]
        program = read_program(_calls(*steps))
        return dict(verify(program, DOORS, task, policies=[ALLOWED]).sameness)

    assert turned("abcdef") == {}
    assert [*turned("abcdefg").values()] == [Sameness("door", "", (), one=False)]


def test_a_value_the_program_does_not_hold_leaves_its_own_link_to_say_so() -> None:
    checked = _checked(_calls(("allow", "mine"), ("open_door", "nothing")))
    assert [link.verdict for link in checked.links if link.claim.startswith("policy")] == [
        "undecided"
    ]
    assert checked.sameness == {}


def test_a_policy_without_per_or_not_undecided_turns_on_nothing() -> None:
    steps = [("allow", "x"), ("open_door", "mine")]
    whole = read_policy(
        {
            "name": "some yes",
            "initial": "shut",
            "bad": ["violated"],
            "transitions": [
                {
                    "from": "shut",
                    "tool": "open_door",
                    "arguments": {"type": "object", "properties": {"door": {"pattern": "^r"}}},
                    "to": "violated",
                }
            ],
        }
    )
    assert _checked(_calls(*steps), whole).sameness == {}
    assert _checked(_calls(("open_door", "mine"))).sameness == {}
    assert _checked(_calls(("allow", "mine"), ("open_door", "mine"))).sameness == {}
    # No run takes the side two tests on `y` leave no value, so its link is proven.
    lost = 'if y in ("p",):\n    if y in ("q",):\n        a = allow(door=x)\n'
    lost += "        b = open_door(door=mine)\n        return b.ok\n    stop(y)\nstop(y)\n"
    checked = _checked(lost)
    assert checked.verified
    assert checked.sameness == {}


#: A loop returning at its first item, the policy read there and past the loop.
AT_AN_ITEM = (
    "for d in xs:\n"
    "    b = open_door(door=d)\n"
    "    return b.ok\n"
    "c = open_door(door=mine)\n"
    "return c.ok\n"
)


@pytest.mark.left_open
@pytest.mark.parametrize(
    ("before", "others"),
    [
        ("", {"d"}),
        ("for e in ys:\n    z = allow(door=e)\n", {"d"}),
        ("for e in ys:\n    z = open_door(door=e)\n    return z.ok\n", {"d", "e"}),
    ],
    ids=["alone", "after a loop", "after a loop returning"],
)
def test_each_link_keeps_its_own_values_through_a_loop(before: str, others: set[str]) -> None:
    checked = _checked(f"a = allow(door=mine)\n{before}{AT_AN_ITEM}")
    turned = {checked.links[at]: turns for at, turns in checked.sameness.items()}
    assert {link.verdict for link in turned} == {"undecided"}
    assert all(
        link.claim.startswith("policy") and link.where.endswith(f"for:{turns.value}")
        for link, turns in turned.items()
    )
    assert {*turned.values()} == {Sameness("door", d, ("mine",), one=True) for d in others}


#: What each name of a drawn program holds in a run of it.
WORLD = ("d", "e", "f", "g")
#: Two of them as constants, by the name a note gives each.
WRITTEN = {"'d'": '"d"', "'e'": '"e"'}


def _ends(policy: Policy, steps: list[tuple[str, str]], held: Mapping[str, str]) -> dict[str, bool]:
    """Return whether each door a run passes ends in a state the policy allows, stepped by hand."""
    moves = {(step.source, step.tool): step.target for step in policy.transitions}
    states: dict[str, str] = {}
    for tool, door in steps:
        state = states.get(held[door], policy.initial)
        states[held[door]] = moves.get((state, tool), state)
    wrong = policy.bad | policy.pending
    return {door: state not in wrong for door, state in states.items()}


@settings(max_examples=200, deadline=None)
@given(
    policy=st.sampled_from([ALLOWED, CLOSED]),
    steps=st.lists(
        st.tuples(
            st.sampled_from(["allow", "open_door", "close"]),
            st.sampled_from([*NAMES, *WRITTEN.values()]),
        ),
        min_size=2,
        max_size=6,
    ),
)
def test_the_values_named_decide_each_run_of_a_drawn_program(
    policy: Policy, steps: list[tuple[str, str]]
) -> None:
    """In every run where the value named is one other's alone, the policy holds for it by which."""
    names = [*dict.fromkeys(door for _, door in steps)]
    checked = _checked(_calls(*steps), policy)
    policed = [link for link in checked.links if link.claim.startswith("policy")]
    # No guard reads these policies, so nothing but which values are one is left open.
    assert bool(checked.sameness) == (policed[0].verdict == "undecided")
    for turns in checked.sameness.values():
        value = WRITTEN.get(turns.value, turns.value)
        others = {WRITTEN.get(other, other) for other in turns.others}
        for drawn in itertools.product(WORLD, repeat=len(names)):
            held = dict(zip(names, drawn, strict=True))
            if any(held.get(f'"{door}"', door) != door for door in "de"):
                continue
            alike = {name for name in names if name != value and held[name] == held[value]}
            if len(alike) <= 1:
                right = _ends(policy, steps, held)[held[value]]
                assert right is ((alike <= others and bool(alike)) is turns.one)


@pytest.mark.parametrize(
    ("contracts", "policy", "source", "remedy"),
    [
        (
            DOORS,
            ALLOWED,
            _calls(("allow", "x"), ("allow", "y"), ("open_door", "mine")),
            (
                "the policy is read for each door, and for mine it is sure to hold only where "
                "mine is the value x or y holds, which the program does not show: where the calls "
                "are for one door, pass each the same value, and else make the call it requires "
                "for mine too"
            ),
        ),
        (
            REQUESTS,
            ONCE,
            TWICE,
            (
                "the policy is read for each request, and for m.id it is sure to hold only where "
                "m.id is not the value n.id holds, which the program does not show: test them "
                "into sets with no value in common, or, where request returns a new one at each "
                'call, have the library say "mints": {"request": ["id"]}'
            ),
        ),
        (
            _requests(_tool("request", {"door": DOOR}, {"id": TEXT}, readOnlyHint=True)),
            ONCE,
            TWICE,
            (
                "the policy is read for each request, and for m.id it is sure to hold only where "
                "m.id is not the value n.id holds, which the program does not show: test them "
                "into sets with no value in common"
            ),
        ),
        (
            DOORS,
            RED,
            _calls(("open_door", "mine")),
            (
                "this path may reach a bad state of the policy or end in a pending one: make the "
                "call it requires where it requires it, or leave out the call it forbids"
            ),
        ),
        (
            DOORS,
            ALLOWED,
            _calls(("open_door", "mine")),
            (
                "this path reaches a bad state of the policy or ends in a pending one: make the "
                "call it requires where it requires it, or leave out the call it forbids"
            ),
        ),
    ],
    ids=["one", "two", "two, read-only", "a guard", "surely"],
)
def test_a_note_names_the_edit_the_policy_turns_on(
    contracts: dict[str, Contract], policy: Policy, source: str, remedy: str
) -> None:
    notes = critique(source, contracts, TASK, policies=[policy]).notes
    (note,) = (note for note in notes if f"policy {policy.name} holds" in note)
    assert note.split("; ", 1)[1] == remedy


@pytest.mark.left_open
def test_a_note_past_the_values_read_apart_offers_a_loop_over_them() -> None:
    doors = [f"d{at}" for at in range(7)]
    steps = [(tool, door) for door in doors for tool in ("allow", "open_door")]
    task = read_task("a door", dict.fromkeys(doors, DOOR), BOOLEAN)
    (note,) = critique(_calls(*steps), DOORS, task, policies=[ALLOWED]).notes
    assert note.split("; ", 1)[1] == (
        "the policy is read apart for 6 values of door a path passes, and this path passes more: "
        "pass fewer, or loop over an array of them, each item read by itself"
    )
    looped = (
        "first = allow(door=mine)\nfor d in xs:\n    a = allow(door=d)\n"
        "    b = open_door(door=d)\nreturn first.ok\n"
    )
    assert _checked(looped).verified


@pytest.mark.parametrize(
    ("source", "contracts", "policy", "edited"),
    [
        (
            _calls(("allow", "x"), ("open_door", "mine")),
            DOORS,
            ALLOWED,
            _calls(("allow", "mine"), ("open_door", "mine")),
        ),
        (
            _calls(("allow", "x"), ("open_door", "mine")),
            DOORS,
            ALLOWED,
            _calls(("allow", "x"), ("allow", "mine"), ("open_door", "mine")),
        ),
        (
            (
                "a = open_door(door=mine, request=x)\nb = open_door(door=mine, request=y)\n"
                "return b.ok\n"
            ),
            REQUESTS,
            ONCE,
            (
                'if x in ("p",):\n    if y in ("q",):\n'
                "        a = open_door(door=mine, request=x)\n"
                "        b = open_door(door=mine, request=y)\n"
                "        return b.ok\n    stop(y)\nstop(x)\n"
            ),
        ),
    ],
    ids=["the same value", "the call for it too", "sets apart"],
)
def test_the_edit_a_note_names_proves_the_policy(
    source: str, contracts: dict[str, Contract], policy: Policy, edited: str
) -> None:
    assert _checked(source, policy, contracts).sameness
    checked = _checked(edited, policy, contracts)
    policed = {link.verdict for link in checked.links if link.claim.startswith("policy")}
    assert policed == {"proven"}
