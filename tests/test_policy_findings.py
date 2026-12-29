"""What `check` notes of a policy's guards, its states and its `per`, each read as written."""

from __future__ import annotations

from typing import Any

import pytest

from valgebra_planning import meaning
from valgebra_planning.contracts import read_contract
from valgebra_planning.library import Library
from valgebra_planning.meaning import findings
from valgebra_planning.policy import Monitor, read_policy

FLAG: dict[str, Any] = {"type": "boolean"}
TEXT: dict[str, Any] = {"type": "string"}
YES: dict[str, Any] = {"properties": {"yes": {"const": True}}}


def _record(*required: str, **properties: Any) -> dict[str, Any]:
    shut = {"type": "object", "properties": properties, "additionalProperties": False}
    return shut | {"required": [*required]}


OBJECT = {"object": TEXT}
ANSWER = _record(yes=FLAG, note=TEXT)
WALK_BAD = {"from": "unasked", "tool": "walk", "to": "refused"}


def _noted(
    transitions: list[dict[str, Any]],
    *,
    answer: dict[str, Any] = ANSWER,
    asking: dict[str, Any] | None = None,
    **policy: Any,
) -> list[str]:
    """Return what `check` notes of one policy over a question, a walk and a stop."""
    named = {
        "ask": (asking or _record("object", **OBJECT), answer),
        "walk": (_record("object", **OBJECT), _record()),
        "stop": (_record(), _record()),
    }
    tools = {
        name: read_contract({"name": name, "inputSchema": taken, "outputSchema": given})
        for name, (taken, given) in named.items()
    }
    spec = {"name": "p", "initial": "unasked", "bad": ["refused"], "per": None}
    held = read_policy(spec | {"transitions": transitions} | policy)
    found = findings(Library(tools, (), {"p": held}))
    noted = [one for one in found if one.where.startswith("policy")]
    assert {one.certainty for one in noted} <= {"proven"}
    return [f"{one.where}: {one.finding}" for one in noted]


def _asked(guard: dict[str, Any], **other: Any) -> list[dict[str, Any]]:
    """Return a walk held until the question is answered inside ``guard``."""
    return [WALK_BAD, {"from": "unasked", "tool": "ask", "result": guard, "to": "asked"} | other]


ABSENT = (
    "policy p, transition 1 (unasked -> asked): a result of ask may leave out yes, and meets its "
    'guard on it without it: `"required": ["yes"]` in the guard asks for it'
)
SHARED = {"properties": {"yes": {"$ref": "#/$defs/yes"}}, "$defs": {"yes": {"const": True}}}
BESIDE = {"properties": YES["properties"] | {"note": {"$ref": "#/$defs/t"}}, "$defs": {"t": TEXT}}
NESTED = {"properties": {"yes": {"$ref": "#/properties/no/not"}, "no": {"not": {"const": True}}}}


@pytest.mark.parametrize(
    ("guard", "answer", "noted"),
    [
        (YES, ANSWER, [ABSENT]),
        (YES | {"required": ["yes"]}, ANSWER, []),
        (YES, _record("yes", yes=FLAG, note=TEXT), []),
        (YES, _record(yes=FLAG, note=TEXT) | {"minProperties": 2}, []),
        # A key the guard holds to nothing its tool may not answer is met either way.
        ({"properties": {"yes": {"const": True}, "note": {"type": "string"}}}, ANSWER, [ABSENT]),
        ({"properties": {"yes": True}}, ANSWER, []),
        (SHARED, ANSWER, [ABSENT]),
        (BESIDE, ANSWER, [ABSENT]),
        # Read alone, the reference names nothing, so the key is read with the whole guard.
        (NESTED, ANSWER, [ABSENT]),
    ],
    ids=[
        *("a-yes", "asked-for", "always-there", "there-with-another", "a-harmless-key"),
        *(
            "any-value",
            "a-definition",
            "a-harmless-key-by-a-definition",
            "a-reference-to-a-neighbor",
        ),
    ],
)
def test_a_guard_an_answer_meets_for_lacking_its_key_is_noted(
    guard: dict[str, Any], answer: dict[str, Any], noted: list[str]
) -> None:
    """An answer of a note alone leads to `asked`, as one with a yes does."""
    assert _noted(_asked(guard), answer=answer) == noted
    if noted:
        steps = {"name": "p", "initial": "unasked", "bad": ["refused"]}
        monitor = Monitor(read_policy(steps | {"transitions": _asked(guard)}))
        asked = monitor.policy.transitions[1]
        assert asked.result is not None
        assert [asked.result.is_valid(one) for one in ({"note": "no one"}, {"yes": False})] == [
            True,
            False,
        ]


def test_a_guard_on_a_key_no_schema_lists_is_not_told_to_require_it() -> None:
    """The note on the key itself names the misspelling, which `required` would keep."""
    loose = {"type": "object", "properties": {"yes": FLAG}}
    noted = _noted(_asked({"properties": {"yess": {"const": True}}}), answer=loose)
    assert len(noted) == 1
    assert "yess (yes?) is in no `properties` of ask's output schema" in noted[0]


def test_a_key_that_is_always_there_is_asked_of_no_set(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[str] = []
    monkeypatch.setattr(meaning, "_met_without", lambda key, *_: asked.append(key))
    always = _record("yes", yes=FLAG, note=TEXT)
    for guard, answer in ((YES | {"required": ["yes"]}, ANSWER), (YES, always), (YES, ANSWER)):
        _noted(_asked(guard), answer=answer)
    assert asked == ["yes"]
    # A call always names the object, which no answer does.
    mug = {"properties": {"object": {"const": "mug"}}}
    _noted([WALK_BAD, {"from": "unasked", "tool": "ask", "arguments": mug, "to": "asked"}])
    assert asked == ["yes"]


STOP_BAD = {"from": "unasked", "tool": "stop", "to": "refused"}
READY = {"from": "asked", "tool": "stop", "to": "ready"}
AT_ONCE = {"from": "unasked", "tool": "stop", "to": "ready"}


@pytest.mark.parametrize(
    ("transitions", "policy", "noted"),
    [
        # Into a bad state, or one that refuses as much, an answer lacking the key is held to more.
        ([{"from": "unasked", "tool": "ask", "result": YES, "to": "refused"}], {}, False),
        ([WALK_BAD | {"from": "asked"}, *_asked(YES)[1:]], {}, False),
        ([*_asked(YES), WALK_BAD | {"from": "asked"}], {}, False),
        ([*_asked(YES), WALK_BAD | {"from": "asked", "tool": "stop"}], {}, True),
        ([*_asked(YES), WALK_BAD | {"from": "asked"}, STOP_BAD], {}, True),
        ([*_asked(YES), WALK_BAD | {"from": "asked"}, READY], {}, True),
        ([*_asked(YES), WALK_BAD | {"from": "asked"}, READY, AT_ONCE], {}, False),
        ([*_asked(YES), WALK_BAD | {"from": "asked"}, READY | {"to": "unasked"}], {}, False),
        # An obligation the answer ends is ended by one lacking the key.
        (_asked(YES)[1:], {"bad": [], "pending": ["unasked"]}, True),
        (
            [{"from": "unasked", "tool": "ask", "result": YES, "to": "refused"}],
            {"pending": ["unasked"]},
            False,
        ),
        (_asked(YES)[1:], {"bad": [], "pending": ["unasked", "asked"]}, False),
        (_asked(YES)[1:], {"bad": [], "pending": ["asked"]}, False),
    ],
    ids=[
        *("to-a-bad-state", "to-more-refused", "to-as-much", "to-another-refused"),
        *(
            "one-call-refused-for-good",
            "one-call-nearer",
            "no-nearer-than-another-call",
            "to-as-much-and-back",
        ),
        *(
            "an-obligation-ends",
            "to-a-bad-state-from-one",
            "one-obligation-to-another",
            "an-obligation-starts",
        ),
    ],
)
def test_a_guard_met_without_its_key_is_noted_only_where_more_passes_past_it(
    transitions: list[dict[str, Any]], policy: dict[str, Any], *, noted: bool
) -> None:
    found = [one for one in _noted(transitions, **policy) if "leave out" in one]
    assert bool(found) is noted


def test_a_guard_on_a_call_met_without_its_key_is_noted() -> None:
    asking = _record("object", object=TEXT, loud=FLAG)
    loud = {"properties": {"loud": {"const": True}}}
    steps = [WALK_BAD, {"from": "unasked", "tool": "ask", "arguments": loud, "to": "asked"}]
    said = (
        "policy p, transition 1 (unasked -> asked): a call to ask may leave out loud, and meets "
        'its guard without it: `"required": ["loud"]` in the guard asks for it'
    )
    assert _noted(steps, asking=asking) == [said]


STOPPED = {"from": "asked", "tool": "stop", "to": "unasked"}
KEYED = _asked(YES | {"required": ["yes"]})


@pytest.mark.parametrize(
    ("per", "argument", "said"),
    [
        ("object", "object", "stop takes no object, its `per`: a call to it"),
        ("object", "target", "ask and stop take no object, its `per`: a call to one"),
        (None, "target", None),
    ],
    ids=["a-stop", "a-question-of-another-name", "one-instance-stated"],
)
def test_a_tool_that_takes_no_argument_of_a_policy_s_per_is_noted(
    per: str | None, argument: str, said: str | None
) -> None:
    asking = _record(argument, **{argument: TEXT})
    noted = _noted([*KEYED, STOPPED], asking=asking, per=per)
    assert noted == ([f"policy p: {said} steps it for every object"] if said else [])


def _nothing_leaves(state: str, near: str) -> list[str]:
    return [f"policy p: no transition leaves {state} ({near}?): past it the policy refuses nothing"]


@pytest.mark.parametrize(
    ("back", "policy", "noted"),
    [
        ("unaskd", {}, _nothing_leaves("unaskd", "unasked")),
        ("done", {}, []),
        ("unaskd", {"pending": ["unaskd"]}, []),
        ("unaskd", {"bad": ["refused", "unaskd"]}, []),
    ],
    ids=["misspelled", "for-good", "an-obligation", "bad"],
)
def test_a_state_nothing_leaves_is_noted_beside_the_one_it_misspells(
    back: str, policy: dict[str, Any], noted: list[str]
) -> None:
    """A yes admits each later walk: the one that should lead back leads past the policy."""
    steps = [*KEYED, {"from": "asked", "tool": "walk", "to": back}]
    assert _noted(steps, **policy) == noted


def test_a_state_a_lapse_leaves_is_one_a_run_leaves() -> None:
    steps = [*KEYED, {"from": "asked", "tool": "walk", "to": "unaskd"}]
    assert _noted([*steps, {"from": "unaskd", "after_s": 9, "to": "unasked"}]) == []


@pytest.mark.parametrize(
    ("left", "last", "slip"),
    [
        ("unasked", "unaskeed", True),
        ("unasked", "unaskad", True),
        ("unasked", "unaske", True),
        ("unasked", "unaksed", True),
        ("unasked", "unakesd", False),
        ("unasked", "asked", False),
        ("asked", "asked2", False),
        ("step1", "step2", False),
        ("step1", "stepl", True),
        ("held", "hled", True),
        ("held", "hlex", False),
        ("held", "hel", False),
        ("ask", "sak", False),
        ("joint1_up", "joint2_up", False),
        ("joint1_up", "jointx_up", True),
        ("unasked", "xnasked", True),
    ],
)
def test_one_letter_makes_a_slip_and_a_prefix_or_a_number_makes_a_name(
    left: str, last: str, *, slip: bool
) -> None:
    steps = [
        {"from": left, "tool": "walk", "to": "refused"},
        {"from": left, "tool": "stop", "to": last},
    ]
    assert _noted(steps, initial=left) == (_nothing_leaves(last, left) if slip else [])


@pytest.mark.parametrize(
    ("guard", "answer"),
    [
        # Every answer lacking the yes lacks what the guard also asks for.
        (YES | {"required": ["note"]}, _record(yes=FLAG, note=TEXT) | {"minProperties": 2}),
        # An answer may lack the yes, and no such answer has the note the guard asks for.
        (
            YES | {"required": ["note"]},
            _record(yes=FLAG, note=TEXT) | {"dependentRequired": {"note": ["yes"]}},
        ),
        # The guard refuses an answer for its `no`, and none for the yes it holds.
        (
            {"properties": {"yes": {"$ref": "#/properties/no"}, "no": FLAG}},
            {
                "type": "object",
                "anyOf": [_record("yes", yes=FLAG), _record(no={"type": ["string", "boolean"]})],
                "properties": {"yes": FLAG, "no": {"type": ["string", "boolean"]}},
            },
        ),
    ],
    ids=["lacking-another", "never-with-another", "refusing-for-another"],
)
def test_a_guard_a_key_left_out_does_not_open_is_not_noted(
    guard: dict[str, Any], answer: dict[str, Any]
) -> None:
    assert [one for one in _noted(_asked(guard), answer=answer) if "leave out yes" in one] == []


def test_a_guard_is_read_with_the_formats_its_library_asserts() -> None:
    """A day that is no date is refused where `format` is asserted, and one left out passes."""
    day = {"properties": {"day": {"type": "string", "format": "date"}}}
    answer = _record(day=TEXT)
    for asserted in (False, True):
        tools = {
            name: read_contract(
                {"name": name, "inputSchema": _record(), "outputSchema": given},
                assert_format=asserted,
            )
            for name, given in (("ask", answer), ("walk", _record()))
        }
        spec = {"name": "p", "initial": "unasked", "bad": ["refused"], "transitions": _asked(day)}
        held = read_policy(spec, assert_format=asserted)
        found = [one.finding for one in findings(Library(tools, (), {"p": held}))]
        assert any("may leave out day" in one for one in found) is asserted


def test_a_guard_past_one_on_a_hint_is_read_and_one_on_a_result_no_schema_declares() -> None:
    """The first is of no one tool, and what the second's tool returns no schema says."""
    steps = [WALK_BAD, {"from": "asked", "hint": "destructiveHint", "to": "unasked"}, *_asked(YES)]
    assert any("may leave out yes" in one for one in _noted(steps))
    tools = {
        name: read_contract({"name": name, "inputSchema": _record()}) for name in ("ask", "walk")
    }
    spec = {"name": "p", "initial": "unasked", "bad": ["refused"], "transitions": _asked(YES)}
    found = findings(Library(tools, (), {"p": read_policy(spec)}))
    assert not any("leave out" in one.finding for one in found)


def test_a_state_near_a_call_is_near_it_whatever_else_leads_there() -> None:
    """No answer reaches a state that takes a walk: the states before one are held together."""
    steps = [
        {"from": "unasked", "tool": "ask", "to": "asked"},
        {"from": "asked", "tool": "ask", "to": "told"},
        {"from": "asked", "tool": "stop", "to": "unasked"},
        {"from": "told", "tool": "ask", "result": YES, "to": "last"},
        *({"from": at, "tool": "walk", "to": "refused"} for at in ("asked", "told", "last")),
    ]
    assert _noted(steps) == []
