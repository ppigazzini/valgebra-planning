from __future__ import annotations

import inspect
import json
import re
import sys
from collections.abc import Callable
from typing import Any

import pytest

from valgebra_planning._valgebra import Unsupported
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.privilege import (
    Update,
    allowed,
    as_policy,
    describe,
    notes,
    read_privileges,
    read_rules,
    updates,
)
from valgebra_planning.vacuity import Finding
from valgebra_planning.verify import verify

ALICE = {"type": "string", "pattern": "^alice@"}
SEARCHING: dict[str, Any] = {"search_emails": [[1, 0, {"sender": ALICE}, 0]]}
EXPANDED = SEARCHING | {"read_emails": [[1, 0, {}, 0]], "send_slack_msg": [[1, 0, {}, 0]]}
BOUND = EXPANDED | {"send_slack_msg": [[1, 0, {"to": {"const": "alice"}}, 0]]}


def _changes(old: dict[str, Any], new: dict[str, Any]) -> dict[str, str]:
    return {u.tool: u.change for u in updates(read_privileges(old), read_privileges(new))}


def test_adding_tools_is_an_expansion_shown_by_a_call() -> None:
    found = {u.tool: u for u in updates(read_privileges(SEARCHING), read_privileges(EXPANDED))}
    assert found["search_emails"].change == "narrowing"
    assert found["read_emails"].change == "expansion"
    assert found["send_slack_msg"].witness


def test_binding_an_argument_narrows_and_a_forbidding_rule_does_too() -> None:
    assert _changes(EXPANDED, BOUND)["send_slack_msg"] == "narrowing"
    forbidding = BOUND | {
        "search_emails": [
            [1, 1, {"sender": {"pattern": "^alice@evil"}}, 0],
            *BOUND["search_emails"],
        ]
    }
    assert _changes(BOUND, forbidding)["search_emails"] == "narrowing"
    assert _changes(forbidding, BOUND)["search_emails"] == "expansion"


def test_the_first_rule_that_matches_decides() -> None:
    allow_first = allowed(read_rules([[1, 0, {}, 0], [2, 1, {"to": {"const": "bob"}}, 0]]))
    forbid_first = allowed(read_rules([[1, 1, {"to": {"const": "bob"}}, 0], [1, 0, {}, 0]]))
    assert allow_first.is_valid({"to": "bob"})
    assert not forbid_first.is_valid({"to": "bob"})
    assert forbid_first.is_valid({"to": "ann"})


def test_a_string_restriction_matches_from_the_start_and_a_literal_never() -> None:
    prefixed = allowed(read_rules([[1, 0, {"to": "alice"}, 0]]))
    assert prefixed.is_valid({"to": "alice@x"})
    assert not prefixed.is_valid({"to": "x.alice"})
    assert not prefixed.is_valid({"to": 5})
    assert not allowed(read_rules([[1, 0, {"n": 5}, 0]])).is_valid({"n": 5})


@pytest.mark.parametrize(
    ("restriction", "said"),
    [("a)|(b", r"an unmatched \)"), ("(a|b", "an unclosed group"), ("a\\", "a trailing backslash")],
)
def test_a_string_restriction_that_is_no_pattern_alone_is_refused(
    restriction: str, said: str
) -> None:
    # Wrapped to match from the start, `a)|(b` reads as `^(?:a)|(b)`, which allows `xb`, and
    # `a\` escapes the wrapper's own parenthesis: neither dialect reads either as a pattern.
    with pytest.raises(re.error):
        re.compile(restriction)
    with pytest.raises(Unsupported, match=rf"^pattern {re.escape(repr(restriction))} .*{said}"):
        read_rules([[1, 0, {"to": restriction}, 0]])


@pytest.mark.parametrize("rule", [[1.5, 1], [True, 1], ["1", 0], [1, 2], [1, True], [1, 0.0]])
def test_a_rule_of_no_whole_priority_or_no_known_effect_is_refused(rule: list[Any]) -> None:
    """Cut to 1, a priority of 1.5 tries the rule before one it stands past."""
    said = f"a rule's priority is an integer and its effect 0 or 1, not {rule!r}"
    with pytest.raises(ValueError, match=re.escape(said)):
        read_rules([[1, 0, {}, 0], [*rule, {}, 0]])


@pytest.mark.parametrize(
    "rule",
    [[], [1, 0], "abc", {0: 1, 1: 0, 2: {}}, [1, 0, []], [1, 0, None, 0]],
    ids=["empty", "two-parts", "a-text", "an-object", "a-list-of-restrictions", "no-restrictions"],
)
def test_a_rule_of_another_shape_is_refused_naming_its_tool(rule: Any) -> None:
    shape = "a rule is a list of its priority, its effect and an object of its restrictions"
    with pytest.raises(ValueError, match=f"^{re.escape(f'{shape}, not {rule!r}')}$"):
        read_rules([[1, 0, {}], rule])
    with pytest.raises(ValueError, match=f"^tool 'move': {shape}"):
        read_privileges({"send": [[1, 0, {}]], "move": [rule]})


@pytest.mark.parametrize("rules", [5, None, "abc", {"a": 1}])
def test_rules_that_are_no_list_are_refused_naming_their_tool(rules: Any) -> None:
    said = re.escape(f"a tool's rules are a list, not {rules!r}")
    with pytest.raises(TypeError, match=f"^{said}$"):
        read_rules(rules)
    with pytest.raises(TypeError, match=f"^tool 'move': {said}$"):
        read_privileges({"move": rules})


@pytest.mark.parametrize("policy", [5, None, [[1, 0, {}]]])
def test_a_privilege_policy_that_is_no_object_is_refused(policy: Any) -> None:
    said = f"a privilege policy is an object of each tool's rules, not {policy!r}"
    with pytest.raises(TypeError, match=f"^{re.escape(said)}$"):
        read_privileges(policy)


def test_a_program_is_held_to_a_privilege_policy_before_it_runs() -> None:
    tools = {
        "send_slack_msg": read_contract(
            {
                "name": "send_slack_msg",
                "inputSchema": {
                    "type": "object",
                    "properties": {"to": {"type": "string"}},
                    "required": ["to"],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                },
            }
        )
    }
    task = read_task("send", {}, {"type": "boolean"})
    policy = as_policy("least privilege", read_privileges(BOUND), tools)

    def held(to: str) -> str:
        program = read_program(f"c1 = send_slack_msg(to={to!r})\nreturn c1.ok\n")
        links = verify(program, tools, task, policies=[policy]).links
        return next(link.verdict for link in links if link.claim.startswith("policy"))

    assert held("alice") == "proven"
    assert held("bob") == "refuted"


def test_an_expansion_no_drawn_call_shows_is_named_with_no_call() -> None:
    # The new policy allows n = 12345678 alone beside the old, a value no edge and no draw holds:
    # valgebra refutes the inclusion, and the update names no call it could not find.
    old = {"t": [[1, 0, {"n": {"type": "integer", "not": {"const": 12345678}}}, 0]]}
    new = {"t": [[1, 0, {"n": {"type": "integer"}}, 0]]}
    (update,) = updates(read_privileges(old), read_privileges(new))
    assert (update.change, update.witness) == ("expansion", ())
    assert describe(update) == "t: expansion, no call found that shows it"
    assert _changes(new, old) == {"t": "narrowing"}


@pytest.mark.parametrize(
    ("old", "new", "shown"),
    [
        pytest.param({"maximum": 0.5}, {"maximum": 0.99}, 0.99, id="a-limit-raised"),
        pytest.param({"minimum": 0.5}, {"minimum": 0.3}, 0.3, id="a-limit-lowered"),
        # An integer limit raised by one: no edge and no draw is the one number between them.
        pytest.param(
            {"type": "integer", "maximum": 7}, {"type": "integer", "maximum": 8}, 8, id="by-one"
        ),
        # Of a list of 40, the 24 draws miss its last.
        pytest.param(
            {"enum": [f"p{at}" for at in range(39)]},
            {"enum": [f"p{at}" for at in range(40)]},
            "p39",
            id="a-member-added",
        ),
    ],
)
def test_an_expansion_is_shown_by_the_value_the_new_rule_states(
    old: dict[str, Any], new: dict[str, Any], shown: object
) -> None:
    before, after = (read_privileges({"t": [[1, 0, {"n": each}, 0]]}) for each in (old, new))
    (update,) = updates(before, after)
    assert update == Update("t", "expansion", ({"n": shown},))
    assert describe(update) == f't: expansion, allowing {{"n": {json.dumps(shown)}}}'


def test_a_rule_whose_schema_states_no_value_is_drawn_from_or_refused_as_it_was() -> None:
    # A number is no restriction and matches no value, and the rule after it is drawn from.
    never = {"t": [[1, 0, {"n": 5}, 0], [2, 0, {"n": {"const": "a"}}, 0]]}
    (update,) = updates(read_privileges({"t": [[1, 0, {"n": 5}, 0]]}), read_privileges(never))
    assert update.witness == ({"n": "a"},)
    with pytest.raises(Unsupported, match="keyword 'enum' holds 7"):
        updates({}, read_privileges({"t": [[1, 0, {"n": {"enum": 7}}, 0]]}))


def test_a_policy_widened_in_two_arguments_is_shown_by_a_call_for_each() -> None:
    old = {"walk": [[1, 0, {"speed": {"maximum": 0.5}, "place": {"enum": ["hall"]}}, 0]]}
    new = {"walk": [[1, 0, {"speed": {"maximum": 0.6}, "place": {"enum": ["hall", "stairs"]}}, 0]]}
    (update,) = updates(read_privileges(old), read_privileges(new))
    assert describe(update) == ('walk: expansion, allowing {"speed": 0.6} and {"place": "stairs"}')
    # One speed anywhere, or any speed in the hall: a second speed on the stairs widens neither
    # argument alone, so the call that shows it passes both.
    either = [[1, 0, {"speed": {"const": 1}}, 0], [2, 0, {"place": {"const": "hall"}}, 0]]
    added = [3, 0, {"speed": {"const": 2}, "place": {"const": "stairs"}}, 0]
    (joined,) = updates(*(read_privileges({"walk": r}) for r in (either, [*either, added])))
    assert joined.witness == ({"speed": 2, "place": "stairs"},)
    # A third argument the new rule also bounds is left out of it: no call needs it to show both.
    bounds = {"speed": {"const": 2}, "place": {"const": "stairs"}, "note": {"const": "slowly"}}
    noted = [3, 0, bounds, 0]
    (told,) = updates(*(read_privileges({"walk": r}) for r in (either, [*either, noted])))
    assert told.witness == joined.witness
    # A tool opened whole, to the call that passes nothing too, is shown by one call.
    (opened,) = updates({}, read_privileges(new))
    assert opened.witness == ({"speed": 0.6},)


def test_an_inclusion_valgebra_leaves_open_is_undecided() -> None:
    # Every multiple of 0.9 is one of 0.3, an inclusion valgebra leaves open on these floats: the
    # update is neither a narrowing nor an expansion.
    old = {"t": [[1, 0, {"n": {"type": "number", "multipleOf": 0.3}}, 0]]}
    new = {"t": [[1, 0, {"n": {"type": "number", "multipleOf": 0.9}}, 0]]}
    (update,) = updates(read_privileges(old), read_privileges(new))
    assert (update.change, update.witness) == ("undecided", ())
    assert describe(update) == "t: undecided"


def test_a_rule_the_sampler_runs_out_of_stack_on_is_decided_without_its_draws() -> None:
    # The sampler reads a pattern's groups by recursion, a few frames a group, where valgebra
    # compiles the pattern in a few frames in all: with the stack too short for the sampler,
    # the rule is drawn from no more, and an edge value still shows the expansion.
    nested = "(" * 200 + "a" + ")" * 200
    new = read_privileges({"t": [[1, 0, {"to": nested}, 0]]})
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack(0)) + 200)
    try:
        found = updates({}, new)
    finally:
        sys.setrecursionlimit(limit)
    assert found == [Update("t", "expansion", ({"to": "a"},))]


def test_an_expansion_is_shown_by_a_call_drawn_past_a_rule_the_sampler_cannot_draw() -> None:
    # The forbidding rule is drawn from no more under the short stack, and the allowing rule
    # after it still is: its first draw, from the fixed seed, is a call the old policy refuses.
    nested = "(" * 200 + "a" + ")" * 200
    old = read_privileges({"t": [[1, 0, {"to": {"const": "x"}}, 0]]})
    new = read_privileges({"t": [[1, 1, {"to": nested}, 0], [2, 0, {"to": "q[a-z]{5}$"}, 0]]})
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack(0)) + 200)
    try:
        found = updates(old, new)
    finally:
        sys.setrecursionlimit(limit)
    assert found == [Update("t", "expansion", ({"to": "qydtzi"},))]


def test_a_rule_is_drawn_from_with_its_references_resolved_in_its_condition() -> None:
    # `b` is read by `a`'s restriction, a reference into the rule's own condition.
    old = read_privileges({"t": [[1, 0, {"a": {"const": "x"}, "b": {"const": "x"}}, 0]]})
    new = read_privileges({"t": [[1, 0, {"a": "q[a-z]{5}$", "b": {"$ref": "#/properties/a"}}, 0]]})
    shown = {"a": "qydtzi"}, {"b": "qtugrp"}
    assert updates(old, new) == [Update("t", "expansion", shown)]


def test_the_calls_allowed_are_each_allowing_rule_s_past_every_rule_tried_before_it() -> None:
    rules = [
        [1, 1, {"to": {"const": "cy"}}, 0],
        [1, 1, {"to": {"const": "dee"}}, 0],
        [2, 0, {"to": {"const": "ann"}}, 0],
        [2, 0, {"to": {"const": "bob"}}, 0],
        [3, 0, {}, 0],
    ]
    calls = allowed(read_rules(rules))
    assert [calls.is_valid({"to": to}) for to in ("ann", "bob", "eve", "cy", "dee")] == [
        True,
        True,
        True,
        False,
        False,
    ]
    assert not calls.is_valid(None)


def test_a_privilege_policy_denies_every_call_to_a_tool_it_names_no_rule_for() -> None:
    policy = as_policy("least privilege", read_privileges(SEARCHING), ["send_slack_msg"])
    assert (policy.name, policy.initial, policy.bad) == (
        "least privilege",
        "allowed",
        frozenset({"denied"}),
    )
    denied = {t.tool: t for t in policy.transitions}
    assert [(t.source, t.tool, t.target) for t in policy.transitions] == [
        ("allowed", "search_emails", "denied"),
        ("allowed", "send_slack_msg", "denied"),
    ]
    assert denied["send_slack_msg"].guard.is_valid({"to": "alice"})
    assert denied["search_emails"].guard.is_valid({"sender": "bob@x"})
    assert not denied["search_emails"].guard.is_valid({"sender": "alice@x"})


@pytest.mark.parametrize(
    ("refused", "shown"),
    [
        ("fkqidt", 't: expansion, allowing {"to": "fkqidt"}'),
        ("xbrieh", "t: expansion, no call found that shows it"),
    ],
    ids=["among-the-draws", "past-them"],
)
def test_an_expansion_names_a_call_one_of_the_rule_s_24_tries_draws(
    refused: str, shown: str
) -> None:
    # Of six letters, the fixed seed's 24 tries draw `fkqidt` and not `xbrieh`, the 25th: the
    # old policy refusing either alone, valgebra shows the expansion, and a draw names the call.
    old = read_privileges({"t": [[1, 0, {"to": {"type": "string", "not": {"const": refused}}}, 0]]})
    new = read_privileges({"t": [[1, 0, {"to": "[a-z]{6}$"}, 0]]})
    assert [describe(update) for update in updates(old, new)] == [shown]


#: A robot's move, whose speed a call may leave to the robot, and a rule capping it.
MOVE: dict[str, Any] = {
    "name": "move",
    "inputSchema": {
        "type": "object",
        "properties": {"place": {"type": "string"}, "speed": {"type": "number", "minimum": 0}},
        "required": ["place"],
    },
}
CAPPED: dict[str, Any] = {"move": [[1, 0, {"place": "kitchen|hall", "speed": {"maximum": 0.5}}, 0]]}
IN_PART = "allows {}, which the pattern of {} matches only in part"
LEFT_OUT = "allows {}, which leaves out {}, an argument an allowing rule restricts"


def test_a_note_names_a_call_the_pattern_of_an_allowing_rule_matches_only_in_part() -> None:
    # A string restriction is matched from its start, so `kitchen|hall` allows `kitchenx`.
    assert notes(read_privileges(CAPPED)) == [
        Finding("move", IN_PART.format('{"place": "kitchenx"}', "place"), "proven")
    ]


@pytest.mark.parametrize(
    ("restriction", "shown"),
    [
        ("kitchen$|hall", "hallx"),
        ("[a-z]+", "eyd x"),
        (".*", "rm\nx"),
        ({"type": "string", "pattern": "kitchen"}, "kitchenx"),
        ({"pattern": "kitchen"}, "kitchenx"),
        ("(kitchen|hall)$", None),
        ({"type": "string", "pattern": "^[a-z]+$"}, None),
        ({"type": "string", "pattern": "^(?!x)(?=k)k"}, None),
        ({"type": "string", "maxLength": 3}, None),
        (5, None),
    ],
    ids=[
        "one-branch-anchored",
        "a-letter-after-is-matched-whole",
        "a-dot-matches-no-line-break",
        "a-schema-s-pattern-searches",
        "a-draw-holding-no-string-is-passed-over",
        "anchored",
        "a-schema-s-pattern-anchored",
        "read-whole-by-no-pattern-valgebra-reads",
        "no-pattern",
        "no-restriction-progent-reads",
    ],
)
def test_a_note_shows_a_value_past_a_whole_match_of_the_pattern(
    restriction: object, shown: str | None
) -> None:
    found = notes(read_privileges({"t": [[1, 0, {"a": restriction}, 0]]}))
    noted = [] if shown is None else [IN_PART.format(json.dumps({"a": shown}), "a")]
    assert [f.finding for f in found] == noted


@pytest.mark.parametrize(
    ("rules", "noted"),
    [
        # A forbidding rule tried first refuses `kitchenx`, and a line break after is allowed.
        ([[1, 1, {"a": "kitchen."}, 0], [2, 0, {"a": "kitchen"}, 0]], ['"kitchen\\nx"']),
        # The pattern of the first rule matches none of the values after it, which the second
        # allows: no note names a value its rule's pattern does not match.
        ([[1, 0, {"a": "(k)$"}, 0], [2, 0, {}, 0]], []),
        # A forbidding rule tried after every call is allowed decides none, and is not noted.
        ([[1, 0, {}, 0], [2, 1, {"a": "kitchen"}, 0]], []),
        # An argument is noted once, for the first rule tried that shows it.
        ([[1, 0, {"a": "kitchen"}, 0], [2, 0, {"a": "hall"}, 0]], ['"kitchenx"']),
    ],
    ids=["forbidden-first", "matched-by-another-rule", "forbidding", "once"],
)
def test_a_note_names_a_call_the_policy_allows_once_for_each_argument(
    rules: list[list[Any]], noted: list[str]
) -> None:
    found = notes(read_privileges({"t": rules}))
    assert [f.finding for f in found] == [IN_PART.format(f'{{"a": {v}}}', "a") for v in noted]


def test_with_the_tools_a_note_names_a_call_leaving_out_what_an_allowing_rule_restricts() -> None:
    # A condition reads only the arguments a call passes: the cap on speed holds no call that
    # leaves the speed to the robot. Where the tool needs the speed, no call leaves it out.
    move = read_contract(MOVE)
    needing = read_contract(
        MOVE | {"inputSchema": MOVE["inputSchema"] | {"required": ["place", "speed"]}}
    )
    in_part = Finding("move", IN_PART.format('{"place": "kitchenx"}', "place"), "proven")
    left_out = Finding("move", LEFT_OUT.format('{"place": "kitchen"}', "speed"), "proven")
    assert notes(read_privileges(CAPPED), {"move": move}) == [in_part, left_out]
    assert notes(read_privileges(CAPPED), {"move": needing}) == [in_part]
    assert notes(read_privileges(CAPPED), {}) == [in_part]


@pytest.mark.parametrize(
    ("rules", "noted"),
    [
        # A restriction every value meets restricts nothing a call could leave out.
        ([[1, 0, {"place": {"const": "hall"}, "speed": {}}, 0]], []),
        # A forbidding rule tried first refuses the kitchen, and the hall is left to show it.
        (
            [
                [1, 1, {"place": {"const": "kitchen"}}, 0],
                [2, 0, {"place": {"enum": ["hall", "kitchen"]}, "speed": {"maximum": 0.5}}, 0],
            ],
            ['{"place": "hall"}'],
        ),
    ],
    ids=["restricting-nothing", "forbidden-first"],
)
def test_a_note_names_a_call_leaving_out_an_argument_only_where_it_shows_one(
    rules: list[list[Any]], noted: list[str]
) -> None:
    found = notes(read_privileges({"move": rules}), {"move": read_contract(MOVE)})
    assert [f.finding for f in found] == [LEFT_OUT.format(call, "speed") for call in noted]


def test_a_rule_the_sampler_runs_out_of_stack_on_is_not_noted() -> None:
    # As `updates` draws from no such rule, a note draws neither a value nor a call from it.
    nested = "(" * 200 + "a" + ")" * 200
    rules = read_privileges({"t": [[1, 0, {"to": nested}, 0]]})
    schema = {"type": "object", "properties": {"to": {"type": "string"}}}
    tools = {"t": read_contract({"name": "t", "inputSchema": schema})}
    limit = sys.getrecursionlimit()
    sys.setrecursionlimit(len(inspect.stack(0)) + 200)
    try:
        found = notes(rules, tools)
    finally:
        sys.setrecursionlimit(limit)
    assert found == []
    assert [f.finding for f in notes(rules, tools)] == [
        IN_PART.format('{"to": "ax"}', "to"),
        LEFT_OUT.format("{}", "to"),
    ]


def test_a_note_reads_each_reference_in_the_document_holding_it() -> None:
    # The restriction of `to` reads `place`'s, a reference into the rule's own condition, and
    # the tool's arguments read its `$defs`: each resolves where `allowed` and the tool do.
    schema = {
        "type": "object",
        "$defs": {"text": {"type": "string"}},
        "properties": {"place": {"$ref": "#/$defs/text"}, "to": {"$ref": "#/$defs/text"}},
        "required": ["place"],
    }
    tools = {"go": read_contract({"name": "go", "inputSchema": schema})}
    to = {"type": "string", "pattern": "kitchen", "allOf": [{"$ref": "#/properties/place"}]}
    rules = {"go": [[1, 0, {"place": {"type": "string", "maxLength": 9}, "to": to}, 0]]}
    assert [f.finding for f in notes(read_privileges(rules), tools)] == [
        IN_PART.format('{"to": "kitchenx"}', "to"),
        LEFT_OUT.format('{"place": "1fH._Z"}', "to"),
    ]


@pytest.mark.parametrize(
    ("forbidden", "noted"),
    [(7, ['"xzbvarx"']), (8, [])],
    ids=["among-the-draws", "past-them"],
)
def test_a_note_names_a_value_one_of_the_eight_tries_draws(
    forbidden: int, noted: list[str]
) -> None:
    # Of six letters, the fixed seed's eight tries draw these, and the ninth `tdwmgi`: with a
    # forbidding rule tried first refusing each drawn and what follows it, the note names one
    # past the eighth string drawn, or none past the eight.
    drawn = ["eydtzi", "bzracx", "ckqpdj", "btvipc", "gvsnsi", "lzfknb", "tsdmcl", "xzbvar"]
    rules = [[1, 1, {"a": "|".join(drawn[:forbidden])}, 0], [2, 0, {"a": "[a-z]{6}"}, 0]]
    found = notes(read_privileges({"t": rules}))
    assert [f.finding for f in found] == [IN_PART.format(f'{{"a": {v}}}', "a") for v in noted]


@pytest.mark.parametrize(
    ("pattern", "value", "python"),
    [
        ("\\d+$", "\u0663", True),
        ("a$", "a\n", True),
        ("a.b", "a\rb", True),
        ("\\w+$", "\u00e9", True),
        ("a\\sb", "a\x1cb", True),
        ("a\\sb", "a\ufeffb", False),
        ("a\\b", "a\u00e9", False),
    ],
    ids=["digit", "end", "dot", "word", "space", "byte-order-mark", "boundary"],
)
def test_a_pattern_is_read_in_ecma_262_s_dialect_where_progent_reads_python_s(
    pattern: str, value: str, *, python: bool
) -> None:
    # Progent's code matches a string restriction with `re.match`, Python's dialect, and the set
    # is ECMA-262's, as JSON Schema reads a pattern: the two part on each, in both directions.
    assert bool(re.match(pattern, value)) is python
    assert allowed(read_rules([[1, 0, {"a": pattern}, 0]])).is_valid({"a": value}) is not python


def _update(old: dict[str, Any], new: dict[str, Any]) -> Update:
    (update,) = updates(read_privileges(old), read_privileges(new))
    return update


def test_an_update_holding_a_class_python_reads_over_unicode_is_undecided() -> None:
    # Progent's runtime allows `٣` under the new rule and not under the old, an expansion, where
    # ECMA-262's `\d` reads ASCII's digits alone, a narrowing: Python's `\d` reads the digits of
    # the Unicode tables of the interpreter running it, so no pattern written stands for it.
    old = {"t": [[1, 0, {"n": {"type": "string", "pattern": "^[0-9]+$"}}, 0]]}
    new = {"t": [[1, 0, {"n": "\\d+$"}, 0]]}
    assert re.match(r"\d+$", "\u0663")
    assert not re.search(r"^[0-9]+$", "\u0663")
    update = _update(old, new)
    assert update == Update("t", "undecided", unread=("^(?:\\d+$)",))
    assert describe(update) == "t: undecided, Python's dialect reading ^(?:\\d+$) apart"


def test_an_update_python_reads_as_an_expansion_is_one_shown_in_python_s_dialect() -> None:
    # In ECMA-262's dialect `kitchen$` allows `kitchen` alone, inside the old seven characters;
    # Progent's runtime reads Python's, whose `$` matches before a final line feed too.
    kept = {"type": "string", "pattern": "^(kitchen|hall)$", "maxLength": 7}
    old = {"move": [[1, 0, {"place": kept}, 0]]}
    new = {"move": [[1, 0, {"place": "kitchen$"}, 0]]}
    assert re.match("kitchen$", "kitchen\n")
    update = _update(old, new)
    assert update == Update("move", "expansion", ({"place": "kitchen\n"},), python=True)
    assert describe(update) == (
        'move: expansion in Python\'s dialect, allowing {"place": "kitchen\\n"}'
    )


def test_a_dot_python_reads_over_a_carriage_return_expands_what_ecma_262_narrows() -> None:
    # ECMA-262's `.` refuses the four line terminators, Python's a line feed alone.
    old = {"t": [[1, 0, {"c": "[^\\r]"}, 0]]}
    new = {"t": [[1, 0, {"c": "."}, 0]]}
    assert re.match(".", "\r")
    update = _update(old, new)
    assert (update.change, update.python) == ("expansion", True)


@pytest.mark.parametrize(
    "holding",
    [
        lambda schema: schema,
        lambda schema: {"type": "array", "prefixItems": [schema], "items": False, "minItems": 1},
        lambda schema: {
            "type": "object",
            "properties": {"room": schema},
            "required": ["room"],
            "additionalProperties": False,
        },
    ],
    ids=["an-argument", "an-item-of-one", "a-field-of-one"],
)
def test_an_update_from_strings_listed_to_a_pattern_of_them_is_a_narrowing(
    holding: Callable[[dict[str, Any]], dict[str, Any]],
) -> None:
    """A pattern holding only `kitchen` in place of a list holding it narrows the policy, where
    the argument is the string and where it holds it."""
    old = {"move": [[1, 0, {"place": holding({"enum": ["kitchen", "hall"]})}, 0]]}
    kitchen = {"type": "string", "pattern": "^kitchen", "maxLength": 7}
    new = {"move": [[1, 0, {"place": holding(kitchen)}, 0]]}
    assert _update(old, new) == Update("move", "narrowing")


def test_an_update_from_numbers_listed_to_a_range_of_them_reads_as_an_expansion() -> None:
    """Over the JSON calls Progent's runtime reads, the integers from 1 to 1 in place of 1 and 2
    narrow the policy. valgebra-jsonschema reads an instance of a subclass of `int`, which no JSON
    call holds, as a range holds it and an `enum` does not, so the update reads as an expansion
    with no call shown."""

    class Counted(int):
        __slots__ = ()

    old = {"take": [[1, 0, {"items": {"enum": [1, 2]}}, 0]]}
    new = {"take": [[1, 0, {"items": {"type": "integer", "minimum": 1, "maximum": 1}}, 0]]}
    assert _update(old, new) == Update("take", "expansion")
    counted = {"items": Counted(1)}
    assert allowed(read_rules(new["take"])).is_valid(counted)
    assert not allowed(read_rules(old["take"])).is_valid(counted)


def test_an_update_narrowing_in_both_dialects_is_a_narrowing() -> None:
    # Each `$` ends its branch, so it is written with Python's meaning and the two inclusions
    # are decided.
    old = {"move": [[1, 0, {"place": "(kitchen|hall)$"}, 0]]}
    new = {"move": [[1, 0, {"place": "kitchen$"}, 0]]}
    assert _update(old, new) == Update("move", "narrowing")


def test_an_expansion_in_ecma_262_s_dialect_is_one_however_python_reads_the_patterns() -> None:
    old = {"t": [[1, 0, {"n": "a$"}, 0]]}
    new = {"t": [[1, 0, {"n": "\\d"}, 0]]}
    update = _update(old, new)
    assert (update.change, update.python, update.unread) == ("expansion", False, ())


def test_each_pattern_either_policy_holds_that_python_reads_apart_is_named() -> None:
    old = {"t": [[1, 0, {"n": "\\w+$"}, 0]]}
    new = {"t": [[1, 0, {"n": "\\d+$"}, 0]]}
    update = _update(old, new)
    assert update == Update("t", "undecided", unread=("^(?:\\w+$)", "^(?:\\d+$)"))
    assert describe(update) == (
        "t: undecided, Python's dialect reading ^(?:\\w+$), ^(?:\\d+$) apart"
    )


def test_a_rule_s_priority_holds_where_a_pattern_is_read_in_python_s_dialect() -> None:
    # The old policy forbids at priority 2 what its rule at 1 does not allow, so the two allow
    # the same calls, read either way.
    old = {"t": [[1, 0, {"c": "a$"}, 0], [2, 1, {}, 0]]}
    new = {"t": [[1, 0, {"c": "a$"}, 0]]}
    assert _update(old, new) == Update("t", "narrowing")


def test_a_line_feed_follows_a_drawn_string_and_no_other_value() -> None:
    # The one call the new policy allows and the old denies holds the string `1000\n`. `1000` is
    # an edge each restricted argument is tried with, a number left as it is, so no candidate
    # shows the call, and valgebra decides the expansion.
    old = {"t": [[1, 0, {"n": {"not": {"const": "1000\n"}}}, 0]]}
    new = {"t": [[1, 0, {}, 0]]}
    assert _update(old, new) == Update("t", "expansion")


def test_an_update_left_open_in_either_dialect_is_undecided() -> None:
    # The multiples leave both inclusions open; the pattern is read in each dialect apart.
    old = {"t": [[1, 0, {"n": {"type": "number", "multipleOf": 0.3}, "p": "a$"}, 0]]}
    new = {"t": [[1, 0, {"n": {"type": "number", "multipleOf": 0.9}, "p": "a$"}, 0]]}
    assert _update(old, new) == Update("t", "undecided")
