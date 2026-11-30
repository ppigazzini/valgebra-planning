from __future__ import annotations

import inspect
import sys
from typing import Any

import pytest

from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.privilege import (
    Update,
    allowed,
    as_policy,
    describe,
    read_privileges,
    read_rules,
    updates,
)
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
    assert describe(update) == "t: expansion"
    assert _changes(new, old) == {"t": "narrowing"}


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
    assert updates(old, new) == [Update("t", "expansion", ({"a": "qydtzi"},))]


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
    [("fkqidt", 't: expansion, allowing {"to": "fkqidt"}'), ("xbrieh", "t: expansion")],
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
