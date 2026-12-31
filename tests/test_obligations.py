"""A plan settles each obligation a path holds open before the path stops."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from rebinding import rebind

from valgebra_planning._search import _Ending, _ending, _Search
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.planner import Plan, plan
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import render
from valgebra_planning.verify import verify

AN_ID = {"type": "string", "pattern": "^obj_"}
HELD = {"type": "string", "pattern": "^held_"}
READS, AGAIN = {"readOnlyHint": True}, {"idempotentHint": True}
STATUSES = ("ok", "missed", "held")


def _record(properties: dict[str, Any], required: list[str] | None = None) -> dict[str, Any]:
    named = [*properties] if required is None else required
    return {"type": "object", "properties": properties, "required": named}


def _tool(
    name: str,
    given: dict[str, Any],
    returned: dict[str, Any],
    hints: dict[str, Any] | None = None,
    *,
    required: list[str] | None = None,
) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": _record(given),
            "outputSchema": _record(returned, required),
            "annotations": hints or {},
        }
    )


def _owing(by: str, settled: str, **read: Any) -> Policy:
    """Return the policy under which a call of ``by`` owes one of ``settled``."""
    return read_policy(
        {
            "name": f"a {by} is followed by a {settled}",
            "initial": "free",
            "bad": [],
            "pending": ["owing"],
            "transitions": [
                {"from": "free", "tool": by, "to": "owing", **read},
                {"from": "owing", "tool": settled, "to": "free"},
            ],
        }
    )


GRASP = _tool("grasp", {"object": AN_ID}, {"held": HELD})
RELEASE = _tool("release", {"object": AN_ID}, {"released": {"type": "boolean"}}, AGAIN)
LET_GO = _owing("grasp", "release")
GRASPING = read_task("grasp and let go", {"object": AN_ID}, HELD)


def _planned(tools: tuple[Contract, ...], task: Any, policy: Policy, **asked: Any) -> Plan:
    """Return the plan under ``policy``, each link of which the critic proves."""
    library = {tool.name: tool for tool in tools}
    planned = plan(library, task, policies=[policy], **asked)
    if planned.program is not None:
        read = {name: asked[name] for name in ("errors", "postconditions") if name in asked}
        checked = verify(planned.program, library, task, policies=[policy], **read)
        assert {link.verdict for link in checked.links} == {"proven"}
    return planned


def _written(planned: Plan) -> str:
    assert planned.program is not None, planned.reason
    return render(planned.program)


def test_a_path_a_call_failed_on_settles_what_the_call_may_owe_before_it_stops() -> None:
    planned = _planned((GRASP, RELEASE), GRASPING, LET_GO, errors=True)
    assert _written(planned) == (
        "try:\n    c1 = grasp(object=object)\nexcept ToolError:\n"
        "    c1 = retry(release(object=object))\n    stop(object)\n"
        "c2 = retry(release(object=object))\nreturn c1.held"
    )
    assert not planned.strong


def test_a_path_that_held_no_value_stops_on_what_the_settling_call_returned() -> None:
    grasp = _tool("grasp", {}, {"held": HELD})
    release = _tool("release", {}, {"released": {"type": "null"}}, AGAIN)
    planned = _planned((grasp, release), read_task("grasp", {}, HELD), LET_GO, errors=True)
    assert _written(planned) == (
        "try:\n    c1 = grasp()\nexcept ToolError:\n    c1 = retry(release())\n    stop(c1)\n"
        "c2 = retry(release())\nreturn c1.held"
    )


def test_a_reason_names_the_policy_no_call_settles_where_a_path_would_stop() -> None:
    """The release may fail for good, so past a failed grasp no path may end."""
    release = _tool("release", {"object": AN_ID}, {"released": {"type": "boolean"}})
    planned = _planned((GRASP, release), GRASPING, LET_GO, errors=True)
    assert planned.program is None
    assert planned.reason is not None
    assert planned.reason.endswith(
        "; policy a grasp is followed by a release holds owing where a path would stop, and no "
        "calls the search writes settle it"
    )
    assert "policy" not in (_planned((GRASP,), GRASPING, LET_GO, depth=0).reason or "")


def test_a_reason_names_each_state_a_policy_is_left_in_and_no_settled_one() -> None:
    tools = (GRASP, _tool("look", {"object": AN_ID}, {"held": HELD}))
    left = {
        "name": "a look or a grasp is noted",
        "initial": "free",
        "bad": [],
        "pending": ["looked", "grasped"],
        "transitions": [
            {"from": "free", "tool": "grasp", "to": "grasped"},
            {"from": "free", "tool": "look", "to": "looked"},
        ],
    }
    library = {tool.name: tool for tool in tools}
    rules = [_owing("throw", "catch"), read_policy(left)]
    planned = plan(library, GRASPING, policies=rules, errors=True)
    assert planned.reason is not None
    assert planned.reason.count("; policy ") == 1
    assert "; policy a look or a grasp is noted holds grasped or looked where" in planned.reason


def _status(*, member: str, **read: Any) -> tuple[tuple[Contract, ...], Any, Policy]:
    """Return a look answering one of two statuses, the goal one of them, and a note it owes."""
    look = _tool("look", {}, {"status": {"enum": ["ok", "missed"]}})
    note = _tool("note", {}, {"noted": {"type": "null"}}, AGAIN)
    return (look, note), read_task("look", {}, {"enum": [member]}), _owing("look", "note", **read)


def test_the_side_of_a_test_into_the_goal_settles_before_it_stops() -> None:
    tools, task, policy = _status(member="ok")
    assert _written(_planned(tools, task, policy)) == (
        "c1 = look()\nif c1.status in ('ok',):\n    c2 = note()\n    return c1.status\nelse:\n"
        "    c2 = note()\n    stop(c1.status)"
    )


def test_the_side_of_a_guard_that_owes_settles_and_the_other_stops() -> None:
    owes = {"result": _record({"status": {"enum": ["missed"]}})}
    tools, task, policy = _status(member="ok", **owes)
    assert _written(_planned(tools, task, policy)) == (
        "c1 = look()\nif c1.status in ('ok',):\n    return c1.status\nelse:\n    c2 = note()\n"
        "    stop(c1.status)"
    )


def test_the_side_lacking_a_key_settles_before_it_stops() -> None:
    look = _tool("look", {}, {"held": HELD}, required=[])
    note = _tool("note", {}, {"noted": {"type": "null"}}, AGAIN)
    planned = _planned((look, note), read_task("look", {}, HELD), _owing("look", "note"))
    assert _written(planned) == (
        'c1 = look()\nif "held" in c1:\n    c2 = note()\n    return c1.held\nelse:\n'
        "    c2 = note()\n    stop(c1)"
    )


def test_no_plan_tests_a_key_whose_absence_leaves_an_obligation_open() -> None:
    """A result with no object to grasp owes the grasp still, and a path may not stop there."""
    look = _tool("look", {}, {"at": AN_ID}, required=[])
    planned = _planned((look, GRASP), read_task("grasp", {}, HELD), _owing("look", "grasp"))
    assert planned.program is None
    assert planned.reason is not None
    assert "holds owing where a path would stop" in planned.reason
    seen = _tool("look", {}, {"at": AN_ID})
    planned = _planned((seen, GRASP), read_task("grasp", {}, HELD), _owing("look", "grasp"))
    assert _written(planned) == "c1 = look()\nc2 = grasp(object=c1.at)\nreturn c2.held"


def test_the_side_of_a_test_for_an_argument_settles_before_it_stops() -> None:
    text = {"type": "string"}
    look = _tool("look", {}, {"seen": {"type": "string", "pattern": "^obj_|^cup_"}})
    note = _tool("note", {}, {"noted": {"type": "null"}}, AGAIN)
    grasp = _tool("grasp", {"object": AN_ID}, {"held": HELD})
    planned = _planned(
        (look, note, grasp), read_task("grasp", {"said": text}, HELD), _owing("look", "note")
    )
    assert _written(planned) == (
        "if said in grasp.object:\n    c1 = grasp(object=said)\n    return c1.held\nelse:\n"
        "    c1 = look()\n    if c1.seen in grasp.object:\n"
        "        c2 = grasp(object=c1.seen)\n        c3 = note()\n        return c2.held\n"
        "    else:\n        c2 = note()\n        stop(c1.seen)"
    )


def _steps(name: str, initial: str, pending: list[str], *steps: tuple[Any, ...]) -> Policy:
    """Return a policy of ``steps``: a source, a tool, a target and what its result shows."""
    return read_policy(
        {
            "name": name,
            "initial": initial,
            "bad": ["bad"] if any(target == "bad" for _, _, target, *_ in steps) else [],
            "pending": pending,
            "transitions": [
                {"from": source, "tool": tool, "to": target}
                | ({"result": _record(shown[0])} if shown else {})
                for source, tool, target, *shown in steps
            ],
        }
    )


UNLOCK = _tool("unlock", {}, {"unlocked": {"type": "null"}}, AGAIN)
CLOSE = _tool("close", {}, {"closed": {"type": "null"}}, AGAIN)


def _missed(status: str) -> dict[str, Any]:
    return {"status": {"enum": [status]}}


LOOK = _tool("look", {}, {"status": {"enum": ["ok", "missed"]}})
#: A look that missed owes an unlock, then a close, and one that did not owes none and may make
#: none, so the two calls are made only past a test. No look is made past the first.
TWO_OWED = _steps(
    "a miss is closed",
    "free",
    ["owing", "open"],
    ("free", "look", "owing", _missed("missed")),
    ("free", "look", "seen", _missed("ok")),
    ("seen", "unlock", "bad"),
    ("owing", "look", "bad"),
    ("open", "look", "bad"),
    ("closed", "look", "bad"),
    ("owing", "unlock", "open"),
    ("open", "close", "closed"),
)
LOOKING = read_task("look", {}, {"enum": ["ok"]})


def test_the_calls_that_settle_two_obligations_are_counted_in_the_bound() -> None:
    """The look, the test of its status and the two calls that settle a miss are four steps."""
    tools = (LOOK, UNLOCK, CLOSE)
    planned = _planned(tools, LOOKING, TWO_OWED, depth=4)
    assert _written(planned) == (
        "c1 = look()\nif c1.status in ('missed',):\n    c2 = unlock()\n    c3 = close()\n"
        "    stop(c1.status)\nelse:\n    return c1.status"
    )
    short = _planned(tools, LOOKING, TWO_OWED, depth=3)
    assert short.program is None
    assert "within the bound of 3 calls and tests, which cut paths short" in (short.reason or "")
    assert short.reason is not None
    assert short.reason.endswith(
        "; policy a miss is closed holds owing where a path would stop, and no calls the search "
        "writes settle it"
    )
    # The states of both searches are counted, and a path cut toward an end is a path cut.
    assert (planned.expanded, planned.cut, short.expanded, short.cut) == (28, 0, 14, 6)


@pytest.mark.parametrize(
    ("shown", "depth", "counted"),
    [((), 2, (6, 2)), ((_missed("ok"),), 3, (16, 7))],
    ids=["no call ends a path", "a result may end one"],
)
def test_a_search_toward_an_end_tests_nothing_and_begins_where_a_call_may_reach_one(
    shown: tuple[Any, ...], depth: int, counted: tuple[int, int]
) -> None:
    """Every nudge leaves one owed, or one that answers ok leaves none. Toward an end, no state is
    expanded where no call reaches one, and no result is tested into the goal."""
    nudge = _tool("nudge", {}, {"status": {"enum": ["ok", "missed"]}}, AGAIN)
    ending = [("owing", "nudge", "free", *shown)] if shown else []
    policy = _steps("nudged", "owing", ["owing"], ("owing", "nudge", "owing"), *ending)
    planned = _planned((LOOK, nudge), LOOKING, policy, depth=depth, errors=True)
    assert planned.program is None
    assert (planned.expanded, planned.cut) == counted


def test_no_state_is_expanded_toward_an_end_a_key_it_may_lack_alone_feeds() -> None:
    """A release takes the object a look may show, and a path to an end tests no key for it."""
    look = _tool("look", {}, {"at": AN_ID}, READS, required=[])
    task = read_task("note", {"said": {"type": "string"}}, {"type": "string"})
    owed = _steps("p", "owing", ["owing"], ("owing", "release", "free"))
    planned = _planned((look, GRASP, RELEASE), task, owed, depth=3)
    assert planned.program is None
    assert (planned.expanded, planned.cut) == (24, 5)


def test_a_search_out_of_states_toward_an_end_says_so() -> None:
    """Whichever of the two searches spends the states it may expand, the reason counts them."""
    tools = (LOOK, UNLOCK, CLOSE)
    planned = [_planned(tools, LOOKING, TWO_OWED, depth=4, expand=most) for most in range(1, 40)]
    found = [each.program is not None for each in planned]
    assert found == sorted(found)
    assert found[-1]
    for most, each in enumerate(planned[: found.index(True)], start=1):
        assert each.reason is not None
        assert each.reason.startswith(
            f"no program found in the {most} states the search may expand"
        )


def test_a_search_toward_an_end_out_of_states_is_the_one_a_reason_counts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def few(search: _Search) -> _Ending:
        settler = _ending(search)
        settler.most = 1
        return settler

    rebind(monkeypatch, "_ending", few)
    planned = _planned((LOOK, UNLOCK, CLOSE), LOOKING, TWO_OWED, depth=4)
    assert planned.reason is not None
    assert planned.reason.startswith(
        "no program found in the 1 states the search may expand, spent seeking a weak program of "
        "at most 4 calls and tests a path"
    )


def test_a_path_two_calls_settle_that_held_no_value_stops_on_the_last_one_s_result() -> None:
    grasp = _tool("grasp", {}, {"held": HELD})
    policy = _steps(
        "a grasp is closed",
        "free",
        ["owing", "open"],
        ("free", "grasp", "owing"),
        ("owing", "unlock", "open"),
        ("open", "close", "free"),
    )
    tools = (grasp, UNLOCK, CLOSE)
    planned = _planned(tools, read_task("grasp", {}, HELD), policy, errors=True)
    assert _written(planned) == (
        "try:\n    c1 = grasp()\nexcept ToolError:\n    c1 = retry(unlock())\n"
        "    c2 = retry(close())\n    stop(c2)\nc2 = retry(unlock())\nc3 = retry(close())\n"
        "return c1.held"
    )


def test_the_side_of_a_guard_no_call_reaches_the_goal_from_settles_before_it_stops() -> None:
    """A cup dropped is wiped up and none is carried, so that side stops once it is wiped."""
    grasp = _tool("grasp", {}, {"status": {"enum": ["held", "dropped"]}})
    carry = _tool("carry", {}, {"held": HELD})
    wipe = _tool("wipe", {}, {"wiped": {"type": "null"}}, AGAIN)
    policy = _steps(
        "a cup dropped is wiped up",
        "free",
        ["spilt"],
        ("free", "carry", "bad"),
        ("free", "grasp", "held", _missed("held")),
        ("free", "grasp", "spilt", _missed("dropped")),
        ("spilt", "carry", "bad"),
        ("spilt", "grasp", "bad"),
        ("spilt", "wipe", "wiped"),
        ("wiped", "carry", "bad"),
        ("wiped", "grasp", "bad"),
    )
    planned = _planned((grasp, carry, wipe), read_task("carry", {}, HELD), policy)
    assert _written(planned) == (
        "c1 = grasp()\nif c1.status in ('held',):\n    c2 = carry()\n    return c2.held\nelse:\n"
        "    c2 = wipe()\n    stop(c1.status)"
    )


def test_the_side_of_a_test_an_ask_comes_before_settles_before_it_stops() -> None:
    """A robot holding a cup asks before it hands one over, or puts it down."""
    ask = _tool("ask", {}, {"asked": {"type": "null"}}, AGAIN)
    leave = _tool("leave", {}, {"left": {"type": "null"}}, AGAIN)
    policy = _steps(
        "a cup is handed over once asked, or left",
        "holding",
        ["holding", "asked"],
        ("holding", "grasp", "bad"),
        ("holding", "ask", "asked"),
        ("holding", "leave", "free"),
        ("asked", "grasp", "free"),
        ("asked", "leave", "bad"),
        ("asked", "ask", "bad"),
        ("free", "ask", "bad"),
        ("free", "grasp", "bad"),
    )
    task = read_task("hand over", {"said": {"type": "string"}}, HELD)
    planned = _planned((GRASP, ask, leave), task, policy)
    assert _written(planned) == (
        "if said in grasp.object:\n    c1 = ask()\n    c2 = grasp(object=said)\n"
        "    return c2.held\nelse:\n    c1 = leave()\n    stop(said)"
    )


def test_a_later_goal_s_path_settles_before_it_stops() -> None:
    """Past a grasp that failed the plan looks, toward the task's second goal, and lets go on each
    side."""
    look = _tool("look", {}, {"status": {"enum": ["ok", "missed"]}}, READS)
    task = read_task("grasp or look", {"object": AN_ID}, HELD, fallbacks=[{"enum": ["ok"]}])
    planned = _planned((GRASP, RELEASE, look), task, LET_GO, errors=True, depth=4)
    assert _written(planned) == (
        "try:\n    c1 = grasp(object=object)\nexcept ToolError:\n    c1 = retry(look())\n"
        "    if c1.status in ('ok',):\n        c2 = retry(release(object=object))\n"
        "        return c1.status\n    else:\n        c2 = retry(release(object=object))\n"
        "        stop(c1.status)\nc2 = retry(release(object=object))\nreturn c1.held"
    )
    # Both goals' searches ask one search for what settles a path, and its states are counted.
    assert planned.expanded == 48


def test_a_reason_names_each_policy_left_open_in_their_order() -> None:
    tools = {tool.name: tool for tool in (GRASP, _tool("look", {"object": AN_ID}, {"held": HELD}))}
    first, second = (
        _steps(name, "free", ["owing"], ("free", tool, "owing"))
        for name, tool in (("a look is noted", "look"), ("a grasp is noted", "grasp"))
    )
    planned = plan(tools, GRASPING, policies=[first, second], errors=True)
    assert planned.reason is not None
    left = "holds owing where a path would stop, and no calls the search writes settle it"
    assert planned.reason.endswith(
        f"; policy a look is noted {left}; policy a grasp is noted {left}"
    )


def test_what_a_settling_call_needs_is_read_before_the_call_that_owes_it() -> None:
    """The release takes a ticket only a look returns, which feeds no argument on the way to the
    goal: the plan looks first, and grasps nothing where the look shows no ticket."""
    ticket = {"type": "string", "pattern": "^tkt_"}
    look = _tool("look", {}, {"ticket": ticket}, READS, required=[])
    release = _tool("release", {"ticket": ticket}, {"released": {"type": "null"}}, AGAIN)
    planned = _planned((GRASP, look, release), GRASPING, LET_GO, errors=True)
    assert _written(planned) == (
        'c1 = retry(look())\nif "ticket" in c1:\n    try:\n        c2 = grasp(object=object)\n'
        "    except ToolError:\n        c2 = retry(release(ticket=c1.ticket))\n"
        "        stop(object)\n    c3 = retry(release(ticket=c1.ticket))\n    return c2.held\n"
        "else:\n    stop(c1)"
    )


def _drawn(data: st.DataObject) -> tuple[dict[str, Contract], Any, Policy, bool]:
    """Return a library in which `settle` settles every obligation the policy beside it opens.

    It may take a ticket, which a read of the library always returns.
    """
    some = st.lists(st.sampled_from(STATUSES), min_size=1, unique=True)
    tools = {}
    for name in data.draw(st.lists(st.sampled_from(["grasp", "look"]), min_size=1, unique=True)):
        fields: dict[str, Any] = {"status": {"enum": data.draw(some)}}
        fields |= {"id": AN_ID} if data.draw(st.booleans()) else {}
        given_ = {"id": AN_ID} if data.draw(st.booleans()) else {}
        hints = data.draw(st.sampled_from([{}, READS, AGAIN]))
        required = None if data.draw(st.booleans()) else ["status"][: data.draw(st.integers(0, 1))]
        tools[name] = _tool(name, given_, fields, hints, required=required)
    steps = data.draw(
        st.lists(
            st.builds(
                lambda source, target, tool, read: {
                    "from": source,
                    "to": target,
                    "tool": tool,
                    **({"result": _record({"status": {"enum": read}})} if read else {}),
                },
                st.sampled_from("ab"),
                st.sampled_from("ab"),
                st.sampled_from([*tools]),
                st.none() | some,
            ),
            max_size=3,
        )
    )
    owes = {"from": "a", "to": "b", "tool": data.draw(st.sampled_from([*tools]))}
    policy = read_policy(
        {
            "name": "rule",
            "initial": "a",
            "bad": [],
            "pending": ["b"],
            "transitions": [*steps, owes, {"from": "b", "to": "a", "tool": "settle"}],
        }
    )
    ticket = {"ticket": {"type": "string", "pattern": "^tkt_"}} if data.draw(st.booleans()) else {}
    tools["settle"] = _tool("settle", ticket, {"done": {"type": "null"}}, AGAIN)
    if ticket:
        tools["fetch"] = _tool("fetch", {}, ticket, READS)
    inputs = {"at": AN_ID} if data.draw(st.booleans()) else {}
    task = read_task("t", inputs, {"enum": data.draw(some)})
    return tools, task, policy, data.draw(st.booleans())


@settings(max_examples=200, deadline=None)
@given(data=st.data())
def test_no_obligation_one_tool_settles_everywhere_loses_a_plan(data: st.DataObject) -> None:
    tools, task, policy, errors = _drawn(data)
    depth = data.draw(st.integers(1, 2))
    if plan(tools, task, depth=depth, errors=errors).program is None:
        return
    # Each step of the plan may need a settling call beside it, each guard a test, and all of
    # them one ticket.
    planned = _planned((*tools.values(),), task, policy, errors=errors, depth=2 * depth + 3)
    assert planned.program is not None, planned.reason
