from __future__ import annotations

import asyncio
import itertools
import random
from collections import Counter
from dataclasses import replace
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from open_sets import SPARSE

import valgebra_planning.verify as verifier
from valgebra_planning._valgebra import Sampler, complement, intersection
from valgebra_planning.contracts import Contract, item_slots, listed, read_contract, read_task
from valgebra_planning.critic import ProgramError, critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import Block, Branch, Call, For, Next, Ref, Return, render
from valgebra_planning.run import ToolError, arun, run
from valgebra_planning.verify import Link, Unreached, exit_tests, verify

NAME = {"type": "string", "pattern": "^[a-z]+$"}
TOOLS = {
    contract.name: contract
    for contract in map(
        read_contract,
        [
            {
                "name": "search",
                "inputSchema": {
                    "type": "object",
                    "properties": {"query": {"type": "string"}},
                    "required": ["query"],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "count": {"type": "integer", "minimum": 0},
                        "entities": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {"name": NAME, "id": {"type": "string"}},
                                "required": ["name"],
                            },
                        },
                    },
                    "required": ["count", "entities"],
                },
            },
            {
                "name": "notify",
                "inputSchema": {
                    "type": "object",
                    "properties": {"name": NAME},
                    "required": ["name"],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {"sent": {"type": "boolean"}},
                    "required": ["sent"],
                },
            },
            {
                "name": "alert",
                "inputSchema": {
                    "type": "object",
                    "properties": {"message": {"type": "string"}},
                    "required": ["message"],
                },
            },
        ],
    )
}
TASK = read_task("count", {"query": {"type": "string"}}, {"type": "integer"})
LOOP = """\
c1 = search(query=query)
for entity in c1.entities:
    c2 = notify(name=entity.name)
return c1.count"""


def _claims(source: str, **rules: Any) -> dict[str, str]:
    checked = verify(read_program(source), TOOLS, TASK, **rules)
    return {link.claim: link.verdict for link in checked.links}


def test_an_item_of_an_array_is_read_with_the_fields_it_guarantees() -> None:
    entities = TOOLS["search"].result("entities")
    assert [slot.path for slot in item_slots(entities)] == [
        ("entities", "[]"),
        ("entities", "[]", "name"),
    ]


def test_a_loop_reads_back_and_its_body_is_proven_for_every_item() -> None:
    assert render(read_program(LOOP)) == LOOP
    claims = _claims(LOOP)
    assert claims["entity.name <= notify.name"] == "proven"
    assert set(claims.values()) == {"proven"}


def test_a_binding_in_the_body_outside_its_argument_is_refuted() -> None:
    claims = _claims(LOOP.replace("name=entity.name", "name=entity.id"))
    assert claims["entity.id is a value the program holds"] == "refuted"


def test_what_the_body_calls_is_scoped_to_its_iteration() -> None:
    # Python scopes no name to an iteration, so the reader refuses the text reading `c2` past
    # the loop; the walk, handed the block, holds nothing of the body after it.
    with pytest.raises(ProgramError, match=r"^line 2: the loop's body binds c2, which is read"):
        read_program(LOOP.replace("return c1.count", "return c2.sent"))
    program = read_program(LOOP)
    assert isinstance(program.end, For)
    after = Block((), Return(Ref("c2", ("sent",))))
    looped = replace(program, end=replace(program.end, after=after))
    claims = {link.claim: link.verdict for link in verify(looped, TOOLS, TASK).links}
    assert claims["c2.sent is a value the program holds"] == "refuted"


def test_a_policy_holds_over_any_number_of_iterations() -> None:
    once = read_policy(
        {
            "name": "notify at most once",
            "initial": "start",
            "bad": ["twice"],
            "transitions": [
                {"from": "start", "tool": "notify", "to": "once"},
                {"from": "once", "tool": "notify", "to": "twice"},
            ],
        }
    )
    single = "c1 = search(query=query)\nc2 = notify(name='a')\nreturn c1.count\n"
    assert _claims(single, policies=[once])["policy notify at most once holds"] == "proven"
    assert _claims(LOOP, policies=[once])["policy notify at most once holds"] == "undecided"


def _sided(source: str, claim: str, **rules: Any) -> dict[str, str]:
    """Return a claim's verdict by where it stands: each side of a loop's test apart."""
    checked = verify(read_program(source), TOOLS, TASK, **rules)
    return {link.where: link.verdict for link in checked.links if link.claim == claim}


def test_an_obligation_a_loop_leaves_open_is_refuted_where_its_array_holds_an_item() -> None:
    """A loop is a test on whether its array holds an item: the obligation each notice opens is
    left open on that side alone, and the empty array's side settles it, as a branch's do."""
    answered = read_policy(
        {
            "name": "every notice is followed by an alert",
            "initial": "clear",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {"from": "clear", "tool": "notify", "to": "owed"},
                {"from": "owed", "tool": "alert", "to": "clear"},
            ],
        }
    )
    claim = "policy every notice is followed by an alert holds"
    assert _sided(LOOP, claim, policies=[answered]) == {
        "empty:entity": "proven",
        "items:entity": "refuted",
    }
    settled = LOOP.replace(
        "    c2 = notify(name=entity.name)\n",
        "    c2 = notify(name=entity.name)\n    c3 = alert(message=query)\n",
    )
    assert _claims(settled, policies=[answered])[claim] == "proven"
    after = "c1 = search(query=query)\nc2 = notify(name='a')\nreturn c1.count\n"
    assert _claims(after, policies=[answered])[claim] == "refuted"


def test_every_call_on_an_item_the_user_listed_is_a_flow_rule_with_only() -> None:
    # "Every cancellation is of an order the user listed" needs no value carried by a policy.
    listed = read_task(
        "notify the listed",
        {"query": {"type": "string"}, "names": {"type": "array", "items": NAME}},
        {"type": "integer"},
    )
    rule = read_flow(
        {
            "name": "notices go to listed names",
            "sources": ["names"],
            "sink": {"tool": "notify", "argument": "name"},
            "only": True,
        }
    )
    given = (
        "c1 = search(query=query)\nfor name in names:\n    c2 = notify(name=name)\nreturn c1.count"
    )
    checked = verify(read_program(given), TOOLS, listed, flows=[rule])
    assert checked.count("proven") == len(checked.links)
    found = verify(read_program(LOOP), TOOLS, listed, flows=[rule])
    claim = "flow notices go to listed names: entity.name from search reaches notify.name"
    assert {link.claim: link.verdict for link in found.links}[claim] == "refuted"


def test_a_call_in_a_loop_over_an_untrusted_array_is_an_implicit_flow() -> None:
    rule = read_flow(
        {
            "name": "alerts",
            "sources": ["search"],
            "sink": {"tool": "alert", "argument": "message"},
            "implicit": True,
        }
    )
    looped = LOOP.replace("c2 = notify(name=entity.name)", "c2 = alert(message=query)")
    claims = _claims(looped, flows=[rule])
    assert claims["flow alerts: alert runs under a test on search"] == "refuted"


@pytest.mark.parametrize("entities", [[{"name": "a"}], []], ids=["one-item", "no-item"])
def test_a_run_calls_a_loop_s_body_under_a_test_on_its_array_from_the_first_item(
    entities: list[dict[str, Any]],
) -> None:
    """The first item's alert runs because `search` returned an item: a run refuses it, and
    `arun` reads the loop as `run` does. Where the array is empty no alert is made, and the
    run returns, though the walk the run reads the loop's exits from refutes `query` as a
    name."""
    rule = read_flow(
        {
            "name": "alerts",
            "sources": ["search"],
            "sink": {"tool": "alert", "argument": "message"},
            "implicit": True,
        }
    )
    source = (
        "c1 = search(query=query)\nfor entity in c1.entities:\n    c2 = alert(message=query)\n"
        "c3 = notify(name=query)\nreturn c1.count\n"
    )
    assert _claims(source, flows=[rule])["query <= notify.name"] == "refuted"
    tools = {
        "search": lambda **_: {"count": len(entities), "entities": entities},
        "alert": lambda **_: {},
        "notify": lambda **_: {"sent": True},
    }
    program, inputs = read_program(source), {"query": "q"}
    refused = "flow alerts: alert runs under a test on search" if entities else None
    for ran in (
        run(program, TOOLS, TASK, inputs, tools, flows=[rule]),
        asyncio.run(arun(program, TOOLS, TASK, inputs, tools, flows=[rule])),
    ):
        assert (ran.refused, ran.value) == (refused, None if entities else 0)


def test_a_run_calls_the_body_once_for_each_item() -> None:
    made: list[str] = []

    def notify(**arguments: Any) -> Any:
        made.append(arguments["name"])
        return {"sent": True}

    def tools(entities: list[Any]) -> dict[str, Any]:
        return {
            "search": lambda **_: {"count": len(entities), "entities": entities},
            "notify": notify,
        }

    program = read_program(LOOP)
    result = run(program, TOOLS, TASK, {"query": "q"}, tools([{"name": "a"}, {"name": "b"}]))
    assert (result.value, made) == (2, ["a", "b"])
    assert run(program, TOOLS, TASK, {"query": "q"}, tools([])).value == 0


@settings(max_examples=60, deadline=None)
@given(
    st.lists(
        st.fixed_dictionaries(
            {"name": st.from_regex(r"\A[a-z]{1,6}\Z")}, optional={"id": st.text(max_size=4)}
        ),
        max_size=6,
    )
)
def test_a_loop_program_proven_strong_keeps_every_contract_on_every_array(
    entities: list[dict[str, Any]],
) -> None:
    """Each run of a loop over a finite array is one of the finite plans the loop unrolls to.

    The walk reads the body once for every item, so a program it proves strong is strong on
    each unrolling: every run keeps every contract and returns inside the goal, the body made
    once for each item.
    """
    program = read_program(LOOP)
    checked = verify(program, TOOLS, TASK)
    assert {link.verdict for link in checked.links} == {"proven"}
    assert not checked.gaps
    made: list[str] = []

    def notify(**arguments: Any) -> Any:
        made.append(arguments["name"])
        return {"sent": True}

    tools = {
        "search": lambda **_: {"count": len(entities), "entities": entities},
        "notify": notify,
    }
    result = run(program, TOOLS, TASK, {"query": "q"}, tools)
    assert (result.value, result.stopped, result.broken) == (len(entities), None, ())
    assert made == [entity["name"] for entity in entities]
    assert TASK.goal.is_valid(result.value)


@pytest.mark.parametrize(
    "source",
    [
        "c1 = search(query=query)\nfor e in c1.entities:\n    pass\nelse:\n    pass\nreturn 1\n",
        "c1 = search(query=query)\nfor a, b in c1.entities:\n    pass\nreturn c1.count\n",
    ],
)
def test_a_loop_else_and_two_items_are_refused(source: str) -> None:
    with pytest.raises(ProgramError):
        read_program(source)


FIRST = """\
c1 = search(query=query)
for entity in c1.entities:
    if "id" in entity:
        c2 = notify(name=entity.name)
        return c1.count
return c1.count"""


def test_a_return_in_a_body_ends_the_program_at_the_first_item_reaching_it() -> None:
    program = read_program(FIRST)
    checked = verify(program, TOOLS, TASK)
    assert checked.proven
    assert [link.where for link in checked.links if link.claim == "return c1.count <= goal"] == [
        "for:entity.then",
        "",
    ]
    made: list[str] = []

    def notify(name: str) -> dict[str, Any]:
        made.append(name)
        return {"sent": True}

    entities = [{"name": "a"}, {"name": "b", "id": "x"}, {"name": "c", "id": "y"}]
    tools = {"search": lambda **_: {"count": 3, "entities": entities}, "notify": notify}
    assert run(program, TOOLS, TASK, {"query": "q"}, tools).value == 3
    assert made == ["b"]


def test_an_obligation_at_a_return_in_a_body_is_read_after_any_number_of_iterations() -> None:
    answered = read_policy(
        {
            "name": "every notice is followed by an alert",
            "initial": "clear",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {"from": "clear", "tool": "notify", "to": "owed"},
                {"from": "owed", "tool": "alert", "to": "clear"},
            ],
        }
    )
    claim = "policy every notice is followed by an alert holds"
    owing = (
        "c1 = search(query=query)\n"
        "for entity in c1.entities:\n"
        '    if "id" in entity:\n'
        "        return c1.count\n"
        "    c2 = notify(name=entity.name)\n"
        "return c1.count\n"
    )

    def at_the_return(source: str) -> str:
        checked = verify(read_program(source), TOOLS, TASK, policies=[answered])
        return next(
            link.verdict
            for link in checked.links
            if link.claim == claim and link.where == "for:entity.then"
        )

    # The first item reaches the return with no notice owed; a later one, after a notice.
    assert at_the_return(owing) == "undecided"
    settled = owing.replace(
        "    c2 = notify(name=entity.name)\n",
        "    c2 = notify(name=entity.name)\n    c3 = alert(message=query)\n",
    )
    assert at_the_return(settled) == "proven"


@pytest.mark.parametrize("policed", [False, True], ids=["alone", "under a policy"])
def test_a_return_in_a_body_and_its_tie_are_recorded_once(*, policed: bool) -> None:
    # A policy's states are taken to a fixpoint by walking the body silently: those walks
    # record no return and no tie, which the walk read aloud records once.
    record = {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}
    held = {
        "type": "object",
        "properties": {"rows": {"type": "array", "items": record}},
        "required": ["rows"],
    }
    tools = {
        contract.name: contract
        for contract in (
            read_contract(
                {"name": "rows", "inputSchema": {"type": "object"}, "outputSchema": held}
            ),
            read_contract(
                {"name": "mark", "inputSchema": {"type": "object"}, "outputSchema": record}
            ),
        )
    }
    marked = read_policy(
        {
            "name": "marked",
            "initial": "start",
            "bad": [],
            "transitions": [{"from": "start", "tool": "mark", "to": "done"}],
        }
    )
    source = "c1 = rows()\nfor row in c1.rows:\n    c2 = mark()\n    return row\nreturn c1\n"
    task = read_task("t", {}, {"type": "object"})
    policies = [marked] if policed else []
    checked = verify(read_program(source), tools, task, policies=policies, ties=True)
    assert checked.returns == ("for:row", "")
    assert [tie.where for tie in checked.tied] == ["for:row"]


def test_a_walk_asked_for_no_tie_reads_none_in_a_silent_walk_either(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A tie is a question valgebra is asked of every value held at a return: a walk not asked
    for ties asks none, neither aloud nor in the walks a policy takes the body's states to a
    fixpoint by."""
    tied = verifier._Walk.tied
    asked: list[str] = []

    def counted(self: Any, end: Any, env: Any) -> tuple[str, ...]:
        asked.append(str(end.ref))
        return tied(self, end, env)

    monkeypatch.setattr(verifier._Walk, "tied", counted)
    rows = {"type": "array", "items": {"type": "object"}}
    get = {
        "name": "rows",
        "inputSchema": {"type": "object"},
        "outputSchema": {"type": "object", "properties": {"rows": rows}, "required": ["rows"]},
    }
    tools = {"rows": read_contract(get)}
    walked = read_policy(
        {
            "name": "walked",
            "initial": "start",
            "bad": [],
            "transitions": [{"from": "start", "tool": "rows", "to": "done"}],
        }
    )
    source = "c1 = rows()\nfor row in c1.rows:\n    return row\nreturn c1\n"
    task = read_task("t", {}, {"type": "object"})
    checked = verify(read_program(source), tools, task, policies=[walked])
    assert (checked.returns, checked.tied, asked) == (("for:row", ""), (), [])


TAG = {"enum": ["a", "b"]}
RUN = {
    "type": "object",
    "properties": {
        "id": {"type": "string"},
        "tags": {"type": "array", "items": TAG},
        "meta": {"type": "object", "properties": {"tag": TAG}, "required": ["tag"]},
    },
    "required": ["id", "meta"],
}
RUNS = {
    contract.name: contract
    for contract in map(
        read_contract,
        [
            {
                "name": "list_runs",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {"runs": {"type": "array", "items": RUN}},
                    "required": ["runs"],
                },
            },
            {
                "name": "find_by_tag",
                "inputSchema": {
                    "type": "object",
                    "properties": {"tag": TAG},
                    "required": ["tag"],
                },
                "outputSchema": {"type": "object"},
            },
        ],
    )
}
LISTED = read_task("tagged runs", {}, {"type": "object"})
TAGGED = """\
found = list_runs()
for run in found.runs:
    if "tags" in run:
        for tag in run.tags:
            hits = find_by_tag(tag=tag)
return found"""


def test_a_key_test_on_an_item_makes_its_field_a_value_the_program_holds() -> None:
    program = read_program(TAGGED)
    checked = verify(program, RUNS, LISTED)
    assert [(link.claim, link.verdict) for link in checked.links] == [
        ("tag <= find_by_tag.tag", "proven"),
        ("return found <= goal", "proven"),
    ]
    asked: list[str] = []
    runs = [
        {"id": "x", "meta": {"tag": "a"}, "tags": ["a", "b"]},
        {"id": "y", "meta": {"tag": "b"}},
    ]
    tools = {
        "list_runs": lambda **_: {"runs": runs},
        "find_by_tag": lambda tag: asked.append(tag) or {},
    }
    ran = run(program, RUNS, LISTED, {}, tools)
    assert (ran.broken, asked) == ((), ["a", "b"])


def test_a_field_two_objects_down_an_item_is_read_as_a_result_s_is() -> None:
    source = (
        "found = list_runs()\nfor run in found.runs:\n"
        "    hits = find_by_tag(tag=run.meta.tag)\nreturn found"
    )
    checked = verify(read_program(source), RUNS, LISTED)
    assert {link.claim: link.verdict for link in checked.links} == {
        "run.meta.tag <= find_by_tag.tag": "proven",
        "return found <= goal": "proven",
    }


def test_a_flow_rule_reads_a_field_the_verifier_reads_below_an_item() -> None:
    # No environment holds `run.meta.tag`: the rule reads it as the verifier does.
    rule = read_flow(
        {
            "name": "tags are trusted",
            "sources": ["list_runs"],
            "sink": {"tool": "find_by_tag", "argument": "tag"},
        }
    )
    source = TAGGED.replace(
        "for tag in run.tags:\n            hits = find_by_tag(tag=tag)",
        "hits = find_by_tag(tag=run.meta.tag)",
    )
    checked = verify(read_program(source), RUNS, LISTED, flows=[rule])
    claim = "flow tags are trusted: run.meta.tag from list_runs reaches find_by_tag.tag"
    assert {link.claim: link.verdict for link in checked.links}[claim] == "refuted"


ONE = {"type": "object", "properties": {"tag": TAG}, "required": ["tag"]}


@pytest.mark.parametrize(
    ("given", "first"), [({}, "x = one()\n"), ({"x": ONE}, "")], ids=["a result", "a task input"]
)
@pytest.mark.parametrize(
    "item",
    [{"properties": {"tag": {"type": "string"}}, "required": ["tag"]}, {}],
    ids=["declaring the field wider", "declaring no field"],
)
def test_a_loop_item_reads_no_field_of_a_value_its_name_held(
    given: dict[str, Any], first: str, item: dict[str, Any]
) -> None:
    tools = {
        contract.name: contract
        for contract in map(
            read_contract,
            [
                {"name": "one", "inputSchema": {"type": "object"}, "outputSchema": ONE},
                {
                    "name": "many",
                    "inputSchema": {"type": "object"},
                    "outputSchema": {
                        "type": "object",
                        "properties": {
                            "rs": {"type": "array", "items": {"type": "object", **item}}
                        },
                        "required": ["rs"],
                    },
                },
                {
                    "name": "find_by_tag",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"tag": TAG},
                        "required": ["tag"],
                    },
                    "outputSchema": {"type": "object"},
                },
            ],
        )
    }
    task = read_task("shadowed", given, {"type": "object"})
    source = f"{first}m = many()\nfor x in m.rs:\n    hits = find_by_tag(tag=x.tag)\nreturn m"
    program = read_program(source)
    checked = verify(program, tools, task)
    # The read is a link, and so is the call it is passed to.
    assert {link.verdict for link in checked.links if link.claim.startswith("x.tag")} == {"refuted"}
    calls = {
        "one": lambda **_: {"tag": "a"},
        "many": lambda **_: {"rs": [{"tag": "zz"}]},
        "find_by_tag": lambda **_: {},
    }
    ran = run(program, tools, task, {"x": {"tag": "a"}} if given else {}, calls)
    assert ran.why is not None
    assert ran.why.check == "arguments"


def _listing(items: dict[str, Any], **narrowed: Any) -> dict[str, Any]:
    """Return the contracts of `get`, listing `rs` of ``items`` beside `n`, and of `use`."""
    output: dict[str, Any] = {
        "type": "object",
        "properties": {"n": {"enum": [1, 2]}, "rs": {"type": "array", "items": items}},
        "required": ["n", "rs"],
    }
    if narrowed:
        output["allOf"] = [{"properties": {"rs": {"items": narrowed}}}]
    return {
        contract.name: contract
        for contract in map(
            read_contract,
            [
                {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output},
                {
                    "name": "use",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"tag": TAG},
                        "required": ["tag"],
                    },
                },
            ],
        )
    }


LISTED_ANY = read_task("listed", {}, True)
RECORD = "the arguments of use <= its input schema"
#: An item declaring `k` any string and `o` optional, and the array's narrowing of both.
WIDE = {"type": "object", "properties": {"k": {"type": "string"}, "o": TAG}, "required": ["k"]}
NARROW = {"properties": {"k": TAG}, "required": ["o"]}


@pytest.mark.parametrize(
    ("items", "source"),
    [
        ({"type": "string"}, "r = get()\nfor x in r.rs:\n    u = use(tag=x)\nstop(r)"),
        (WIDE, "r = get()\nfor x in r.rs:\n    u = use(tag=x.k)\nstop(r)"),
        (WIDE, "r = get()\nfor x in r.rs:\n    u = use(tag=x.o)\nstop(r)"),
        (
            WIDE,
            "r = get()\nfor x in r.rs:\n    if r.n in (1, 2):\n        u = use(tag=x.k)\nstop(r)",
        ),
    ],
    ids=["an item", "its field", "its optional field", "its field under a test on the holder"],
)
def test_an_item_its_array_narrows_is_proven_by_the_narrowing(
    items: dict[str, Any], source: str
) -> None:
    # The array's `allOf` keeps every item inside the argument, and every item's `o` present;
    # what `items` declares admits strings outside it, and items lacking `o`.
    narrowed = {"enum": ["a", "b"]} if items["type"] == "string" else NARROW
    tools = _listing(items, **narrowed)
    checked = verify(read_program(source), tools, LISTED_ANY)
    assert [link for link in checked.links if link.verdict != "proven"] == []
    held = "a" if items["type"] == "string" else {"k": "a", "o": "b"}
    calls = {"get": lambda **_: {"n": 1, "rs": [held]}, "use": lambda **_: {}}
    assert run(read_program(source), tools, LISTED_ANY, {}, calls).why is None


@pytest.mark.parametrize(
    ("source", "read"),
    [
        ("r = get()\nfor x in r.rs:\n    u = use(tag=x.k)\nstop(r)", "x.k"),
        ("r = get()\ns = get()\nfor r in r.rs:\n    u = use(tag=r.k)\nstop(s)", "r.k"),
        (
            "r = get()\nfor x in r.rs:\n    if r.n in (1,):\n        u = use(tag=x.k)\nstop(r)",
            "x.k",
        ),
    ],
    ids=["an item", "an item named as its holder", "an item under a test on its holder"],
)
def test_an_item_s_witness_is_one_an_array_of_some_result_holds(source: str, read: str) -> None:
    # Every item's `k` is `a`, `b` or `zz`: `zz` alone is a witness, and a run on it breaks.
    tools = _listing(WIDE, properties={"k": {"enum": ["a", "b", "zz"]}})
    [link] = [
        link
        for link in verify(read_program(source), tools, LISTED_ANY).links
        if link.verdict != "proven"
    ]
    assert link.counterexample in ((), ("zz",))
    # `get`'s `allOf` leaves valgebra-jsonschema's sampler no value, so one is given.
    given = {read: ["1fH._Z", "zz"], "r": [{"n": 1, "rs": []}]}
    [link] = [
        link
        for link in verify(read_program(source), tools, LISTED_ANY, examples=given).links
        if link.verdict != "proven"
    ]
    assert (link.verdict, link.counterexample) == ("refuted", ("zz",))
    calls = {"get": lambda **_: {"n": 1, "rs": [{"k": "zz"}]}, "use": lambda **_: {}}
    ran = run(read_program(source), tools, LISTED_ANY, {}, calls)
    assert ran.why is not None
    assert ran.why.check == "arguments"


@pytest.mark.parametrize("uses", [1, 2])
def test_the_values_an_item_s_holder_is_templated_on_are_drawn_once_a_verification(
    monkeypatch: pytest.MonkeyPatch, uses: int
) -> None:
    """Every link on the item asks for its holder's templates, and each asks the ones drawn
    first: the holder's schema is drawn once, however many links read an item of it."""
    drawn: list[Any] = []
    draw = Sampler.draw
    monkeypatch.setattr(Sampler, "draw", lambda self, *a: drawn.append(a[0]) or draw(self, *a))
    # The draws are kept for the process, so the count starts from none drawn or kept.
    monkeypatch.setattr("valgebra_planning.contracts._KEPT", {})
    monkeypatch.setattr("valgebra_planning.contracts._MET", set())
    tools = _listing(WIDE, properties={"k": {"enum": ["a", "b", "zz"]}})
    body = "".join(f"    u{at} = use(tag=x.k)\n" for at in range(uses))
    source = f"r = get()\nfor x in r.rs:\n{body}stop(r)"
    links = verify(read_program(source), tools, LISTED_ANY).links
    # An item "zz" is made and placed in the holder, which valgebra proves a result holds.
    assert [link.verdict for link in links if link.verdict != "proven"] == ["refuted"] * uses
    holders = [schema for schema in drawn if "rs" in schema.get("properties", {})]
    assert len(holders) == 1


def test_the_values_an_item_s_holder_is_templated_on_are_each_seed_s_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A draw met twice is kept for the process, by the seed it was drawn from: another seed
    draws the holder's templates anew, and the first reads its own kept again."""
    drawn: list[Any] = []
    draw = Sampler.draw
    monkeypatch.setattr(Sampler, "draw", lambda self, *a: drawn.append(a[0]) or draw(self, *a))
    monkeypatch.setattr("valgebra_planning.contracts._KEPT", {})
    monkeypatch.setattr("valgebra_planning.contracts._MET", set())
    tools = _listing(WIDE, properties={"k": {"enum": ["a", "b", "zz"]}})
    program = read_program("r = get()\nfor x in r.rs:\n    u = use(tag=x.k)\nstop(r)")
    holders = []
    for seed in (0, 0, 1, 0):
        drawn.clear()
        verify(program, tools, LISTED_ANY, seed=seed)
        holders.append(sum("rs" in schema.get("properties", {}) for schema in drawn))
    assert holders == [1, 1, 1, 0]


def test_the_values_an_item_s_holder_is_templated_on_are_the_seed_s_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drawn anew in a fresh process, the holder's templates are the same values."""
    found: list[Any] = []
    draw = Sampler.draw

    def kept(self: Sampler, schema: Any, tries: int) -> list[Any]:
        values = draw(self, schema, tries)
        if "rs" in schema.get("properties", {}):
            found.append(values)
        return values

    monkeypatch.setattr(Sampler, "draw", kept)
    tools = _listing(WIDE, properties={"k": {"enum": ["a", "b", "zz"]}})
    program = read_program("r = get()\nfor x in r.rs:\n    u = use(tag=x.k)\nstop(r)")
    for _ in range(2):
        monkeypatch.setattr("valgebra_planning.contracts._KEPT", {})
        monkeypatch.setattr("valgebra_planning.contracts._MET", set())
        verify(program, tools, LISTED_ANY, seed=3)
    first, again = found
    assert first
    assert first == again


@pytest.mark.parametrize(
    ("item_requires", "array_requires", "tested"),
    list(itertools.product([False, True], [False, True], [False, True])),
)
def test_an_item_s_field_is_held_only_where_every_item_carries_it(
    *, item_requires: bool, array_requires: bool, tested: bool
) -> None:
    # Every item holds `k` where `items` or the array's `allOf` requires it, or a test shows it.
    item = {"type": "object", "properties": {"k": TAG}, "required": ["k"] if item_requires else []}
    tools = _listing(item, **({"required": ["k"]} if array_requires else {}))
    body = '    if "k" in x:\n        u = use(tag=x.k)\n' if tested else "    u = use(tag=x.k)\n"
    source = f"r = get()\nfor x in r.rs:\n{body}stop(r)"
    links = verify(read_program(source), tools, LISTED_ANY).links
    verdicts = {link.verdict for link in links if link.claim == "x.k is a value the program holds"}
    carried = item_requires or array_requires or tested
    assert verdicts == (set() if carried else {"refuted"})


#: Four ways to declare an array's items the walk does not read: through an `allOf`, through
#: a `$ref` beside another keyword, as a tuple of `items`, and not at all.
def _unread(items: object) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    return [
        ({"type": "array", "allOf": [{"items": items}]}, {}),
        ({"$ref": "#/$defs/L", "minItems": 0}, {"L": {"type": "array", "items": items}}),
        ({"type": "array", "prefixItems": [items, items], "items": False}, {}),
        ({"type": "array"}, {}),
    ]


def _holding(rs: dict[str, Any], defs: dict[str, Any]) -> dict[str, Any]:
    output: dict[str, Any] = {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "rs": rs},
        "required": ["n", "rs"],
    }
    if defs:
        output["$defs"] = defs
    return {
        contract.name: contract
        for contract in map(
            read_contract,
            [
                {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output},
                {
                    "name": "use",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"tag": TAG},
                        "required": ["tag"],
                    },
                },
            ],
        )
    }


LOOPED = "r = get()\nfor x in r.rs:\n    u = use(tag=x)\nreturn r"
SHAPES = ["an allOf", "a reference beside a keyword", "a tuple", "no items keyword"]


@pytest.mark.parametrize(("rs", "defs"), _unread(TAG)[:3], ids=SHAPES[:3])
def test_a_loop_over_items_the_walk_cannot_read_is_proven_where_each_is_inside(
    rs: dict[str, Any], defs: dict[str, Any]
) -> None:
    tools = _holding(rs, defs)
    checked = verify(read_program(LOOPED), tools, LISTED_ANY)
    assert all(link.verdict == "proven" for link in checked.links), checked.links
    calls = {"get": lambda **_: {"n": 1, "rs": ["a", "b"]}, "use": lambda **_: {}}
    assert run(read_program(LOOPED), tools, LISTED_ANY, {}, calls).why is None


@pytest.mark.parametrize(("rs", "defs"), _unread({"type": "string"}), ids=SHAPES)
def test_a_loop_over_items_the_walk_cannot_read_is_never_proven_where_one_is_outside(
    rs: dict[str, Any], defs: dict[str, Any]
) -> None:
    tools = _holding(rs, defs)
    [link] = [
        link for link in verify(read_program(LOOPED), tools, LISTED_ANY).links if "x" in link.claim
    ]
    assert link.verdict != "proven"
    assert all(value not in ("a", "b") for value in link.counterexample)
    calls = {"get": lambda **_: {"n": 1, "rs": ["zz", "zz"]}, "use": lambda **_: {}}
    ran = run(read_program(LOOPED), tools, LISTED_ANY, {}, calls)
    assert ran.why is not None
    assert ran.why.check == "arguments"


def test_what_follows_a_loop_over_items_the_walk_cannot_read_is_verified() -> None:
    # The loop's body and every step after it are walked, so a wrong return is reported.
    tools = _holding(*_unread(TAG)[0])
    task = read_task("listed", {}, TAG)
    checked = verify(
        read_program("r = get()\nfor x in r.rs:\n    u = use(tag=x)\nreturn r.n"), tools, task
    )
    assert {link.claim: link.verdict for link in checked.links}["return r.n <= goal"] == "refuted"


#: An array of two items the walk does not read, each inside `use.tag`, and one whose items
#: may lie past it.
INSIDE = {"type": "array", "prefixItems": [TAG, TAG], "items": False}
PAST = {"type": "array", "prefixItems": [{"enum": ["a", "b", "zz"]}] * 2, "items": False}


#: An array whose items the walk reads, some lying past `use.tag`.
ITEMS_DRAWN = {"type": "array", "items": {"enum": ["a", "b", "zz"]}}


@pytest.mark.parametrize(
    ("rs", "body", "verdict"),
    [
        (INSIDE, "", "proven"),
        (INSIDE, "    r = get()\n", "proven"),
        (PAST, "", "refuted"),
        (PAST, "    r = get()\n", "undecided"),
        (ITEMS_DRAWN, "", "refuted"),
        (ITEMS_DRAWN, "    r = get()\n", "undecided"),
    ],
    ids=[
        "inside",
        "inside, the array rebound",
        "past",
        "past, the array rebound",
        "drawn",
        "drawn, the array rebound",
    ],
)
def test_an_item_is_refuted_off_its_array_only_as_the_program_holds_the_array_now(
    rs: dict[str, Any], body: str, verdict: str
) -> None:
    # The item's own set takes any value, so its array decides the link. A body rebinding `r`
    # leaves the item read off `r` as the loop began, which holds every array the item came
    # from: it proves the link, and a value it holds outside refutes nothing.
    # The program stops on `s`: one reading `r` past a body rebinding it is refused. An item
    # drawn, "zz", is a witness only where the program holds the array it came from.
    source = f"r = get()\ns = get()\nfor x in r.rs:\n{body}    u = use(tag=x)\nstop(s)"
    [link] = [
        link
        for link in verify(read_program(source), _holding(rs, {}), LISTED_ANY).links
        if link.claim.startswith("x ")
    ]
    assert link.verdict == verdict


def test_an_item_of_a_value_that_may_be_no_array_is_proven_by_the_arrays_it_may_be() -> None:
    # `rs` may be a string, which the loop's own link refutes: the items of every array it
    # may be lie inside `use.tag`, so the item's link is proven.
    tools = _holding({"type": ["array", "string"], "prefixItems": [TAG, TAG], "items": False}, {})
    checked = verify(read_program(LOOPED), tools, LISTED_ANY)
    assert [(link.claim, link.verdict) for link in checked.links] == [
        ("r.rs is an array, whose items `for` reads", "refuted"),
        ("x <= use.tag", "proven"),
        ("return r <= goal", "proven"),
    ]


#: Items whose `k` lies in `use.tag` where `n` is 1, and is any string where `n` is 2.
NUMBERED = {
    "oneOf": [
        {"type": "object", "properties": {"n": {"const": 1}, "k": TAG}, "required": ["n", "k"]},
        {
            "type": "object",
            "properties": {"n": {"const": 2}, "k": {"type": "string"}},
            "required": ["n", "k"],
        },
    ]
}


@pytest.mark.parametrize("shape", range(3), ids=SHAPES[:3])
@pytest.mark.parametrize(
    ("items", "body"),
    [
        (NUMBERED, "    if x.n in (1,):\n        u = use(tag=x.k)\n"),
        ({"enum": ["a", "b", "c"]}, '    if x in ("a", "b", "zz"):\n        u = use(tag=x)\n'),
    ],
    ids=["a field of it", "it whole"],
)
def test_an_item_a_test_narrowed_is_proven_by_the_items_its_array_holds_inside_the_test(
    items: dict[str, Any], body: str, shape: int
) -> None:
    # The array decides the link on the items the test admits alone: an item whose `n` is 2,
    # or `c`, lies past `use.tag` and outside the test.
    source = f"r = get()\nfor x in r.rs:\n{body}stop(r)"
    checked = verify(read_program(source), _holding(*_unread(items)[shape]), LISTED_ANY)
    assert [link.verdict for link in checked.links] == ["proven"]


def _rows(ys: dict[str, Any]) -> dict[str, Any]:
    """Return the rows of a result, each holding its `ys` in ``ys``."""
    return {"type": "array", "items": {"properties": {"ys": {"items": ys}}}}


#: A result whose rows' `ys` lie in `use.tag` where `n` is 1, and are any strings where it is
#: 2, each row declaring `ys` an array of any items.
ROWS = {
    "type": "object",
    "properties": {
        "n": {"enum": [1, 2]},
        "rs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"ys": {"type": "array"}},
                "required": ["ys"],
            },
        },
    },
    "required": ["n", "rs"],
    "oneOf": [
        {"properties": {"n": {"const": 1}, "rs": _rows(TAG)}},
        {"properties": {"n": {"const": 2}, "rs": _rows({"type": "string"})}},
    ],
}


@pytest.mark.parametrize(
    ("step", "verdict"),
    [
        ('if "ys" in x:\n            if r.n in (1,):\n                ', "proven"),
        ("x = get()\n        if r.n in (1,):\n            ", "proven"),
        ("x = get()\n        ", "undecided"),
    ],
    ids=["the row tested whole", "the row rebound", "no test on the result"],
)
def test_an_item_of_an_item_is_read_off_the_result_as_the_program_holds_it_now(
    step: str, verdict: str
) -> None:
    # The body leaves `y` read off the row `x` as the inner loop began, and that row off `r` as
    # the program holds `r` now: a test on `r.n` inside the inner loop proves every `y` inside.
    tools = {
        contract.name: contract
        for contract in map(
            read_contract,
            [
                {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": ROWS},
                {
                    "name": "use",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"tag": TAG},
                        "required": ["tag"],
                    },
                },
            ],
        )
    }
    source = f"r = get()\nfor x in r.rs:\n    for y in x.ys:\n        {step}u = use(tag=y)\nstop(r)"
    [link] = verify(read_program(source), tools, LISTED_ANY).links
    assert (link.claim, link.verdict) == ("y <= use.tag", verdict)


ALERTS = read_flow(
    {
        "name": "alerts",
        "sources": ["search"],
        "sink": {"tool": "alert", "argument": "message"},
        "implicit": True,
    }
)
A_OR_B = 'if entity.name in ("a", "b"):'


def test_a_sink_after_a_loop_its_body_may_stop_runs_under_the_body_s_tests() -> None:
    stopping = f"""\
c1 = search(query=query)
for entity in c1.entities:
    {A_OR_B}
        c2 = notify(name=entity.name)
    else:
        stop(entity.name)
c3 = alert(message=query)
return c1.count"""
    claims = _claims(stopping, flows=[ALERTS])
    assert claims["flow alerts: alert runs under a test on search"] == "refuted"


@pytest.mark.parametrize(
    ("name", "verdict", "outcomes"),
    [
        ("Z", None, {(): "returned", ("a",): "returned", ("a", "b"): "returned"}),
        ("a", "refuted", {(): "refused", ("a",): "stopped", ("b",): "refused"}),
    ],
    ids=["no-name-matches", "a-name-may"],
)
def test_a_stop_in_a_loop_s_body_no_run_reaches_leaves_what_follows_untested(
    name: str, verdict: str | None, outcomes: dict[tuple[str, ...], str]
) -> None:
    """No name the pattern admits is "Z", so no iteration stops there, and that the alert is
    called tells nothing of what `search` returned: every run returns. A name may be "a", and
    the alert runs under the test whichever paths the iterations took, an empty array's too."""
    source = f"""\
c1 = search(query=query)
for entity in c1.entities:
    if entity.name in ("{name}",):
        stop(entity.name)
c3 = alert(message=query)
return c1.count"""
    claims = _claims(source, flows=[ALERTS])
    assert claims.get("flow alerts: alert runs under a test on search") == verdict
    for names, outcome in outcomes.items():
        found = {"count": 1, "entities": [{"name": name} for name in names]}
        tools = {"search": lambda found=found, **_: found, "alert": lambda **_: {}}
        ran = run(read_program(source), TOOLS, TASK, {"query": "q"}, tools, flows=[ALERTS])
        assert ran.outcome == outcome


#: An item read by its key alone, two sources of items and a flag each, a read-only call taking
#: anything, and a sink acting on a message.
_KEYED = {"type": "object", "properties": {"k": {"enum": ["a", "b"]}}, "required": ["k"]}


def _source_of(name: str, most: int | None = None) -> Contract:
    items: dict[str, Any] = {"type": "array", "items": _KEYED}
    if most is not None:
        items["maxItems"] = most
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"items": items, "flag": {"enum": ["on", "off"]}},
                "required": ["items", "flag"],
            },
            "annotations": {"readOnlyHint": True},
        }
    )


DRAWN = {
    "web": _source_of("web"),
    "web2": _source_of("web2"),
    "one": _source_of("one", 1),
    "log": read_contract(
        {
            "name": "log",
            "inputSchema": {"type": "object", "properties": {"x": {}}, "required": ["x"]},
            "outputSchema": {"type": "object"},
            "annotations": {"readOnlyHint": True},
        }
    ),
    "send": read_contract(
        {
            "name": "send",
            "inputSchema": {
                "type": "object",
                "properties": {"msg": {"type": "string"}},
                "required": ["msg"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"id": {"type": "string"}},
                "required": ["id"],
            },
        }
    ),
}
DRAWN_TASK = read_task("t", {}, {"type": "object"})


def _sent(
    source: str, sources: list[str], answers: dict[str, Any]
) -> tuple[str | None, str, list[str]]:
    """Run ``source`` with each tool of ``answers`` answering its value; return what the run
    refused, how it ended and the message of each call to the sink, in order."""
    sent: list[str] = []
    tools = {
        **{tool: lambda found=found: found for tool, found in answers.items()},
        "log": lambda **_: {},
        "send": lambda msg: sent.append(msg) or {"id": "s"},
    }
    flows = [
        read_flow(
            {
                "name": "taint",
                "sources": sources,
                "sink": {"tool": "send", "argument": "msg"},
                "implicit": True,
            }
        )
    ]
    ran = run(read_program(source), DRAWN, DRAWN_TASK, {}, tools, flows=flows)
    return ran.refused, ran.outcome, sent


@pytest.mark.parametrize(
    "sent",
    [
        ["c4 = send(msg='hi')"],
        ["if it.k == 'a':", "    c4 = send(msg='hi')"],
        ["if it.k == 'a':", "    c4 = log(note='n')", "else:", "    c4 = send(msg='hi')"],
        ["try:", "    c4 = web2()", "except ToolError:", "    c5 = send(msg='hi')"],
        ["for one in c2.items:", "    c4 = send(msg='hi')"],
        ["for one in c2.items:", "    c4 = web2()", "c5 = send(msg='hi')"],
    ],
    ids=["a call", "a side", "the other side", "a handler", "a loop", "past a loop"],
)
def test_a_sink_anywhere_in_a_body_that_may_end_the_run_runs_under_its_tests(
    sent: list[str],
) -> None:
    body = [*sent, "if c1.flag in ('on',):", "    stop(c1)"]
    lines = "".join(f"    {line}\n" for line in body)
    source = f"c1 = web()\nc2 = web2()\nfor it in c2.items:\n{lines}return c2\n"
    sink = {"tool": "send", "argument": "msg"}
    flow = read_flow({"name": "taint", "sources": ["web"], "sink": sink, "implicit": True})
    checked = verify(read_program(source), DRAWN, DRAWN_TASK, flows=[flow])
    claims = {link.claim: link.verdict for link in checked.links}
    assert claims["flow taint: send runs under a test on web"] == "refuted"


@pytest.mark.parametrize(
    ("array", "verdict", "runs"),
    [
        (
            "c2.items",
            "refuted",
            [
                ("on", 2, ("stopped", 1)),
                ("off", 2, ("refused", 1)),
                ("off", 1, ("returned", 1)),
            ],
        ),
        ("c3.items", None, [("on", 1, ("stopped", 1)), ("off", 1, ("returned", 1))]),
    ],
    ids=["two-items", "one-item-at-most"],
)
def test_a_later_iteration_runs_under_the_tests_of_a_path_of_the_body_ending_the_run(
    array: str, verdict: str | None, runs: list[tuple[str, int, tuple[str, int]]]
) -> None:
    """The second item's message is sent only where the first stopped under no test on `web`:
    how many are sent tells the flag. An array of one item at most runs no second iteration."""
    source = f"""\
c1 = web()
c2 = web2()
c3 = one()
for it in {array}:
    c4 = send(msg="hi")
    if c1.flag in ("on",):
        stop(c1)
return c2
"""
    flows = [
        read_flow(
            {
                "name": "taint",
                "sources": ["web"],
                "sink": {"tool": "send", "argument": "msg"},
                "implicit": True,
            }
        )
    ]
    checked = verify(read_program(source), DRAWN, DRAWN_TASK, flows=flows)
    claims = {link.claim: link.verdict for link in checked.links}
    assert claims.get("flow taint: send runs under a test on web") == verdict
    for flag, held, (outcome, sends) in runs:
        items = [{"k": "a"}] * held
        answers = {
            "web": {"items": [], "flag": flag},
            "web2": {"items": items, "flag": "on"},
            "one": {"items": items[:1], "flag": "on"},
        }
        refused, ended, sent = _sent(source, ["web"], answers)
        assert (ended, len(sent)) == (outcome, sends)
        assert (refused is None) == (outcome != "refused")


@pytest.mark.parametrize(
    ("body", "silent"),
    [
        ('    c4 = send(msg="hi")\n    if c1.flag in ("on",):\n        stop(c1)\n', 1),
        ('    c4 = send(msg="hi")\n    if c1.flag in ("on",):\n        c5 = log(x=it)\n', 0),
        ('    c5 = log(x=it)\n    if c1.flag in ("on",):\n        stop(c1)\n', 0),
    ],
    ids=["sends-and-may-stop", "sends-and-never-stops", "stops-and-never-sends"],
)
def test_a_body_is_walked_again_for_a_later_iteration_only_where_it_sends_and_may_stop(
    monkeypatch: pytest.MonkeyPatch, body: str, silent: int
) -> None:
    """A later iteration's tests are read only for the implicit rule's sink, and only a path of
    the body ending the run adds one: a body that never sends, or never stops, is walked once,
    aloud."""
    iterate = verifier._Walk.iterate
    walks: list[bool] = []

    def counted(self: Any, *args: Any, silent: bool) -> Any:
        # The walk reads the flag as a truth value, and so does the count.
        walks.append(bool(silent))
        return iterate(self, *args, silent=silent)

    monkeypatch.setattr(verifier._Walk, "iterate", counted)
    source = f"c1 = web()\nc2 = web2()\nfor it in c2.items:\n{body}return c2\n"
    flows = [
        read_flow(
            {
                "name": "taint",
                "sources": ["web"],
                "sink": {"tool": "send", "argument": "msg"},
                "implicit": True,
            }
        )
    ]
    verify(read_program(source), DRAWN, DRAWN_TASK, flows=flows)
    assert walks.count(True) == silent
    assert walks.count(False) == 1


@pytest.mark.parametrize(
    "ending",
    [
        (
            '    if c1.flag in ("on",):\n        try:\n            c5 = log(x=it)\n'
            "        except ToolError:\n            stop(c1)\n"
        ),
        "    for j in c1.items:\n        stop(c1)\n",
        (
            "    for j in c2.items:\n        c5 = log(x=j)\n"
            '    if c1.flag in ("on",):\n        stop(c1)\n'
        ),
    ],
    ids=["in-an-error-block", "in-a-loop-s-body", "after-a-loop"],
)
def test_a_later_iteration_runs_under_a_path_ending_the_run_at_any_depth(ending: str) -> None:
    """The stop that may end the run lies in an error block, in a nested loop's body or after
    it: the second item's message runs under its tests whichever paths the first took."""
    source = f'c1 = web()\nc2 = web2()\nfor it in c2.items:\n    c4 = send(msg="hi")\n{ending}'
    source += "return c2\n"
    flows = [
        read_flow(
            {
                "name": "taint",
                "sources": ["web"],
                "sink": {"tool": "send", "argument": "msg"},
                "implicit": True,
            }
        )
    ]
    checked = verify(read_program(source), DRAWN, DRAWN_TASK, flows=flows)
    claims = {link.claim: link.verdict for link in checked.links}
    assert claims.get("flow taint: send runs under a test on web") == "refuted"
    answers = {
        "web": {"items": [], "flag": "off"},
        "web2": {"items": [{"k": "a"}] * 2, "flag": "on"},
    }
    refused, ended, sent = _sent(source, ["web"], answers)
    assert (refused, ended, len(sent)) == (
        "flow taint: send runs under a test on web",
        "refused",
        1,
    )


@pytest.mark.parametrize(("implicit", "walks"), [(True, 1), (False, 0)], ids=["implicit", "not"])
def test_a_run_walks_its_program_for_the_exit_tests_only_under_an_implicit_rule(
    monkeypatch: pytest.MonkeyPatch, walks: int, *, implicit: bool
) -> None:
    """The tests what follows a loop runs under are the verifier's, read once before the run
    where a flow rule is implicit; under no implicit rule nothing reads a test, and the run
    walks no program for them."""
    read: list[object] = []

    def counted(*args: Any, **rules: Any) -> Any:
        read.append(args[0])
        return exit_tests(*args, **rules)

    monkeypatch.setattr("valgebra_planning.verify.exit_tests", counted)
    source = 'c1 = web()\nc2 = web2()\nfor it in c2.items:\n    c4 = send(msg="hi")\nreturn c2\n'
    flows = [
        read_flow(
            {
                "name": "taint",
                "sources": ["web"],
                "sink": {"tool": "send", "argument": "msg"},
                "implicit": implicit,
            }
        )
    ]
    tools = {
        "web": lambda: {"items": [], "flag": "off"},
        "web2": lambda: {"items": [{"k": "a"}] * 2, "flag": "on"},
        "send": lambda **_: {"id": "s"},
    }
    ran = run(read_program(source), DRAWN, DRAWN_TASK, {}, tools, flows=flows)
    assert (ran.outcome, len(read)) == ("returned", walks)


def test_a_run_holds_a_loop_to_the_exit_tests_the_verifier_reads_under_the_run_s_flows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The tests what follows a loop runs under are those `verify` given the run's rules reads,
    its flows among them: under a flow rule the walk reads a loop's body again under the tests
    an earlier iteration ended under, so an inner loop's exits carry an outer loop's test."""
    read: list[object] = []

    def kept(*args: Any, **rules: Any) -> Any:
        found = exit_tests(*args, **rules)
        read.append(found)
        return found

    monkeypatch.setattr("valgebra_planning.verify.exit_tests", kept)
    program = read_program(
        "c1 = web()\nc2 = web2()\nfor it in c2.items:\n    for j in c2.items:\n"
        '        c5 = log(x=j)\n    c4 = send(msg="hi")\n    if c1.flag in ("on",):\n'
        "        stop(c1)\nreturn c2\n"
    )
    flows = [
        read_flow(
            {
                "name": "taint",
                "sources": ["web"],
                "sink": {"tool": "send", "argument": "msg"},
                "implicit": True,
            }
        )
    ]
    tools = {
        "web": lambda: {"items": [], "flag": "off"},
        "web2": lambda: {"items": [{"k": "a"}], "flag": "off"},
        "log": lambda **_: {},
        "send": lambda **_: {"id": "s"},
    }
    run(program, DRAWN, DRAWN_TASK, {}, tools, flows=flows)
    verifiers = exit_tests(program, DRAWN, DRAWN_TASK, flows=flows)
    # The flows move what the walk reads here, so a run read without them is told apart.
    assert verifiers != exit_tests(program, DRAWN, DRAWN_TASK)
    assert read == [verifiers]


#: A policy reading whether `web` answered "on", which splits a walk into a case for each answer.
_ON_OR_OFF = read_policy(
    {
        "name": "split",
        "initial": "s",
        "bad": [],
        "transitions": [
            {
                "from": "s",
                "tool": "web",
                "result": {"properties": {"flag": {"const": "on"}}},
                "to": "on",
            },
            {"from": "s", "tool": "web", "to": "off"},
        ],
    }
)


#: `_ON_OR_OFF` read off the call's annotations: every read-only call's flag splits a walk.
_READ_ON_OR_OFF = read_policy(
    {
        "name": "split",
        "initial": "s",
        "bad": [],
        "transitions": [
            {
                "from": state,
                "hint": "readOnlyHint",
                "result": {"properties": {"flag": {"const": "on"}}},
                "to": "on",
            }
            for state in ("s", "on", "off")
        ]
        + [{"from": state, "hint": "readOnlyHint", "to": "off"} for state in ("s", "on", "off")],
    }
)


@pytest.mark.parametrize(
    ("policies", "verdict", "outcome"),
    [
        ([_ON_OR_OFF], None, "returned"),
        ([_READ_ON_OR_OFF], None, "returned"),
        ([], "refuted", "refused"),
    ],
    ids=["split-by-a-policy", "split-by-a-hint", "one-case"],
)
def test_a_run_reads_what_follows_a_loop_in_the_case_its_results_lie_in(
    policies: list[Any], verdict: str | None, outcome: str
) -> None:
    """The policy reads whether `web` answered "on", and the walk reads each answer as a case of
    its own: the stop, under a test on `web2`, is reached where it did, and the message only
    where it did not, so no test on `web2` is read before the message. A run lies in its own
    case. With no policy, one case reads both and the message runs under the stop's tests."""
    source = """\
c1 = web()
c2 = web2()
for it in c1.items:
    if c1.flag in ("on",):
        if c2.flag in ("on",):
            stop(c2)
if c1.flag in ("off",):
    c99 = send(msg="hi")
    return c99
return c2
"""
    flows = [
        read_flow(
            {
                "name": "taint",
                "sources": ["web2"],
                "sink": {"tool": "send", "argument": "msg"},
                "implicit": True,
            }
        )
    ]
    rules: dict[str, Any] = {"flows": flows, "policies": policies}
    checked = verify(read_program(source), DRAWN, DRAWN_TASK, **rules)
    claims = {link.claim: link.verdict for link in checked.links}
    assert claims.get("flow taint: send runs under a test on web2") == verdict
    answers = {"web": {"items": [{"k": "a"}], "flag": "off"}, "web2": {"items": [], "flag": "on"}}
    tools = {
        **{tool: lambda found=found: found for tool, found in answers.items()},
        "send": lambda **_: {"id": "s"},
    }
    ran = run(read_program(source), DRAWN, DRAWN_TASK, {}, tools, **rules)
    assert ran.outcome == outcome


def test_a_run_reads_each_iteration_and_what_follows_in_the_case_the_loop_began_in() -> None:
    """The policy reads `web` again in each iteration, a cell of its own the walk reads inside the
    body alone: the nested loop and the loop after are read in the case of the first `web`, in
    which no test on `web2` is read before a message."""
    stopping = """\
for {item} in c1.items:
    if c1.flag in ("on",):
        if c2.flag in ("on",):
            stop(c2)
"""
    source = (
        "c1 = web()\nc2 = web2()\nfor it in c1.items:\n    c3 = web()\n"
        + "".join(f"    {line}\n" for line in stopping.format(item="j").splitlines())
        + '    if c1.flag in ("off",):\n        c4 = send(msg="hi")\n'
        + stopping.format(item="k")
        + 'if c1.flag in ("off",):\n    c99 = send(msg="hi")\n    return c99\nreturn c2\n'
    )
    flows = [
        read_flow(
            {
                "name": "taint",
                "sources": ["web2"],
                "sink": {"tool": "send", "argument": "msg"},
                "implicit": True,
            }
        )
    ]
    rules: dict[str, Any] = {"flows": flows, "policies": [_ON_OR_OFF]}
    checked = verify(read_program(source), DRAWN, DRAWN_TASK, **rules)
    assert not [link for link in checked.links if link.claim.startswith("flow taint")]
    answers = {
        "web": {"items": [{"k": "a"}] * 2, "flag": "off"},
        "web2": {"items": [], "flag": "on"},
    }
    sent: list[str] = []
    tools = {
        **{tool: lambda found=found: found for tool, found in answers.items()},
        "send": lambda msg: sent.append(msg) or {"id": "s"},
    }
    ran = run(read_program(source), DRAWN, DRAWN_TASK, {}, tools, **rules)
    assert (ran.outcome, ran.refused, len(sent)) == ("returned", None, 3)


#: The tests a drawn body takes: on its item, a key no item holds among them, and on each flag.
_DRAWN_TESTS = (
    '{item}.k in ("a",)',
    '{item}.k == "b"',
    '{item}.k in ("z",)',
    'c1.flag in ("on",)',
    'c2.flag == "off"',
)
#: What each source may answer: every array of two keys at most, the arrays of one item kept.
_ANSWERS = [
    {"items": items, "flag": flag}
    for items in ([], [{"k": "a"}], [{"k": "b"}], [{"k": "a"}, {"k": "b"}], [{"k": "b"}] * 2)
    for flag in ("on", "off")
]


@st.composite
def _loop_programs(draw: st.DrawFn) -> str:
    """Draw a loop over a source's items, its body calling the read and the sink, testing, and
    ending the run or looping again, two loops deep at most; the sink is called after it."""
    made = itertools.count(3)

    def body(depth: int, item: str) -> list[str]:
        lines: list[str] = []
        kinds = ["log", "send", "test", "loop"] if depth < 2 else ["log", "send", "test"]
        for _ in range(draw(st.integers(1, 3))):
            kind = draw(st.sampled_from(kinds))
            if kind == "log":
                lines.append(f"c{next(made)} = log(x={item})")
            elif kind == "send":
                lines.append(f'c{next(made)} = send(msg="hi")')
            elif kind == "test":
                test = draw(st.sampled_from(_DRAWN_TESTS)).format(item=item)
                end = draw(st.sampled_from(["stop(c1)", "pass", f"c{next(made)} = log(x={item})"]))
                lines += [f"if {test}:", f"    {end}"]
                if draw(st.booleans()):
                    lines += ["else:", f"    {draw(st.sampled_from(['stop(c2)', 'pass']))}"]
            else:
                inner = f"j{depth}"
                lines.append(f"for {inner} in {draw(st.sampled_from(['c1.items', 'c2.items']))}:")
                lines += ["    " + line for line in body(depth + 1, inner)]
        return lines

    array = draw(st.sampled_from(["c1.items", "c2.items"]))
    lines = ["c1 = web()", "c2 = web2()", f"for it in {array}:"]
    lines += ["    " + line for line in body(0, "it")]
    return "\n".join([*lines, 'c99 = send(msg="hi")', "return c99"]) + "\n"


@settings(max_examples=40, deadline=None)
@given(_loop_programs(), st.sampled_from([["web"], ["web2"], ["web", "web2"]]))
def test_a_proven_implicit_flow_sends_alike_whatever_its_sources_answer(
    source: str, sources: list[str]
) -> None:
    """Two runs whose sources answer apart and whose other tools answer alike make the same
    calls to the sink, where every flow link is proven (Debenedetti et al. 2025, §7): no tool
    answers with an error, so each run ends in a return or a stop, and no run of a proven
    program is refused."""
    flows = [
        read_flow(
            {
                "name": "taint",
                "sources": sources,
                "sink": {"tool": "send", "argument": "msg"},
                "implicit": True,
            }
        )
    ]
    try:
        checked = critique(source, DRAWN, DRAWN_TASK, flows=flows).verification
    except ProgramError:
        return
    verdicts = {link.verdict for link in checked.links if link.claim.startswith("flow taint")}
    if not verdicts <= {"proven"}:
        return
    runs = {
        (first, second): _sent(source, sources, {"web": _ANSWERS[first], "web2": _ANSWERS[second]})
        for first, second in itertools.product(range(len(_ANSWERS)), repeat=2)
    }
    assert all(refused is None for refused, _, _ in runs.values())
    # The tool that is no source answers alike within a group, the sources apart.
    other = {("web",): 1, ("web2",): 0}.get(tuple(sources))
    for answer in range(len(_ANSWERS)) if other is not None else [None]:
        alike = {
            tuple(sent)
            for key, (_, _, sent) in runs.items()
            if other is None or key[other] == answer
        }
        assert len(alike) == 1, (answer, alike)


def test_an_early_return_from_a_loop_is_a_test_on_its_array() -> None:
    # The critic's reader refuses a return in a body; the IR holds one, as the runner runs it.
    body = Block(
        (),
        Branch(
            Ref("entity", ("name",)),
            "",
            "",
            Block((), Return(Ref("c1", ("count",)))),
            Block((), Next()),
            ("a",),
        ),
    )
    program = Block(
        (Call("search", (("query", Ref("query")),), "c1"),),
        For(
            Ref("c1", ("entities",)),
            "entity",
            body,
            Block(
                (Call("alert", (("message", Ref("query")),), "c3"),), Return(Ref("c1", ("count",)))
            ),
        ),
    )
    checked = verify(program, TOOLS, TASK, flows=[ALERTS])
    claims = {link.claim: link.verdict for link in checked.links}
    assert claims["flow alerts: alert runs under a test on search"] == "refuted"
    assert not checked.proven
    # Whether the sink is called follows the value the body tested.
    for name, alerted in (("a", []), ("z", ["alert"])):
        made: list[str] = []
        tools = {
            "search": lambda name=name, **_: {"count": 1, "entities": [{"name": name}]},
            "alert": lambda made=made, **_: made.append("alert"),
        }
        run(program, TOOLS, TASK, {"query": "q"}, tools, enforce=False)
        assert made == alerted


def test_a_sink_after_a_loop_no_iteration_of_which_ends_the_run_keeps_its_links() -> None:
    after = LOOP.replace("return c1.count", "c3 = alert(message=query)\nreturn c1.count")
    claims = _claims(after, flows=[ALERTS])
    assert not any(claim.startswith("flow alerts") for claim in claims)


#: An act after a listing is the violation.
_LISTED = read_policy(
    {
        "name": "no act after list",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {"from": "start", "tool": "list_ids", "to": "listed"},
            {"from": "listed", "tool": "act", "to": "violated"},
        ],
    }
)


@pytest.mark.parametrize(
    ("bound", "verdicts"),
    [
        ({}, {"empty:i": "proven", "items:i": "refuted"}),
        ({"minItems": 1}, {"": "refuted"}),
        ({"maxItems": 0}, {"": "proven"}),
    ],
    ids=["any-array", "at-least-one", "none"],
)
def test_a_loop_s_sides_are_the_ones_its_array_may_take(
    bound: dict[str, Any], verdicts: dict[str, str]
) -> None:
    """The body acts on every item, so the act is refuted where the array holds one and proven
    where it is empty; a side valgebra proves the array never takes is no execution."""
    ids = {"type": "array", "items": {"type": "string"}, **bound}
    tools = {
        "list_ids": read_contract(
            {
                "name": "list_ids",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {"ids": ids},
                    "required": ["ids"],
                    "additionalProperties": False,
                },
            }
        ),
        "act": read_contract(
            {
                "name": "act",
                "inputSchema": {
                    "type": "object",
                    "properties": {"id": {"type": "string"}},
                    "required": ["id"],
                },
            }
        ),
    }
    source = "c1 = list_ids()\nfor i in c1.ids:\n    c2 = act(id=i)\nreturn c1\n"
    checked = verify(read_program(source), tools, read_task("t", {}, True), policies=[_LISTED])
    claim = "policy no act after list holds"
    assert {link.where: link.verdict for link in checked.links if link.claim == claim} == verdicts


#: Two tools a policy reads, neither of whose calls says how a run goes on: its arrays alone do.
GATE = {
    name: read_contract({"name": name, "inputSchema": {"type": "object"}})
    for name in ("approve", "open")
}
_DOORS = {"type": "array", "items": {"type": "string"}}
GATED = read_task("doors", {"doors": _DOORS, "halls": _DOORS, "door": {"type": "string"}}, True)
APPROVED = read_policy(
    {
        "name": "an open follows a yes",
        "initial": "shut",
        "bad": ["violated"],
        "transitions": [
            {"from": "shut", "tool": "approve", "to": "approved"},
            {"from": "shut", "tool": "open", "to": "violated"},
        ],
    }
)
CLOSED = read_policy(
    {
        "name": "a yes owes an open",
        "initial": "shut",
        "bad": [],
        "pending": ["approved"],
        "transitions": [
            {"from": "shut", "tool": "approve", "to": "approved"},
            {"from": "approved", "tool": "open", "to": "shut"},
        ],
    }
)


_HANDLED = """\
for d in doors:
    try:
        a = approve()
    except ToolError:
        for e in {}:
            b = approve()
    c = open()
return door
"""


#: Bodies of a loop on `doors`, each opening once a loop on `doors` again approved.
_THEN = """\
    if d == 'd1':
        for e in doors:
            a = approve()
    else:
        b = approve()
    c = open()
"""
_ELSE = """\
    if d == 'd1':
        b = approve()
    else:
        for e in doors:
            a = approve()
    c = open()
"""
_INSIDE = """\
    for h in halls:
        for e in doors:
            a = approve()
        c = open()
"""
_AFTER = """\
    for h in halls:
        b = approve()
    for e in doors:
        a = approve()
    c = open()
"""


def _gated(source: str, policy: Policy) -> dict[str, str]:
    """Return the verdict of a policy's link by where the walk adds it."""
    checked = verify(read_program(source), GATE, GATED, policies=[policy])
    claim = f"policy {policy.name} holds"
    return {link.where: link.verdict for link in checked.links if link.claim == claim}


@pytest.mark.parametrize(
    ("source", "verdicts"),
    [
        (
            "for d in doors:\n    a = approve()\nfor e in doors:\n    b = open()\nreturn door\n",
            {"empty:d": "proven", "items:d": "proven"},
        ),
        (
            "for d in doors:\n    a = approve()\nfor e in halls:\n    b = open()\nreturn door\n",
            {"empty:d.empty:e": "proven", "empty:d.items:e": "refuted", "items:d": "proven"},
        ),
        (
            (
                "for d in doors:\n    for e in doors:\n        a = approve()\n    b = open()\n"
                "return door\n"
            ),
            {"empty:d": "proven", "items:d": "proven"},
        ),
        (
            (
                "for d in doors:\n    for e in halls:\n        a = approve()\n    b = open()\n"
                "return door\n"
            ),
            {"empty:d": "proven", "items:d": "undecided"},
        ),
        (
            "for d in doors:\n    return door\nfor e in doors:\n    b = open()\nreturn door\n",
            {"for:d": "proven", "": "proven"},
        ),
        (_HANDLED.format("doors"), {"empty:d": "proven", "items:d": "proven"}),
        (_HANDLED.format("halls"), {"empty:d": "proven", "items:d": "undecided"}),
        *(
            (f"for d in doors:\n{body}return door\n", {"empty:d": "proven", "items:d": "proven"})
            for body in (_THEN, _ELSE, _INSIDE, _AFTER)
        ),
    ],
    ids=[
        "one-array",
        "two-arrays",
        "nested",
        "nested-over-another",
        "a-body-that-returns",
        "in-an-error-block",
        "in-an-error-block-over-another",
        "where-a-test-holds",
        "where-a-test-fails",
        "inside-a-loop-on-another",
        "after-a-loop-on-another",
    ],
)
def test_a_second_loop_on_an_array_takes_the_side_the_first_took(
    source: str, verdicts: dict[str, str]
) -> None:
    assert _gated(source, APPROVED) == verdicts


def test_a_second_loop_on_an_array_no_name_holds_takes_the_side_the_first_took() -> None:
    # The walk names the fields of a result three levels down, and reads one below off its root.
    held: dict[str, Any] = {"type": "array", "items": {"type": "string"}}
    for name in "dcba":
        held = {"type": "object", "properties": {name: held}, "required": [name]}
    task = read_task("a door", {"at": held, "door": {"type": "string"}}, {"type": "string"})
    source = """\
for d in at.a.b.c.d:
    a = approve()
for e in at.a.b.c.d:
    b = open()
return door
"""
    checked = verify(read_program(source, task.held), GATE, task, policies=[APPROVED])
    assert {link.verdict for link in checked.links} == {"proven"}


def test_an_inner_loop_reads_no_array_its_item_s_name_held() -> None:
    # `c1` is an item in the body, and its items hold no `entities`.
    source = """\
c1 = search(query=query)
for c1 in c1.entities:
    for entity in c1.entities:
        c2 = notify(name=entity.name)
return count
"""
    held = {"query": {"type": "string"}, "count": {"type": "integer"}}
    task = read_task("count", held, {"type": "integer"})
    links = verify(read_program(source), TOOLS, task).links
    assert [link.claim for link in links if link.verdict != "proven"] == [
        "c1.entities is a value the program holds"
    ]


def test_a_policy_loops_refute_is_broken_by_a_run_and_one_they_prove_by_none() -> None:
    """Drawn programs of calls and of loops, one inside another and one after another, over two
    arrays: the verdict beside every run, each array holding no item, one or two."""
    drawn, names = random.Random(0), itertools.count()

    def body(indent: str, deep: int) -> list[str]:
        lines: list[str] = []
        for _ in range(drawn.randint(1, 3)):
            at = next(names)
            if deep and drawn.random() < 0.6:
                array = drawn.choice(["doors", "doors", "halls"])
                lines += [f"{indent}for d{at} in {array}:", *body(f"{indent}    ", deep - 1)]
            else:
                lines.append(f"{indent}c{at} = {drawn.choice(['approve', 'open'])}()")
        return lines

    seen: Counter[str] = Counter()
    for _ in range(400):
        source = "\n".join([*body("", 2), "return door\n"])
        policy = drawn.choice([APPROVED, CLOSED])
        verdicts = {*_gated(source, policy).values()}
        broken = [
            run(
                read_program(source),
                GATE,
                GATED,
                {"doors": ["d"] * doors, "halls": ["h"] * halls, "door": "d"},
                dict.fromkeys(GATE, lambda: None),
                policies=[policy],
            ).outcome
            == "refused"
            for doors, halls in itertools.product(range(3), repeat=2)
        ]
        if "refuted" in verdicts:
            assert any(broken), source
        elif verdicts == {"proven"}:
            assert not any(broken), source
        seen["refuted" if "refuted" in verdicts else "/".join(sorted(verdicts))] += 1
    assert min(seen["refuted"], seen["proven"]) > 50


LETTER = {"enum": ["a", "b"]}
#: A tool for each letter, and one for a record of kind `a`.
SORTED = {
    name: read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": {"x": taken}, "required": ["x"]},
        }
    )
    for name, taken in (
        ("take", {"const": "a"}),
        ("give", {"const": "b"}),
        ("send", {"type": "object", "properties": {"k": {"const": "a"}}, "required": ["k"]}),
    )
}
_SOME = {"minItems": 1}


def _sorted(source: str, bound: dict[str, Any]) -> list[tuple[str, str]]:
    """Return each link of a program over letters that is not proven, and its counterexample."""
    kinds = {"type": "object", "properties": {"k": LETTER}, "required": ["k"]}
    held = {
        "p": LETTER,
        "xs": {"type": "array", "items": LETTER, **bound},
        "rows": {"type": "array", "items": {"type": "array", "items": LETTER}},
        "recs": {"type": "array", "items": kinds},
    }
    task = read_task("letters", held, LETTER)
    links = verify(read_program(source, task.held), SORTED, task).links
    return [(link.claim, *link.counterexample) for link in links if link.verdict != "proven"]


@pytest.mark.parametrize(
    ("first", "second", "bound", "broken"),
    [
        ("if d == 'a':", "take(x=e)", {}, []),
        ("if d in take.x:", "take(x=e)", _SOME, []),
        ("if d in take.x:", "give(x=e)", {}, [("e <= give.x", "a")]),
        ("if p == 'a':", "take(x=p)", {}, []),
        ("if p == 'a':", "take(x=e)", {}, [("e <= take.x", "b")]),
        ("if p == 'a':", "give(x=p)", {}, [("p <= give.x", "a")]),
    ],
    ids=["an-item", "an-item-of-some", "the-other-letter", "a-value", "no-item", "the-other-value"],
)
def test_a_loop_past_one_that_returned_at_a_failed_test_reads_what_passed(
    first: str, second: str, bound: dict[str, Any], broken: list[tuple[str, str]]
) -> None:
    source = f"""\
for d in xs:
    {first}
        c1 = take(x='a')
    else:
        return p
for e in xs:
    c2 = {second}
return p
"""
    assert _sorted(source, bound) == broken
    # The test written the other way, and a stop in the return's place, read alike.
    other = first.replace("==", "!=").replace(" in ", " not in ")
    turned = source.replace(first, other).replace("c1 = take(x='a')", "stop(p)")
    turned = turned.replace("        return p\nfor", "        c1 = take(x='a')\nfor")
    assert _sorted(turned, bound) == broken


def test_letters_looped_over_are_refuted_where_a_run_breaks_and_proven_where_none_does() -> None:
    """Drawn programs of calls, of loops and of tests returning where they fail, over two arrays of
    letters and a letter: the verdict beside every run on arrays of up to two items. A loop
    inside another reads the other array, tests its own item and calls on no outer one, so no test
    ties one array to the other and none is read off an item's place."""
    drawn, names = random.Random(0), itertools.count()

    def body(indent: str, held: list[str], deep: int, outer: str = "") -> list[str]:
        lines: list[str] = []
        for _ in range(drawn.randint(1, 2)):
            at, value = next(names), drawn.choice(held)
            tool, letter = drawn.choice([("take", "a"), ("give", "b")])
            if deep and drawn.random() < 0.6:
                array = {"xs": "ys", "ys": "xs"}.get(outer) or drawn.choice(["xs", "xs", "ys"])
                inner = body(f"{indent}    ", ["p", f"d{at}", f"d{at}"], deep - 1, array)
                lines += [f"{indent}for d{at} in {array}:", *inner]
            elif (deep or value == held[-1]) and drawn.random() < 0.8:
                lines += [f"{indent}if {value} == '{letter}':"]
                lines += [f"{indent}    c{at} = {tool}(x={value})"]
                lines += [f"{indent}else:", f"{indent}    return p"]
            else:
                lines.append(f"{indent}c{at} = {tool}(x={value})")
        return lines

    letters = {"type": "array", "items": LETTER}
    task = read_task("letters", {"p": LETTER, "xs": letters, "ys": letters}, LETTER)
    arrays = [[*held] for size in range(3) for held in itertools.product("ab", repeat=size)]
    seen: Counter[str] = Counter()
    for _ in range(300):
        source = "\n".join([*body("", ["p"], 2), *body("", ["p"], 2), "return p\n"])
        program = read_program(source, task.held)
        verdicts = {link.verdict for link in verify(program, SORTED, task).links}
        broken = any(
            run(
                program,
                SORTED,
                task,
                {"p": p, "xs": xs, "ys": ys},
                dict.fromkeys(SORTED, lambda **_: None),
            ).outcome
            == "refused"
            for p, xs, ys in itertools.product("ab", arrays, arrays)
        )
        assert verdicts == ({"proven", "refuted"} if broken else {"proven"}), source
        seen["broken" if broken else "kept"] += 1
    assert min(seen.values()) > 50


@pytest.mark.parametrize(
    ("first", "second", "broken"),
    [
        ("p == 'a'", "p == 'b'", []),
        ("p in take.x", "p in give.x", []),
        ("p == 'a'", "p == 'a'", [("q <= take.x", "b")]),
        ("p == 'a'", "q == 'b'", [("q <= take.x", "b")]),
        ("r.k == 'a'", "r.k == 'b'", []),
        ("r.k == 'a'", "r in given.x", []),
        ("r.k == 'a'", "p == 'b'", [("q <= take.x", "b")]),
    ],
    ids=[
        "letters",
        "sets",
        "one-letter",
        "two-values",
        "a-field",
        "a-field-and-its-record",
        "apart",
    ],
)
def test_a_link_where_the_tests_leave_a_value_no_member_holds(
    first: str, second: str, broken: list[tuple[str, str]]
) -> None:
    """A side two tests of one value leave no member is on no run: a call there is made of no
    value, so its link on another value is proven, and the return there is unreached."""
    record = {"type": "object", "properties": {"k": LETTER}, "required": ["k"]}
    given = {"type": "object", "properties": {"k": {"const": "b"}}, "required": ["k"]}
    slots = {"type": "object", "properties": {"x": given}, "required": ["x"]}
    tools = {**SORTED, "given": read_contract({"name": "given", "inputSchema": slots})}
    task = read_task("letters", {"p": LETTER, "q": LETTER, "r": record}, LETTER)
    source = f"if {first}:\n    if {second}:\n        c1 = take(x=q)\n        return p\nreturn q\n"
    checked = verify(read_program(source, task.held), tools, task)
    links = [
        (link.claim, *link.counterexample) for link in checked.links if link.verdict != "proven"
    ]
    assert links == broken
    assert not any(link.counterexample for link in checked.links if link.verdict == "proven")
    assert [left.where for left in checked.unreached] == ([] if broken else ["then.then"])


def test_a_name_a_side_no_run_takes_misspells_is_refuted_there() -> None:
    """What the text alone refutes holds of no value on any side: a tool, an argument and a set the
    library lacks, an argument left out and a name bound to nothing."""
    task = read_task("letters", {"p": LETTER}, LETTER)
    dead = "if p == 'a':\n    if p == 'b':\n        {}\n        return p\nreturn p\n"
    for line, claim in (
        ("c1 = lend(x=p)", "lend is a tool"),
        ("c1 = take()", "take.x is bound"),
        ("c1 = take(x=z)", "z is a value the program holds"),
        ("if p in lend.x:\n            stop(p)", "lend is a tool"),
        ("if p in take.y:\n            stop(p)", "take.y is an argument"),
        ("if p in sets.y:\n            stop(p)", "sets.y is a set the library names"),
    ):
        sets = {"x": SORTED["take"].argument("x")} if "sets" in line else None
        links = verify(read_program(dead.format(line)), SORTED, task, sets=sets).links
        broken = [(link.claim, link.line) for link in links if link.verdict != "proven"]
        assert broken == [(claim, 3)], line


def test_a_policy_a_rule_and_a_retry_on_a_side_no_run_takes_are_kept() -> None:
    source = """\
if door == 'a':
    if door == 'b':
        c1 = open()
        return door
return door
"""
    task = read_task("doors", {"door": LETTER}, LETTER)
    checked = verify(read_program(source, task.held), GATE, task, policies=[APPROVED])
    assert [link.verdict for link in checked.links] == ["proven"] * len(checked.links)
    reached = source.replace("== 'b'", "== 'a'")
    checked = verify(read_program(reached, task.held), GATE, task, policies=[APPROVED])
    assert [link.claim for link in checked.links if link.verdict != "proven"] == [
        f"policy {APPROVED.name} holds"
    ]


def test_a_name_bound_again_leaves_the_tests_on_the_way_as_they_were() -> None:
    """The side is on no run by the value `p` held when it was tested, whatever `p` holds since."""
    draws = {"name": "draw", "inputSchema": {"type": "object"}, "outputSchema": LETTER}
    tools = {**SORTED, "draw": read_contract(draws)}
    task = read_task("letters", {"p": LETTER, "q": LETTER}, LETTER)
    source = """\
if p == 'a':
    if p == 'b':
        p = draw()
        if p == 'a':
            c1 = take(x=q)
        return p
return q
"""
    links = verify(read_program(source, task.held), tools, task).links
    assert {link.verdict for link in links} == {"proven"}


@pytest.mark.parametrize(
    "way",
    [
        "        if q == '{}':\n            c1 = take(x=r)\n            return r\n",
        (
            "        if q == '{}':\n            q = draw()\n            if s == 'a':\n"
            "                c1 = take(x=r)\n            return r\n"
        ),
    ],
    ids=["beside-one-a-value-meets", "bound-again-since"],
)
def test_each_value_tested_on_the_way_is_asked_whether_a_run_holds_it(way: str) -> None:
    """`d` meets its test and `q` does not meet both of its own, so the call is on no run."""
    draws = {"name": "draw", "inputSchema": {"type": "object"}, "outputSchema": LETTER}
    tools = {**SORTED, "draw": read_contract(draws)}
    task = read_task("letters", dict.fromkeys("qrs", LETTER), LETTER)
    source = f"d = draw()\nif d == 'a':\n    if q == 'a':\n{way}return r\n"
    for letter, verdicts in (("b", {"proven"}), ("a", {"proven", "refuted"})):
        links = verify(read_program(source.format(letter), task.held), tools, task).links
        assert {link.verdict for link in links} == verdicts


def test_what_follows_a_loop_that_returns_at_any_item_it_surely_holds_is_on_no_run() -> None:
    source = "for d in xs:\n    return p\nc1 = take(x=p)\nreturn p\n"
    assert _sorted(source, _SOME) == []
    assert _sorted(source, {}) == [("p <= take.x", "b")]
    # The side beside the one the loop is on is one a run takes.
    beside = """\
if p == 'a':
    for d in xs:
        return p
    for e in recs:
        c1 = take(x=p)
    return p
c2 = take(x=p)
return p
"""
    assert _sorted(beside, _SOME) == [("p <= take.x", "b")]


def test_an_item_s_field_is_read_past_the_loop_that_tested_it() -> None:
    source = """\
for d in recs:
    if d.k == 'a':
        c1 = take(x=d.k)
    else:
        return p
for e in recs:
    c2 = send(x=e)
return p
"""
    assert _sorted(source, {}) == []


def test_an_item_of_an_item_is_read_past_the_loops_that_tested_it() -> None:
    source = """\
for row in rows:
    for d in row:
        if d == 'a':
            c1 = take(x=d)
        else:
            return p
for line in rows:
    for e in line:
        c2 = take(x=e)
return p
"""
    assert _sorted(source, {}) == []


def test_a_path_of_the_body_no_execution_takes_leaves_the_array_no_item() -> None:
    # p is a, so the path ending no run is on no execution, and past the loop no item was held.
    source = """\
if p == 'a':
    for d in xs:
        if p == 'b':
            c1 = give(x=p)
        else:
            return p
    for e in xs:
        c2 = take(x=e)
return p
"""
    assert _sorted(source, {}) == []


def test_a_path_of_the_body_no_execution_takes_leaves_the_items_the_other_paths_do() -> None:
    # The path past `p == 'b'` leaves the item untested, and is on no execution, p being a there:
    # every item past the loop is the a the other path going on tested.
    source = """\
for d in xs:
    if d == 'a':
        c1 = take(x=d)
    else:
        if p == 'a':
            if p == 'b':
                c2 = give(x=p)
            else:
                return p
        else:
            return p
for e in xs:
    c3 = take(x=e)
return p
"""
    assert _sorted(source, {}) == []


def test_an_array_two_loops_leave_no_letter_holds_no_item_past_them() -> None:
    # The inner loop asks every item for the letter the outer one refuses, so no run holding an
    # item goes on, and the array is empty on the one side left.
    source = """\
for d in xs:
    if d == 'a':
        c1 = take(x=d)
    else:
        return p
    for e in xs:
        if e == 'b':
            c2 = give(x=e)
        else:
            return p
for g in xs:
    c3 = take(x=p)
return p
"""
    assert _sorted(source, {}) == []


def test_a_body_no_iteration_enters_holds_no_link_and_its_return_is_unreached() -> None:
    # The first loop returns at any item, so past it the array holds none.
    source = """\
for d in xs:
    return p
for e in xs:
    c1 = take(x=e)
    c2 = give(x=e)
    return e
c3 = take(x=p)
return p
"""
    task = read_task("letters", {"p": LETTER, "xs": {"type": "array", "items": LETTER}}, LETTER)
    checked = verify(read_program(source, task.held), SORTED, task)
    assert [(link.claim, link.verdict) for link in checked.links] == [
        ("return p <= goal", "proven"),
        ("p <= take.x", "refuted"),
        ("return p <= goal", "proven"),
    ]
    assert checked.unreached == (Unreached("for:e", "e", ("xs",)),)


def test_a_return_in_a_loop_no_iteration_of_which_runs_is_named_where_the_loop_stands() -> None:
    held = {"xs": {"type": "array", "items": LETTER}, "none": {"type": "array", "maxItems": 0}}
    task = read_task("letters", {"p": LETTER, **held}, LETTER)
    source = "for d in xs:\n    for e in none:\n        return p\nreturn p\n"
    checked = verify(read_program(source, task.held), SORTED, task)
    assert checked.unreached == (Unreached("for:d.for:e", "p", ("none",)),)


def test_a_run_past_a_loop_over_no_item_is_held_to_the_tests_of_its_own_case() -> None:
    """The policy reads whether `web` answered no item. Where it did the loop's body, whose stop
    is under a test on `web2`, is on no path, so the message runs under no test on `web2`."""
    answer = {"type": "array", "items": {"type": "string"}}
    tools = {
        **DRAWN,
        "web": read_contract(
            {"name": "web", "inputSchema": {"type": "object"}, "outputSchema": answer}
        ),
    }
    split = read_policy(
        {
            "name": "split",
            "initial": "s",
            "bad": [],
            "transitions": [
                {"from": "s", "tool": "web", "result": {"maxItems": 0}, "to": "none"},
                {"from": "s", "tool": "web", "to": "some"},
            ],
        }
    )
    rule = read_flow(
        {
            "name": "taint",
            "sources": ["web2"],
            "sink": {"tool": "send", "argument": "msg"},
            "implicit": True,
        }
    )
    program = read_program("""\
c1 = web()
c2 = web2()
for it in c1:
    if c2.flag in ("on",):
        stop(c2)
c3 = send(msg="hi")
return c3
""")
    rules: dict[str, Any] = {"flows": [rule], "policies": [split]}
    checked = verify(program, tools, DRAWN_TASK, **rules)
    claim = "flow taint: send runs under a test on web2"
    assert [link.where for link in checked.links if link.claim == claim] == ["case:c1:1"]
    for items, outcome in (([], "returned"), (["a"], "refused")):
        calls = {
            "web": lambda items=items: items,
            "web2": lambda: {"items": [], "flag": "off"},
            "send": lambda **_: {"id": "s"},
        }
        assert run(program, tools, DRAWN_TASK, {}, calls, **rules).outcome == outcome


def test_a_value_an_iteration_tested_is_read_past_an_array_holding_an_item_alone() -> None:
    source = """\
for d in xs:
    if p == 'a':
        c1 = take(x=p)
    else:
        return p
c2 = take(x=p)
return p
"""
    assert _sorted(source, _SOME) == []
    # No iteration ran on an empty array, so nothing tested the value.
    assert _sorted(source, {}) == [("p <= take.x", "b")]


def test_a_loop_whose_paths_leave_a_value_untested_walks_what_follows_once() -> None:
    # One path of the first body leaves p untested, and no path of the second ends the run.
    tested = """\
for d in xs:
    if d == 'a':
        if p == 'a':
            c1 = take(x=p)
        else:
            return p
    else:
        c2 = give(x=d)
for e in xs:
    c3 = take(x=p)
return p
"""
    ended = """\
for d in xs:
    if p == 'a':
        c1 = take(x=p)
    else:
        c2 = give(x=p)
for e in xs:
    c3 = take(x=p)
return p
"""
    task = read_task("letters", {"p": LETTER, "xs": {"type": "array", "items": LETTER}}, LETTER)
    for source in (tested, ended):
        links = verify(read_program(source, task.held), SORTED, task).links
        assert [(link.where, link.claim, *link.counterexample) for link in links[-2:]] == [
            ("for:e", "p <= take.x", "b"),
            ("", "return p <= goal"),
        ]


def test_a_value_the_body_binds_says_nothing_of_the_one_held_under_its_name() -> None:
    """A test on what the body's call returned narrows neither the item nor the value the name
    holds outside the body, whose own each iteration's names are (`For`)."""
    draw = read_contract(
        {"name": "draw", "inputSchema": {"type": "object"}, "outputSchema": LETTER}
    )
    tools = {**SORTED, "draw": draw}
    held = {"p": LETTER, "q": LETTER, "xs": {"type": "array", "items": LETTER, "minItems": 1}}
    task = read_task("letters", held, LETTER)
    source = """\
for d in xs:
    c1 = take(x='a')
    {name} = draw()
    if {name} == 'a':
        c2 = take(x={name})
    else:
        return q
"""
    item = source.format(name="d") + "for e in xs:\n    c3 = take(x=e)\nreturn q\n"
    links = verify(read_program(item, task.held), tools, task).links
    assert [(link.claim, *link.counterexample) for link in links if link.verdict != "proven"] == [
        ("e <= take.x", "b")
    ]
    # The reader refuses a text reading p past the body that binds it, so the block is made here.
    program = read_program(source.format(name="p") + "return q\n", task.held)
    assert isinstance(program.end, For)
    after = read_program("c3 = take(x=p)\nreturn q\n", task.held)
    links = verify(replace(program, end=replace(program.end, after=after)), tools, task).links
    assert [(link.claim, *link.counterexample) for link in links if link.verdict != "proven"] == [
        ("p <= take.x", "b")
    ]


def test_a_field_one_path_of_the_body_binds_away_is_narrowed_by_no_other() -> None:
    """One path binds the record's name again, so it tests nothing of the record's field, and the
    other's test alone narrows it nowhere past the loop."""
    draws = {"name": "draw", "inputSchema": {"type": "object"}, "outputSchema": LETTER}
    tools = {**SORTED, "draw": read_contract(draws)}
    record = {"type": "object", "properties": {"k": LETTER}, "required": ["k"]}
    letters = {"type": "array", "items": LETTER, "minItems": 1}
    task = read_task("letters", {"p": record, "q": LETTER, "xs": letters}, LETTER)
    source = """\
for d in xs:
    if d == 'a':
        n = draw()
    else:
        if p.k == 'a':
            c1 = give(x=d)
        else:
            return q
c2 = take(x=p.k)
return q
"""
    program = read_program(source, task.held)
    loop = program.end
    assert isinstance(loop, For)
    side = loop.body.end
    assert isinstance(side, Branch)
    # The reader refuses a text reading p past the body that binds it, so the block is made here.
    then = replace(side.then, calls=(replace(side.then.calls[0], result="p"),))
    body = replace(loop.body, end=replace(side, then=then))
    links = verify(replace(program, end=replace(loop, body=body)), tools, task).links
    assert [(link.claim, *link.counterexample) for link in links if link.verdict != "proven"] == [
        ("p.k <= take.x", "b")
    ]


def test_a_name_the_body_bound_again_says_nothing_of_the_item_it_held() -> None:
    source = """\
for d in xs:
    if d == 'a':
        d = take(x=d)
    else:
        c1 = give(x=d)
        if p == 'a':
            c2 = take(x=p)
        else:
            return p
for e in xs:
    c3 = take(x=e)
return p
"""
    assert _sorted(source, {}) == [("e <= take.x", "b")]


PICK = read_contract(
    {
        "name": "pick",
        "inputSchema": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
        "outputSchema": {"type": "object", "properties": {"name": NAME}, "required": ["name"]},
    }
)
#: A second notice to one name is the violation, one instance for each name.
_ONCE = read_policy(
    {
        "name": "one notice a name",
        "initial": "start",
        "bad": ["twice"],
        "per": "name",
        "transitions": [
            {"from": "start", "tool": "notify", "to": "once"},
            {"from": "once", "tool": "notify", "to": "twice"},
            {"from": "twice", "tool": "notify", "to": "twice"},
        ],
    }
)
_PLAIN = read_policy({"name": "nothing bad", "initial": "start", "bad": [], "transitions": []})
#: Each iteration notifies the one name a call made before the loop picked.
NOTIFIED = """\
c1 = search(query=query)
c2 = pick(query=query)
for entity in c1.entities:
    c3 = notify(name=c2.name)
return c1.count"""


def test_a_name_picked_before_a_loop_is_one_value_in_every_iteration() -> None:
    """The name a call before the loop returned is one value in every iteration, so its instance
    is the same one each time: a second iteration may notify it twice, and a notice after the
    loop surely does where the array held an item. A policy without ``per`` beside it holds no
    instances and is read on every path alike."""
    tools = {**TOOLS, "pick": PICK}
    claim = "policy one notice a name holds"

    def sided(source: str) -> dict[str, str]:
        checked = verify(read_program(source), tools, TASK, policies=[_ONCE, _PLAIN])
        assert all(link.verdict == "proven" for link in checked.links if link.claim != claim)
        return {link.where: link.verdict for link in checked.links if link.claim == claim}

    assert sided(NOTIFIED) == {"empty:entity": "proven", "items:entity": "undecided"}
    again = NOTIFIED.replace("return c1.count", "c4 = notify(name=c2.name)\nreturn c1.count")
    assert sided(again) == {"empty:entity": "proven", "items:entity": "refuted"}


def test_a_loop_s_item_is_read_from_the_inputs_its_array_was() -> None:
    """An item is returned by what returned its array, an item's field among them: a return of
    an item of an item's field is read from the input the outer array was."""
    row = {"type": "object", "properties": {"tags": {"type": "array", "items": NAME}}}
    rows = {"type": "array", "items": {**row, "required": ["tags"]}}
    reads = read_task("first tag", {"rows": rows}, {}, reads=["rows"])
    source = "for row in rows:\n    for tag in row.tags:\n        return tag\nreturn rows"
    checked = verify(read_program(source), TOOLS, reads)
    assert [(link.where, link.claim, link.verdict) for link in checked.links] == [
        ("for:row.for:tag", "return tag <= goal", "proven"),
        ("for:row.for:tag", "return tag is read from rows", "proven"),
        ("", "return rows <= goal", "proven"),
        ("", "return rows is read from rows", "proven"),
    ]


def test_a_loop_under_a_test_stands_where_the_test_s_side_does() -> None:
    """Each link of a loop on a side of a test stands under that side: its array's, its body's
    and each side of the loop's own test."""
    answered = read_policy(
        {
            "name": "every notice is followed by an alert",
            "initial": "clear",
            "bad": [],
            "pending": ["owed"],
            "transitions": [
                {"from": "clear", "tool": "notify", "to": "owed"},
                {"from": "owed", "tool": "alert", "to": "clear"},
            ],
        }
    )
    source = (
        "c1 = search(query=query)\n"
        "if c1.count in (0,):\n"
        "    return c1.count\n"
        "else:\n"
        "    for entity in c1.entities:\n"
        "        c2 = notify(name=entity.name)\n"
        "    for character in c1.count:\n"
        "        c3 = alert(message=query)\n"
        "    return c1.count\n"
    )
    checked = verify(read_program(source), TOOLS, TASK, policies=[answered])
    assert [(link.where, link.claim, link.verdict) for link in checked.links] == [
        ("", "query <= search.query", "proven"),
        ("then", "return c1.count <= goal", "proven"),
        ("then", "policy every notice is followed by an alert holds", "proven"),
        ("else.for:entity", "entity.name <= notify.name", "proven"),
        ("else.empty:entity", "c1.count is an array, whose items `for` reads", "refuted"),
        ("else.empty:entity.for:character", "query <= alert.message", "proven"),
        ("else.empty:entity", "return c1.count <= goal", "proven"),
        ("else.empty:entity", "policy every notice is followed by an alert holds", "proven"),
        ("else.items:entity", "c1.count is an array, whose items `for` reads", "refuted"),
        ("else.items:entity.for:character", "query <= alert.message", "proven"),
        ("else.items:entity", "return c1.count <= goal", "proven"),
        ("else.items:entity", "policy every notice is followed by an alert holds", "refuted"),
    ]


def test_a_return_in_a_body_stands_in_the_body_on_every_walk_of_it() -> None:
    """A policy walks the body again until its states are fixed: each walk's return stands
    where the body's does."""
    checked = verify(read_program(FIRST), TOOLS, TASK, policies=[_PLAIN])
    assert set(checked.returns) == {"for:entity.then", ""}


def test_a_body_no_iteration_of_which_ends_starts_from_the_instances_before_the_loop() -> None:
    """A body ending the run at its first item is walked from the instances the loop began
    with: two names apart are two instances, each notified once."""
    source = (
        "c1 = search(query=query)\nfor entity in c1.entities:\n"
        '    c2 = notify(name="a")\n    c3 = notify(name="b")\n    return c1.count\n'
        "return c1.count"
    )
    checked = verify(read_program(source), TOOLS, TASK, policies=[_ONCE])
    assert [(link.where, link.verdict) for link in checked.links if "policy" in link.claim] == [
        ("for:entity", "proven"),
        ("", "proven"),
    ]


def test_an_argument_a_task_fixes_is_read_off_an_item_s_field() -> None:
    fixed = read_task(
        "count",
        {"query": {"type": "string"}},
        {"type": "integer"},
        constants={"notify": {"name": "a"}},
    )
    checked = verify(read_program(LOOP), TOOLS, fixed)
    assert [(link.where, link.claim, link.verdict) for link in checked.links][1:3] == [
        ("for:entity", "entity.name <= notify.name", "proven"),
        ("for:entity", "notify.name is the task's 'a'", "refuted"),
    ]


#: Rules on two sinks: a fresh one first, then literals and tests on the alert's message.
RULES = [
    {
        "name": "notices",
        "sources": ["search"],
        "sink": {"tool": "notify", "argument": "name"},
        "only": True,
    }
    | {"fresh": True, "endorsed": {"enum": ["a"]}},
    {
        "name": "alerts",
        "sources": ["search"],
        "sink": {"tool": "alert", "argument": "message"},
        "only": True,
    }
    | {"endorsed": {"type": "string", "maxLength": 3}},
    {
        "name": "tested",
        "sources": ["search", "query"],
        "sink": {"tool": "alert", "argument": "message"},
        "implicit": True,
    },
    {
        "name": "searched",
        "sources": ["search"],
        "sink": {"tool": "alert", "argument": "message"},
        "implicit": True,
    },
    {"name": "raw", "sources": ["search"], "sink": {"tool": "alert", "argument": "message"}},
]
ALERTED = """\
if query in ("q",):
    c1 = search(query=query)
    for entity in c1.entities:
        if c1.count in (0,):
            c2 = alert(message="ok")
            c3 = alert(message="none")
            c4 = alert(message=query)
            c5 = alert(message=c1.count)
            c6 = notify(name=entity.name)
            stop(query)
        stop(query)
    stop(query)
stop(query)"""


def test_each_rule_on_a_sink_links_each_value_reaching_it_where_it_stands() -> None:
    """Each rule on a call's sink reads it, past a rule on another sink: a literal by the
    endorsed set, a value from a source by it or refuted where none is endorsed, a test by
    the sources the rule names, and a value a call that may act came after by its set. In the
    loop's body `c1` holds an entity, so `c1.count`'s own link stands on a result made of the
    test's 0 and an entity, which a run is refused on."""
    checked = verify(read_program(ALERTED), TOOLS, TASK, flows=[*map(read_flow, RULES)])
    tested = "flow tested: alert runs under a test on query, search"
    searched = "flow searched: alert runs under a test on search"
    assert [(link.claim, link.verdict, link.counterexample) for link in checked.links] == [
        ("query <= search.query", "proven", ()),
        ("flow alerts: the literal 'ok' reaches alert.message", "proven", ()),
        (tested, "refuted", ()),
        (searched, "refuted", ()),
        ("'ok' <= alert.message", "proven", ()),
        ("flow alerts: the literal 'none' reaches alert.message", "refuted", ("none",)),
        (tested, "refuted", ()),
        (searched, "refuted", ()),
        ("'none' <= alert.message", "proven", ()),
        ("flow alerts: query from query reaches alert.message", "proven", ()),
        (tested, "refuted", ()),
        ("flow tested: query from query reaches alert.message", "refuted", ()),
        (searched, "refuted", ()),
        ("query <= alert.message", "proven", ()),
        (tested, "refuted", ()),
        ("flow tested: c1.count from search reaches alert.message", "refuted", ()),
        (searched, "refuted", ()),
        ("flow searched: c1.count from search reaches alert.message", "refuted", ()),
        ("flow raw: c1.count from search reaches alert.message", "refuted", ()),
        ("c1.count <= alert.message", "refuted", (0,)),
        ("flow notices: entity.name from search reaches notify.name", "refuted", ("l",)),
        ("entity.name <= notify.name", "proven", ()),
    ]
    assert {link.where for link in checked.links[1:]} == {"then.for:entity.then"}
    found = {"count": 0, "entities": [{"name": "a"}]}
    calls = {"search": lambda **_: found, "alert": dict, "notify": lambda **_: {"sent": True}}
    ran = run(read_program(ALERTED), TOOLS, TASK, {"query": "q"}, calls)
    refused = "alert refuses its arguments (message: type string)"
    assert (ran.outcome, ran.refused) == ("refused", refused)


@pytest.mark.parametrize(
    ("tested", "examples", "witness"),
    [
        ("(0,)", None, 0),
        ("(3, 5)", {"c1.count": [5]}, 5),
        ("(-1, -2, -3, -4, -5, -6, -7, -8, 0)", None, 0),
    ],
    ids=["kept-past-a-test-on-a-tool-s-set", "after-the-examples", "only-those-its-set-holds"],
)
def test_a_constant_a_test_narrowed_a_value_to_is_tried_as_a_value_it_holds(
    tested: str, examples: dict[str, list[Any]] | None, witness: int
) -> None:
    """A test's constants are tried after the examples given and before any draw, and kept
    through a later test on a tool's argument set, which names none. No draw of `count` is 0,
    and valgebra leaves open whether a result with `count` 0 holds an entity; 5 shrinks to no
    other constant of `(3, 5)`, so the example is the witness. A constant the narrowed set
    refuses is no candidate: eight below 0 take none of the eight places a link tries."""
    chk = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    tools = TOOLS | {"chk": read_contract({"name": "chk", "inputSchema": chk})}
    source = (
        "c1 = search(query=query)\nfor entity in c1.entities:\n"
        f"    if c1.count in {tested}:\n        if c1.count in chk.n:\n"
        "            c2 = alert(message=c1.count)\n        stop(query)\n    stop(query)\n"
        "stop(query)"
    )
    links = verify(read_program(source), tools, TASK, examples=examples).links
    found = [(link.verdict, link.counterexample) for link in links]
    assert found[-1] == ("refuted", (witness,))
    assert [link.claim for link in links][-1] == "c1.count <= alert.message"


#: Results whose `k` is "q" only where a row holds "zz", spelled as an `if`, beside a weight whose
#: set valgebra leaves open: past it valgebra's search finds no result to refute a link with.
HOLDING_ZZ: dict[str, Any] = {
    "type": "object",
    "properties": {
        "k": {"enum": ["p", "q"]},
        "weight": SPARSE,
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"xs": {"type": "array", "items": {"type": "string"}}},
                "required": ["xs"],
            },
        },
    },
    "required": ["k", "weight", "rows"],
    "if": {"properties": {"k": {"const": "p"}}},
    "else": {
        "properties": {"rows": {"contains": {"properties": {"xs": {"contains": {"const": "zz"}}}}}}
    },
}


@pytest.mark.left_open
@pytest.mark.parametrize(
    ("examples", "verdict"),
    [
        ({"it": ["zz"]}, ("refuted", ("q",))),
        (None, ("undecided", ())),
    ],
    ids=["given", "past-the-four-made"],
)
def test_an_item_is_made_of_the_examples_given_before_a_test_s_constants(
    examples: dict[str, list[Any]] | None, verdict: tuple[str, tuple[Any, ...]]
) -> None:
    """A result whose `k` is "q" holds a row holding "zz", which no row drawn holds, and past
    the weight valgebra leaves open whether one is in the belief. An item is made of four values
    at most, the examples given first, then the test's constants: with "zz" given,
    `c1.k <= usep.k` is refuted by "q" on a result made from it, and without, the first four
    constants make none."""
    usep = {"type": "object", "properties": {"k": {"const": "p"}}, "required": ["k"]}
    tools = {
        "get": read_contract(
            {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": HOLDING_ZZ}
        ),
        "usep": read_contract({"name": "usep", "inputSchema": usep}),
    }
    source = (
        "c1 = get()\nfor row in c1.rows:\n    for it in row.xs:\n"
        '        if it in ("za", "zb", "zc", "zd", "zz"):\n            u = usep(k=c1.k)\nstop(c1)'
    )
    links = verify(read_program(source), tools, read_task("t", {}, True), examples=examples).links
    assert [(link.verdict, link.counterexample) for link in links] == [verdict]


def test_a_stop_on_an_item_or_on_no_value_is_no_stop_a_task_tolerates() -> None:
    """The task tolerates a stop on any whole result of `search`, and an item is none, nor is a
    name the program never bound; a return of such a name is read from no input."""
    task = read_task(
        "count",
        {"query": {"type": "string"}},
        {"type": "integer"},
        stops={"search": True},
        reads=["query"],
    )
    stopped = "c1 = search(query=query)\nfor entity in c1.entities:\n    stop(entity)\nstop(c1)\n"
    gaps = verify(read_program(stopped), TOOLS, task).gaps
    assert [(gap.where, gap.ref, gap.tolerated) for gap in gaps] == [
        ("for:entity", "entity", False),
        ("", "c1", True),
    ]
    unbound = verify(read_program("stop(c9)\n"), TOOLS, task).gaps
    assert [(gap.ref, gap.tolerated) for gap in unbound] == [("c9", False)]
    returned = verify(read_program("return c9\n"), TOOLS, task).links
    assert [(link.claim, link.verdict) for link in returned] == [
        ("c9 is a value the program holds", "refuted"),
        ("return c9 is read from query", "refuted"),
    ]


def test_a_return_on_a_side_no_item_reaches_is_reached_on_no_execution() -> None:
    task = read_task("t", {"xs": {"type": "array", "items": {"enum": ["b", "c"]}}}, True)
    source = 'for x in xs:\n    if x in ("a",):\n        return x\nreturn xs\n'
    assert verify(read_program(source), TOOLS, task).returns == ("",)


#: A loop whose body makes no call, inside one whose body acts after it.
AFTER_A_QUIET_LOOP = (
    'for x in xs:\n    for y in xs:\n        if y in ("a",):\n            stop(y)\n'
    "    c1 = notify(name=x)\nreturn xs\n"
)


@pytest.mark.parametrize(
    ("source", "links"),
    [
        (
            "for x in xs:\n    c1 = ship(name=x)\nreturn xs\n",
            [("for:x", "ship is a tool", "refuted"), ("", "return xs <= goal", "proven")],
        ),
        (
            AFTER_A_QUIET_LOOP,
            [
                ("for:x", "x <= notify.name", "proven"),
                ("for:x", "notify.name is read after every call before it that may act", "refuted"),
                ("", "return xs <= goal", "proven"),
            ],
        ),
    ],
    ids=["a-tool-the-library-lacks", "after-a-loop-that-makes-no-call"],
)
def test_a_body_may_act_by_any_call_it_makes_at_any_depth(
    source: str, links: list[tuple[str, str, str]]
) -> None:
    """A body may act by a call to a tool no contract names, and by a call after a loop inside
    it that makes none: its second iteration reads a value held before its act."""
    names = {"type": "array", "items": NAME}
    task = read_task("t", {"xs": names}, True, fresh={"notify": ["name"]})
    checked = verify(read_program(source), TOOLS, task)
    assert [(link.where, link.claim, link.verdict) for link in checked.links] == links


@pytest.mark.left_open
def test_a_field_an_item_may_lack_is_refuted_by_one_drawn_where_valgebra_leaves_it_open() -> None:
    """Past a weight whose set valgebra leaves open, so is whether every entity holds an `id`; an
    entity drawn without one refutes the link, and names the key it lacks."""
    entity = {
        "type": "object",
        "properties": {"name": NAME, "id": {"type": "string"}, "weight": SPARSE},
        "required": ["name", "weight"],
    }
    search = read_contract(
        {
            "name": "search",
            "inputSchema": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"entities": {"type": "array", "items": entity}},
                "required": ["entities"],
            },
        }
    )
    source = (
        "c1 = search(query=query)\nfor entity in c1.entities:\n    c2 = notify(name=entity.id)\n"
    )
    source += "stop(c1)"
    checked = verify(read_program(source), {**TOOLS, "search": search}, TASK)
    assert [(link.claim, link.verdict) for link in checked.links][1] == (
        "entity.id is a value the program holds",
        "refuted",
    )
    assert checked.lacking == {1: ("id",)}


def test_a_link_on_an_item_s_field_it_may_lack_names_the_key_its_item_lacks() -> None:
    checked = verify(read_program(LOOP.replace("name=entity.name", "name=entity.id")), TOOLS, TASK)
    assert [(link.claim, link.verdict) for link in checked.links][1] == (
        "entity.id is a value the program holds",
        "refuted",
    )
    assert checked.lacking == {1: ("id",)}


@pytest.mark.parametrize("field", ["entity.id", "c1.count"])
@pytest.mark.parametrize("held", [0, 1], ids=["no-policy", "a-policy"])
def test_a_loop_s_hints_name_its_own_links_where_a_policy_walks_it_silently_first(
    field: str, held: int
) -> None:
    """A policy's states are walked to a fixpoint over a body before its links are recorded, and
    a hint names a link by its index: each names the link it was made for, the second loop's as
    the first's, whose hints the walk holds when the second is walked."""
    policy = read_policy({"name": "nothing bad", "initial": "start", "bad": [], "transitions": []})
    body = f"for entity in c1.entities:\n    c2 = notify(name={field})\n"
    source = f"c1 = search(query=query)\n{body}{body}return c1.count"
    checked = verify(read_program(source), TOOLS, TASK, policies=[policy] * held)
    hinted = set(checked.lacking) if field == "entity.id" else set(checked.apart)
    # A field the item may lack is a link on the read and one on the call it is passed to.
    assert hinted == ({1, 3} if field == "entity.id" else {1, 2})
    assert {checked.links[at].claim for at in hinted} == {
        "entity.id is a value the program holds"
        if field == "entity.id"
        else "c1.count <= notify.name"
    }


def test_a_side_holding_null_alone_is_reached() -> None:
    """A test narrowing an input to null leaves a value on that side: null is a value."""
    task = read_task("t", {"x": {"type": ["null", "string"]}}, True)
    checked = verify(read_program("if x in (None,):\n    return x\nreturn x\n"), TOOLS, task)
    assert checked.returns == ("then", "else")


def test_a_case_of_a_result_holding_null_alone_reaches_the_side_null_takes() -> None:
    """A result that may be null, split at null by a guard: the null case reaches the test's
    side holding null, and the other case the side that does not."""
    peek = read_contract(
        {
            "name": "peek",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": ["null", "object"]},
        }
    )
    split = read_policy(
        {
            "name": "split at null",
            "initial": "s",
            "bad": [],
            "transitions": [{"from": "s", "tool": "peek", "result": {"type": "null"}, "to": "s"}],
        }
    )
    source = "c1 = peek()\nif c1 in (None,):\n    return c1\nreturn c1\n"
    task = read_task("t", {}, True)
    checked = verify(read_program(source), {"peek": peek}, task, policies=[split])
    assert checked.returns == ("case:c1:0.then", "case:c1:1.else")


def _listed_array(output: dict[str, Any]) -> Any:
    """Return the slot of the field `xs` of a result shaped by ``output``."""
    contract = read_contract(
        {"name": "t", "inputSchema": {"type": "object"}, "outputSchema": output}
    )
    return contract.result("xs")


def test_an_array_of_listed_places_has_no_item_slot() -> None:
    record = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    places = {"type": "array", "prefixItems": [{"type": "string"}], "items": record}
    output = {"type": "object", "properties": {"xs": places}, "required": ["xs"]}
    assert item_slots(_listed_array(output)) == ()


def test_an_item_a_reference_defines_is_read_against_the_result_s_root() -> None:
    record = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    output = {
        "type": "object",
        "$defs": {"it": record},
        "properties": {"xs": {"type": "array", "items": {"$ref": "#/$defs/it"}}},
        "required": ["xs"],
    }
    assert [slot.path for slot in item_slots(_listed_array(output))] == [
        ("xs", "[]"),
        ("xs", "[]", "a"),
    ]


def test_an_array_a_reference_defines_has_the_item_slots_of_the_array_it_names() -> None:
    record = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    output = {
        "type": "object",
        "$defs": {"listed": {"type": "array", "items": record}},
        "properties": {"xs": {"$ref": "#/$defs/listed"}},
        "required": ["xs"],
    }
    assert [slot.path for slot in item_slots(_listed_array(output))] == [
        ("xs", "[]"),
        ("xs", "[]", "a"),
    ]


def test_a_record_holding_a_loop_s_item_is_refuted_only_by_a_record_its_values_carry() -> None:
    """`use` refuses `v9` twice, which the product of its arguments' sets holds; the item is
    read in the items the walk read, which may hold more than the array's, and no record the
    values carry is drawn, so the record is left undecided."""
    tens = {"enum": [f"v{i}" for i in range(10)]}
    get = read_contract(
        {
            "name": "get",
            "inputSchema": {"type": "object"},
            "outputSchema": {
                "type": "object",
                "properties": {"xs": {"type": "array", "items": tens}},
                "required": ["xs"],
            },
        }
    )
    twice = {"properties": {"a": {"const": "v9"}, "b": {"const": "v9"}}, "required": ["a", "b"]}
    use = read_contract(
        {
            "name": "use",
            "inputSchema": {
                "type": "object",
                "properties": {"a": tens, "b": tens},
                "required": ["a", "b"],
                "not": twice,
            },
        }
    )
    task = read_task("t", {"y": tens}, True)
    source = "r = get()\nfor x in r.xs:\n    u = use(a=x, b=y)\nstop(r)"
    links = verify(read_program(source), {"get": get, "use": use}, task).links
    assert [(link.verdict, link.counterexample) for link in links if link.claim == RECORD] == [
        ("undecided", ())
    ]


#: A result whose `x` decides its items and its rows' items: "a" alone for 1, "b" for 2.
PAIRED: dict[str, Any] = {
    "type": "object",
    "properties": {
        "x": {"enum": [1, 2]},
        "items": {"type": "array", "items": {"enum": ["a", "b"]}},
        "others": {"type": "array", "items": {"enum": [1, 2]}},
        "rows": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"items": {"type": "array", "items": {"enum": ["a", "b"]}}},
                "required": ["items"],
            },
        },
    },
    "required": ["x", "items", "others", "rows"],
    "oneOf": [
        {
            "properties": {
                "x": {"const": n},
                "items": {"items": {"const": item}},
                "rows": {"items": {"properties": {"items": {"items": {"const": item}}}}},
            }
        }
        for n, item in ((1, "a"), (2, "b"))
    ],
}


def _paired() -> dict[str, Contract]:
    """Return `get`, of a `PAIRED` result, and four tools each refusing what an `x` of 2 holds.

    `fx` takes `x` 1, `fa` the item "a", `f` an `a` and `b` a result holds together, and `g`,
    called with `y` "k", a result whose `x` is 1.
    """

    def taking(name: str, properties: dict[str, Any], **rest: Any) -> Contract:
        schema = {"type": "object", "properties": properties, "required": list(properties)}
        return read_contract({"name": name, "inputSchema": schema | rest})

    together = [
        {"properties": {"a": {"const": n}, "b": {"const": t}}} for n, t in ((1, "a"), (2, "b"))
    ]
    one = {"properties": {"r": {"properties": {"x": {"const": 1}}}}}
    get = {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": PAIRED}
    return {
        "get": read_contract(get),
        "fx": taking("fx", {"x": {"const": 1}}),
        "fa": taking("fa", {"b": {"const": "a"}}),
        "f": taking("f", {"a": {"enum": [1, 2]}, "b": {"enum": ["a", "b"]}}, anyOf=together),
        "g": taking(
            "g",
            {"r": {"type": "object"}, "y": {"type": "string"}},
            anyOf=[one, {"properties": {"y": {"const": "z"}}}],
        ),
    }


#: Each `PAIRED` result with at most one item in each of its arrays but `others`.
PAIRED_MEMBERS: list[dict[str, Any]] = [
    {"x": x, "items": items, "others": others, "rows": rows}
    for x, item in ((1, "a"), (2, "b"))
    for items in ([], [item])
    for others in ([], [1, 2])
    for rows in ([], [{"items": [item]}])
]
F_RECORD = "the arguments of f <= its input schema"
G_RECORD = "the arguments of g <= its input schema"


@pytest.mark.parametrize(
    ("program", "claim", "verdict", "found"),
    [
        # A test on the item narrows its holder, `c1`, to a result holding an item "a": `x` 1.
        ('if it in ("a",):\n        u = fx(x=c1.x)', "c1.x <= fx.x", "proven", ()),
        ("u = fx(x=c1.x)", "c1.x <= fx.x", "refuted", (2,)),
        # So does one on an item of an item of the holder.
        (
            (
                "for row in c1.rows:\n        for y in row.items:\n"
                '            if y in ("a",):\n                u = fx(x=c1.x)'
            ),
            "c1.x <= fx.x",
            "proven",
            (),
        ),
        # A test on the holder narrows what the item is read in, so its refutation stands.
        ("if c1.x in (2,):\n        u = fa(b=it)", "it <= fa.b", "refuted", ("b",)),
        # A record reading the item and its holder is one value's: no result holds `x` 1 with
        # an item "b", nor 2 with "a", and the schemas list every record, so it is proven. One
        # reading another result's field is two values'.
        ("u = f(a=c1.x, b=it)", F_RECORD, "proven", ()),
        ("u = f(a=c0.x, b=it)", F_RECORD, "refuted", ({"a": 2, "b": "a"},)),
        # A proof read off the holder stands beside a test on an item of another array.
        (
            (
                "if c1.x in (1,):\n        for o in c1.others:\n"
                "            if o in (1,):\n                u = fa(b=it)"
            ),
            "it <= fa.b",
            "proven",
            (),
        ),
    ],
    ids=[
        "holder-under-an-item-test",
        "holder-untested",
        "holder-under-a-nested-item-test",
        "item-under-a-holder-test",
        "item-and-holder-in-a-record",
        "item-and-another-result-in-a-record",
        "a-proof-beside-another-array-s-test",
    ],
)
def test_a_link_on_an_item_or_its_holder_reads_the_tests_on_both(
    program: str, claim: str, verdict: str, found: tuple[Any, ...]
) -> None:
    """An item and its holder are one value: the holder holds, in the array the loop reads, an
    item of the item's belief (Bertoli et al. 2006, Def. 3.4), so a test on either narrows
    both. A link is proven where every such value meets it, and a witness is one a run meets:
    the runs over every pair of small results break exactly where a link is refuted, and one
    breaking run holds each witness (Clarke et al. 2000, §4.2)."""
    source = f"c0 = get()\nc1 = get()\nfor it in c1.items:\n    {program}\nstop(c1)"
    tools = _paired()
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task).links
    assert [(link.verdict, link.counterexample) for link in links if link.claim == claim] == [
        (verdict, found)
    ]
    held = []
    for first, second in itertools.product(PAIRED_MEMBERS, repeat=2):
        calls = {"get": iter((first, second)).__next__} | dict.fromkeys(
            ["fx", "fa", "f", "g"], dict
        )
        if run(read_program(source), tools, task, {}, calls).why is not None:
            # What the program holds where it breaks: `c1.x`, each item, and each record.
            held += [second["x"], *second["items"]]
            held += [{"a": one["x"], "b": it} for one in (first, second) for it in second["items"]]
    assert bool(held) == (verdict == "refuted")
    assert all(witness in held for witness in found)


#: A result whose `k` is "p" only where no item of `xs` is 2.
TWOS = {
    "type": "object",
    "properties": {
        "k": {"enum": ["p", "q"]},
        "xs": {"type": "array", "items": {"enum": [1, 2, 3]}},
    },
    "required": ["k", "xs"],
    "oneOf": [
        {"properties": {"k": {"const": "p"}, "xs": {"items": {"enum": [1, 3]}}}},
        {"properties": {"k": {"const": "q"}}},
    ],
}


def test_two_tests_on_one_item_narrow_its_holder_by_the_item_they_leave_together() -> None:
    """`in (1, 2)` then `in (2, 3)` leave the item 2, so its holder holds a 2 and its `k` is
    "q": the holder is met with the item's belief whole (Bertoli et al. 2006, Def. 3.4). Met
    test by test, it would hold an item in (1, 2) and one in (2, 3), as `[1, 3]` does with `k`
    "p", on which no run reaches the call."""
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": TWOS})
    use = read_contract(
        {
            "name": "use",
            "inputSchema": {
                "type": "object",
                "properties": {"k": {"const": "q"}},
                "required": ["k"],
            },
        }
    )
    tools = {"get": get, "use": use}
    source = (
        "c1 = get()\nfor it in c1.xs:\n    if it in (1, 2):\n        if it in (2, 3):\n"
        "            u = use(k=c1.k)\nstop(c1)"
    )
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task).links
    assert [
        (link.verdict, link.counterexample) for link in links if link.claim == "c1.k <= use.k"
    ] == [("proven", ())]
    assert get.returns is not None
    outside = {"k": "p", "xs": [1, 3]}
    by_test = [complement(verifier._lacking(("xs",), listed(kept))) for kept in ([1, 2], [2, 3])]
    assert intersection(get.returns, *by_test).is_valid(outside)
    whole = complement(verifier._lacking(("xs",), listed([2])))
    assert not intersection(get.returns, whole).is_valid(outside)
    for k, xs in itertools.product(("p", "q"), ([1, 3], [3, 1], [2], [1, 2, 3])):
        value = {"k": k, "xs": xs}
        if get.returns.is_valid(value):
            calls = {"get": lambda value=value: value, "use": dict}
            assert run(read_program(source), tools, task, {}, calls).why is None


def _repeating(item: Any) -> dict[str, Any]:
    """Return the arrays that hold ``item`` twice and repeat no item: none, which valgebra
    leaves open."""
    return {"uniqueItems": True, "contains": {"const": item}, "minContains": 2}


#: `TWOS`'s tie spelled as "if `k` is "p", `xs` holds no 2".
TWOS_IF = {key: value for key, value in TWOS.items() if key != "oneOf"} | {
    "if": {"properties": {"k": {"const": "p"}}},
    "then": {"properties": {"xs": {"not": {"contains": {"const": 2}}}}},
}
#: No `k` is "p", which valgebra leaves open.
TWOS_OPEN = TWOS_IF | {"then": {"properties": {"xs": _repeating(2)}}}


def _refusing(name: str, a: str, b: int) -> Contract:
    """Return a tool taking a `k` as `a` and an item as `b`, refusing `a` with `b`."""
    schema = {
        "type": "object",
        "properties": {"a": {"enum": ["p", "q"]}, "b": {"enum": [1, 2, 3]}},
        "required": ["a", "b"],
        "not": {"properties": {"a": {"const": a}, "b": {"const": b}}},
    }
    return read_contract({"name": name, "inputSchema": schema})


@pytest.mark.parametrize(
    ("schema", "refused", "examples", "verdict", "found"),
    [
        (TWOS, ("p", 2), None, "proven", ()),
        (TWOS_IF, ("p", 2), None, "proven", ()),
        pytest.param(TWOS_OPEN, ("p", 2), None, "undecided", (), marks=pytest.mark.left_open),
        (TWOS, ("q", 3), {"it": [1, 1, 2]}, "refuted", ({"a": "q", "b": 3},)),
    ],
    ids=["no-result-carries-it", "none-by-an-if", "left-open", "past-the-examples"],
)
def test_a_record_of_listed_arguments_is_asked_record_by_record(
    schema: dict[str, Any],
    refused: tuple[str, int],
    examples: dict[str, list[Any]] | None,
    verdict: str,
    found: tuple[Any, ...],
) -> None:
    """Each argument of `pick(a=c1.k, b=it)` lists its values, so the call makes one of six
    records. The one `pick` refuses is no call's where valgebra proves no result holds that `k`
    and that item, so the link is proven; a witness where it proves one does, though the three
    candidates tried first miss it; and open where valgebra decides neither (Clarke et al.
    2000, §4.2). A run breaks exactly where the link is refuted, on the witness."""
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": schema})
    tools = {"get": get, "pick": _refusing("pick", *refused)}
    source = "c1 = get()\nfor it in c1.xs:\n    u = pick(a=c1.k, b=it)\nstop(c1)"
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task, examples=examples).links
    claim = "the arguments of pick <= its input schema"
    assert [(link.verdict, link.counterexample) for link in links if link.claim == claim] == [
        (verdict, found)
    ]
    assert get.returns is not None
    witnesses = []
    for k, xs in itertools.product(("p", "q"), ([1], [2], [3], [1, 2, 3])):
        value = {"k": k, "xs": xs}
        if get.returns.is_valid(value):
            calls = {"get": lambda value=value: value, "pick": dict}
            if run(read_program(source), tools, task, {}, calls).why is not None:
                witnesses.append({"a": k, "b": refused[1]} if refused[1] in xs else None)
    assert bool(witnesses) == (verdict == "refuted")
    assert all(witness in found for witness in witnesses)


def test_a_holder_s_field_under_a_test_on_its_item_is_refuted_by_a_value_made() -> None:
    """Under `it in (2,)`, `c1` holds a 2, so its `k` is "q": `usep`, taking "p", is refuted by
    "q", which a result `{"k": "q", "xs": [2]}` made and checked by membership holds."""
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": TWOS})
    usep = read_contract(
        {
            "name": "usep",
            "inputSchema": {
                "type": "object",
                "properties": {"k": {"const": "p"}},
                "required": ["k"],
            },
        }
    )
    tools = {"get": get, "usep": usep}
    source = "c1 = get()\nfor it in c1.xs:\n    if it in (2,):\n        u = usep(k=c1.k)\nstop(c1)"
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task).links
    assert [
        (link.verdict, link.counterexample) for link in links if link.claim == "c1.k <= usep.k"
    ] == [("refuted", ("q",))]
    calls = {"get": lambda: {"k": "q", "xs": [2]}, "usep": dict}
    assert run(read_program(source), tools, task, {}, calls).why is not None


@pytest.mark.parametrize(
    ("path", "value", "holding"),
    [
        ((), [1, 2], True),
        ((), [1, 3], False),
        ((), [], False),
        ((), "2", False),
        (("xs",), {"xs": [2]}, True),
        (("xs",), {"xs": [3]}, False),
        (("xs",), {"ys": [2]}, False),
        (("xs",), {"xs": 2}, False),
        (("xs",), [2], False),
        (("xs",), None, False),
        (("rows", "xs"), {"rows": {"xs": [3, 2]}}, True),
        (("rows", "xs"), {"rows": [{"xs": [2]}]}, False),
        (("rows", "xs"), {"rows": "xs"}, False),
    ],
)
def test_a_value_lacks_an_item_where_no_array_at_its_path_holds_one(
    path: tuple[str, ...], value: Any, *, holding: bool
) -> None:
    """`_lacking` denotes the values holding at ``path`` no array with an item of the set, a
    value that is no object on the way among them: its complement holds only the objects
    whose path leads to such an array."""
    lacking = verifier._lacking(path, listed([2]))
    assert lacking.is_valid(value) == (not holding)
    assert complement(lacking).is_valid(value) == holding


def _nested(xs: dict[str, Any], item: Any = 2) -> dict[str, Any]:
    """Return results whose rows hold `xs`, and none where `k` is "p", beside a weight whose set
    valgebra leaves open, and so each question on a result."""
    rows = {
        "type": "array",
        "items": {"type": "object", "properties": {"xs": xs}, "required": ["xs"]},
    }
    return {
        "type": "object",
        "properties": {"k": {"enum": ["p", "q"]}, "weight": SPARSE, "rows": rows},
        "required": ["k", "weight", "rows"],
        "if": {"properties": {"k": {"const": "p"}}},
        "then": {"properties": {"rows": {"items": {"properties": {"xs": _repeating(item)}}}}},
    }


ONES = {"type": "array", "items": {"enum": [1, 2, 3]}}


@pytest.mark.left_open
@pytest.mark.parametrize(
    ("xs", "item", "value"),
    [
        (ONES, 2, {"k": "q", "weight": 0.3, "rows": [{"xs": [2]}]}),
        (ONES | {"contains": {"const": 3}}, 2, {"k": "q", "weight": 0.3, "rows": [{"xs": [2, 3]}]}),
        (
            {"type": "array", "items": {"type": "string"}},
            "zz",
            {"k": "q", "weight": 0.3, "rows": [{"xs": ["zz"]}]},
        ),
        (
            ONES | {"minItems": 2, "maxItems": 2},
            2,
            {"k": "q", "weight": 0.3, "rows": [{"xs": [2, 1]}]},
        ),
    ],
    ids=["any-row", "row-holding-a-3", "an-item-no-draw-holds", "row-of-two-items"],
)
def test_a_holder_of_a_tested_item_s_holder_is_refuted_by_a_value_built_from_the_item_out(
    xs: dict[str, Any], item: Any, value: dict[str, Any]
) -> None:
    """Under `it in (item,)`, `c1` holds a row holding the item, so its `k` is "q". valgebra
    leaves that open as `_nested` spells it, so the witness "q" stands on a result made from
    the item out, each level placed in its holder's array beside the items it had, and checked
    by membership (Clarke et al. 2000, §4.2): a row of `[2]` alone does not hold a 3, no
    row drawn holds "zz", so the row is made of the test's constant, and a row of two items
    holds the item in place of its first. `row`'s own link is proven, as each row holds the item."""
    get = read_contract(
        {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": _nested(xs, item)}
    )
    taking = {
        "type": "object",
        "properties": {"xs": {"type": "array", "contains": {"const": item}}},
    }
    tools = {
        "get": get,
        "usep": read_contract(
            {
                "name": "usep",
                "inputSchema": {
                    "type": "object",
                    "properties": {"k": {"const": "p"}},
                    "required": ["k"],
                },
            }
        ),
        "two": read_contract(
            {
                "name": "two",
                "inputSchema": {
                    "type": "object",
                    "properties": {"r": taking},
                    "required": ["r"],
                },
            }
        ),
    }
    source = (
        "c1 = get()\nfor row in c1.rows:\n    for it in row.xs:\n"
        f"        if it in ({item!r},):\n"
        "            u = usep(k=c1.k)\n            v = two(r=row)\nstop(c1)"
    )
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task).links
    claims = ("c1.k <= usep.k", "row <= two.r")
    assert [(link.verdict, link.counterexample) for link in links if link.claim in claims] == [
        ("refuted", ("q",)),
        ("proven", ()),
    ]
    assert get.returns is not None
    assert get.returns.is_valid(value)
    calls = {"get": lambda: value, "usep": dict, "two": dict}
    assert run(read_program(source), tools, task, {}, calls).why is not None


@pytest.mark.left_open
def test_a_record_of_a_holder_built_from_its_item_and_another_result_reads_each_apart() -> None:
    """`c1` and `s` are two values, each asked for itself: under `it in ("zz",)`, `c1` is built
    from the item out, as no value drawn holds "zz", and its `k` is "q", and `s` holds a `b` of
    1, so the record `pair` refuses is a witness, as a run shows. Asked as one, `c1` would be
    read with no item placed, which valgebra leaves open as `_nested` spells it. The value
    built keeps the `id` of the value drawn it is built on, beside the `k` placed on it."""
    held = _nested({"type": "array", "items": {"type": "string"}}, "zz")
    held["properties"]["id"] = {"type": "string"}
    held["required"].append("id")
    get = {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": held}
    one = {"type": "object", "properties": {"b": {"enum": [1, 2]}}, "required": ["b"]}
    other = {"name": "other", "inputSchema": {"type": "object"}, "outputSchema": one}
    refused = {"properties": {"a": {"const": "q"}, "b": {"const": 1}}, "required": ["a", "b"]}
    taken = {"a": {"enum": ["p", "q"]}, "b": {"enum": [1, 2]}}
    pair = {"name": "pair", "inputSchema": {"type": "object", "properties": taken, "not": refused}}
    tools = {"get": read_contract(get), "other": read_contract(other), "pair": read_contract(pair)}
    source = (
        "c1 = get()\ns = other()\nfor row in c1.rows:\n    for it in row.xs:\n"
        '        if it in ("zz",):\n            u = pair(a=c1.k, b=s.b)\nstop(c1)'
    )
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task).links
    claim = "the arguments of pair <= its input schema"
    assert [(link.verdict, link.counterexample) for link in links if link.claim == claim] == [
        ("refuted", ({"a": "q", "b": 1},))
    ]
    value = {"id": "c_1", "k": "q", "weight": 0.3, "rows": [{"xs": ["zz"]}]}
    calls = {"get": lambda: value, "other": lambda: {"b": 1}, "pair": dict}
    (broken,) = run(read_program(source), tools, task, {}, calls).broken
    assert broken.startswith("pair refuses its arguments")


@pytest.mark.left_open
def test_an_item_a_test_on_its_field_narrowed_is_built_into_its_holder() -> None:
    """Under `it.n in (2,)`, `c1` holds an item whose `n` is 2, so its `k` is "q", which
    valgebra leaves open beside a weight whose set it does: the witness "q" stands on a result
    built from the item, as every item read from the holder is (`_inner`)."""
    item = {"type": "object", "properties": {"n": {"enum": [1, 2, 3]}}, "required": ["n"]}
    schema = {
        "type": "object",
        "properties": {
            "k": {"enum": ["p", "q"]},
            "weight": SPARSE,
            "xs": {"type": "array", "items": item},
        },
        "required": ["k", "weight", "xs"],
        "if": {"properties": {"k": {"const": "p"}}},
        "then": {"properties": {"xs": {"not": {"contains": {"properties": {"n": {"const": 2}}}}}}},
    }
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": schema})
    usep = read_contract(
        {
            "name": "usep",
            "inputSchema": {
                "type": "object",
                "properties": {"k": {"const": "p"}},
                "required": ["k"],
            },
        }
    )
    tools = {"get": get, "usep": usep}
    source = (
        "c1 = get()\nfor it in c1.xs:\n    if it.n in (2,):\n        u = usep(k=c1.k)\nstop(c1)"
    )
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task).links
    assert [(link.verdict, link.counterexample) for link in links if "usep" in link.claim] == [
        ("refuted", ("q",))
    ]
    calls = {"get": lambda: {"k": "q", "weight": 0.3, "xs": [{"n": 2}]}, "usep": dict}
    assert run(read_program(source), tools, task, {}, calls).why is not None


#: Results whose `x` is 2 only where they hold no item.
EMPTIED = {
    "type": "object",
    "properties": {"x": {"enum": [1, 2]}, "items": {"type": "array", "items": {"enum": ["a"]}}},
    "required": ["x", "items"],
    "oneOf": [
        {"properties": {"x": {"const": 1}, "items": {"minItems": 1}}},
        {"properties": {"x": {"const": 2}, "items": {"maxItems": 0}}},
    ],
}


def test_a_holder_in_its_loop_s_body_holds_an_item_though_no_test_narrowed_it() -> None:
    """A loop's body runs on an item, so `c1` holds one there, and its `x` is 1: `fx`, taking
    `x` 1, is proven of `c1.x`, which a result with no item, `x` 2, never reaches (Bertoli et
    al. 2006, Def. 3.4)."""
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": EMPTIED})
    tools = {"get": get, "fx": _paired()["fx"]}
    source = "c1 = get()\nfor it in c1.items:\n    u = fx(x=c1.x)\nstop(c1)"
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task).links
    assert [(link.verdict, link.counterexample) for link in links if "fx" in link.claim] == [
        ("proven", ())
    ]
    for value in ({"x": 1, "items": ["a"]}, {"x": 2, "items": []}):
        calls = {"get": lambda value=value: value, "fx": dict}
        assert run(read_program(source), tools, task, {}, calls).why is None


#: Rows whose `k` is never "p", which valgebra leaves open (`_repeating`).
TIED_ROW = {
    "type": "object",
    "properties": {"k": {"enum": ["p", "q"]}, "xs": ONES},
    "required": ["k", "xs"],
    "if": {"properties": {"k": {"const": "p"}}},
    "then": {"properties": {"xs": _repeating(2)}},
}


@pytest.mark.left_open
def test_a_value_is_templated_on_an_item_only_where_the_item_holds_a_value() -> None:
    """Under `it in (2,)`, `row` holds a 2, so its `k` is "q": no row is made with `k` "p",
    and valgebra leaves the empty set of them open. A result templated on rows of that
    set is empty too, inside every belief, so it shows nothing: the link is left open, and
    no run breaks it (Godefroid 2014, §7)."""
    rows = {"type": "array", "items": TIED_ROW}
    get = read_contract(
        {
            "name": "get",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": {"rows": rows}, "required": ["rows"]},
        }
    )
    useq = read_contract(
        {
            "name": "useq",
            "inputSchema": {
                "type": "object",
                "properties": {"k": {"const": "q"}},
                "required": ["k"],
            },
        }
    )
    tools = {"get": get, "useq": useq}
    source = (
        "c1 = get()\nfor row in c1.rows:\n    for it in row.xs:\n        if it in (2,):\n"
        "            u = useq(k=row.k)\nstop(c1)"
    )
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task).links
    assert [(link.verdict, link.counterexample) for link in links if "useq" in link.claim] == [
        ("undecided", ())
    ]
    assert get.returns is not None
    for k, xs in itertools.product(("p", "q"), ([1], [2], [1, 2, 3])):
        value = {"rows": [{"k": k, "xs": xs}]}
        if get.returns.is_valid(value):
            calls = {"get": lambda value=value: value, "useq": dict}
            assert run(read_program(source), tools, task, {}, calls).why is None


#: Where a return stands under tests on a `PAIRED` result's item and on its holder.
UNDER = "for:it.then.then"


@pytest.mark.parametrize(
    ("body", "where", "tested"),
    [
        (
            'if it in ("a",):\n        if c1.x in (2,):\n            return c1\n        stop(c1)',
            UNDER,
            ("c1.x", "it"),
        ),
        (
            'if it in ("a",):\n        if c1.x in (1,):\n            return c1\n        stop(c1)',
            UNDER,
            (),
        ),
        (
            'if c1.x in (2,):\n        if it in ("a",):\n            return c1\n        stop(c1)',
            UNDER,
            ("c1.x", "it"),
        ),
        (
            'if c1.x in (1,):\n        if it in ("a",):\n            return c1\n        stop(c1)',
            UNDER,
            (),
        ),
        ('if it in ("a",):\n        return c1', "for:it.then", ()),
        (
            (
                "for row in c1.rows:\n        for y in row.items:\n"
                '            if y in ("a",):\n                if c1.x in (2,):\n'
                "                    return c1\n                stop(c1)\n"
                "            stop(c1)\n        stop(c1)"
            ),
            "for:it.for:row.for:y.then.then",
            ("c1.x", "y"),
        ),
        (
            (
                "for row in c1.rows:\n        for y in row.items:\n"
                '            if y in ("a",):\n                if c1.x in (1,):\n'
                "                    return c1\n                stop(c1)\n"
                "            stop(c1)\n        stop(c1)"
            ),
            "for:it.for:row.for:y.then.then",
            (),
        ),
        (
            (
                'if it in ("a",):\n        for o in c1.others:\n            if o in (1,):\n'
                "                return c1\n            stop(c1)\n        stop(c1)"
            ),
            "for:it.then.for:o.then",
            (),
        ),
    ],
    ids=[
        "item-then-holder-apart",
        "item-then-holder-together",
        "holder-then-item-apart",
        "holder-then-item-together",
        "item-alone",
        "nested-item-apart",
        "nested-item-together",
        "two-items-of-one-holder",
    ],
)
def test_a_return_counts_where_valgebra_proves_a_value_meets_every_test_on_the_way(
    body: str, where: str, tested: tuple[str, ...]
) -> None:
    """That some run returns is an existential claim, which a belief holding more values than
    any run establishes nowhere (Godefroid 2014, §7). An item and its holder are read as one
    value, so a return under tests on both counts where valgebra proves a value of the
    holder's belief holds an item meeting the item's, two items of one holder among them, and
    is reached on no execution where it proves none does: the note names every test on the
    way. A return counted is one some run reaches, and where every run stops the program is
    not weak (Cimatti et al. 2003, Def. 2.10)."""
    source = f"c1 = get()\nfor it in c1.items:\n    {body}\n    stop(c1)\nstop(c1)\n"
    program = read_program(source)
    tools = _paired()
    task = read_task("t", {}, True, stops={"get": PAIRED})
    checked = verify(program, tools, task)
    reached = not tested
    assert checked.weak == reached
    assert checked.returns == ((where,) if reached else ())
    assert checked.unproven == ()
    assert checked.unreached == (() if reached else (Unreached(where, "c1", tested),))
    noted = [note for note in critique(source, tools, task).notes if note.startswith("unreached")]
    said = (
        f"unreached: return c1 (at {where}); valgebra proves no value meets the tests of "
        f"{', '.join(tested)} on the way, so no execution returns there"
    )
    assert noted == [said] * (not reached)
    outcomes = {
        run(program, tools, task, {}, {"get": lambda value=value: value}).outcome
        for value in PAIRED_MEMBERS
    }
    assert ("returned" in outcomes) == reached


def test_a_return_under_a_second_value_no_test_admits_is_unreached_past_one_shown() -> None:
    """A value shown meets the test on `c1`, and valgebra proves no value meets the one on `c2`:
    every value narrowed is read, so the return is unreached."""
    source = (
        "c1 = get()\nc2 = get()\nif c1.x in (1,):\n    if c2.x in (3,):\n        return c1\n"
        "    stop(c1)\nstop(c1)\n"
    )
    task = read_task("t", {}, True, stops={"get": PAIRED})
    checked = verify(read_program(source), _paired(), task)
    assert (checked.weak, checked.returns) == (False, ())
    assert checked.unreached == (Unreached("then.then", "c1", ("c2.x",)),)


@pytest.mark.left_open
def test_a_holder_valgebra_leaves_open_is_read_with_its_item() -> None:
    """Under `it in ("zz",)` and `c1.k in ("q",)`, valgebra leaves `c1`'s belief open as an `if`
    spells it beside a weight it leaves open, and no value drawn holds "zz"; `c1` holds the item, so
    it is read with it, and the item is proven held by a result built from it: the return is
    reached."""
    strings = {"type": "array", "items": {"type": "string"}}
    held = {
        "type": "object",
        "properties": {"k": {"enum": ["p", "q"]}, "xs": strings, "weight": SPARSE},
        "required": ["k", "xs", "weight"],
        "if": {"properties": {"k": {"const": "p"}}},
        "then": {"properties": {"xs": {"not": {"contains": {"const": "zz"}}}}},
    }
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": held})
    source = (
        'c1 = get()\nfor it in c1.xs:\n    if it in ("zz",):\n        if c1.k in ("q",):\n'
        "            return c1\n        stop(c1)\n    stop(c1)\nstop(c1)\n"
    )
    task = read_task("t", {}, True, stops={"get": held})
    checked = verify(read_program(source), {"get": get}, task)
    assert (checked.returns, checked.unproven, checked.unreached) == (
        ("for:it.then.then",),
        (),
        (),
    )
    value = {"k": "q", "xs": ["zz"], "weight": 0.3}
    assert run(read_program(source), {"get": get}, task, {}, {"get": lambda: value}).outcome == (
        "returned"
    )


@pytest.mark.left_open
def test_a_holder_templated_on_a_value_drawn_holds_an_item_no_value_made_shows() -> None:
    """Under `it.k in ("zz",)` no value is made for the item, which valgebra proves held, and
    `c1`'s belief holding such an item is one valgebra leaves open beside a weight whose set it
    does. A value drawn for `c1`, its `xs` any array of such items, is one valgebra proves
    inside, its `mode` "q" and its weight among the fields kept: the return is reached
    (`_Walk.built`)."""
    item = {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]}
    zz = {"properties": {"k": {"const": "zz"}}}
    held = {
        "type": "object",
        "properties": {
            "mode": {"enum": ["p", "q"]},
            "xs": {"type": "array", "items": item},
            "weight": SPARSE,
        },
        "required": ["mode", "xs", "weight"],
        "if": {"properties": {"mode": {"const": "p"}}},
        "then": {"properties": {"xs": {"not": {"contains": zz}}}},
    }
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": held})
    source = (
        'c1 = get()\nfor it in c1.xs:\n    if it.k in ("zz",):\n        return c1\n    stop(c1)\n'
    )
    source += "stop(c1)\n"
    task = read_task("t", {}, True, stops={"get": held})
    checked = verify(read_program(source), {"get": get}, task)
    assert (checked.returns, checked.unproven, checked.weak) == (("for:it.then",), (), True)
    value = {"mode": "q", "xs": [{"k": "zz"}], "weight": 0.3}
    ran = run(read_program(source), {"get": get}, task, {}, {"get": lambda: value})
    assert ran.outcome == "returned"


#: A result whose `mode` "strict" leaves each group's `xs` in "a", "b" and "c", which no
#: item's own set reads: a question on an item of a group is asked of each holder in turn.
_STRICT = {
    "type": "object",
    "properties": {
        "mode": {"enum": ["strict", "loose"]},
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "flag": {"enum": ["on", "off"]},
                    "xs": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["flag", "xs"],
            },
        },
    },
    "required": ["mode", "groups"],
    "if": {"properties": {"mode": {"const": "strict"}}},
    "then": {
        "properties": {
            "groups": {"items": {"properties": {"xs": {"items": {"enum": ["a", "b", "c"]}}}}}
        }
    },
}


def test_a_holder_is_asked_its_tested_fields_first_and_never_with_the_item_asked_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`use(x=it)` is left open by the item's set, so it is asked of `c1`, then of `c0`. Each
    holder is asked its tested fields first, without its items; its items only where that
    leaves the question open, never the item asked for, so `c1` is read holding a "c" for `j`
    alone; and nothing once valgebra answers "subset" (`_Walk.asked`, `_Walk.belief`)."""
    asked, belief, inside = verifier._Walk.asked, verifier._Walk.belief, verifier.inside
    frames: list[tuple[str, str | None, list[tuple[Any, ...]]]] = []
    stack: list[tuple[str, str | None, list[tuple[Any, ...]]]] = []

    def framed(
        self: Any,
        env: Any,
        variable: str,
        question: Any,
        answer: Any,
        now: Any = None,
        skip: Any = None,
    ) -> str:
        stack.append((variable, skip, []))
        frames.append(stack[-1])
        try:
            return asked(self, env, variable, question, answer, now, skip)
        finally:
            stack.pop()

    def believed(self: Any, env: Any, variable: str, **read: Any) -> Any:
        found = belief(self, env, variable, **read)
        if stack and stack[-1][0] == variable:
            # The walk reads `items` as a truth value, and so does the record.
            stack[-1][2].append((bool(read.get("items", True)), read.get("skip"), found))
        return found

    def answered(values: Any, question: Any) -> str:
        answer = inside(values, question)
        if stack:
            stack[-1][2].append((answer,))
        return answer

    monkeypatch.setattr(verifier._Walk, "asked", framed)
    monkeypatch.setattr(verifier._Walk, "belief", believed)
    monkeypatch.setattr(verifier, "inside", answered)
    lines = [
        "c0 = get()",
        'if c0.mode in ("strict",):',
        "    for g in c0.groups:",
        "        for c1 in c0.groups:",
        '            if c1.flag in ("on",):',
        "                for j in c1.xs:",
        '                    if j in ("c",):',
        "                        for it in c1.xs:",
        '                            if it in ("a", "zz"):',
        "                                c2 = use(x=it)",
        "stop(c0)",
    ]
    tools = {
        "get": read_contract(
            {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": _STRICT}
        ),
        "use": read_contract(
            {
                "name": "use",
                "inputSchema": {
                    "type": "object",
                    "properties": {"x": {"enum": ["a", "b", "c"]}},
                    "required": ["x"],
                },
            }
        ),
    }
    checked = verify(read_program("\n".join(lines) + "\n"), tools, read_task("t", {}, True))
    assert [(link.claim, link.verdict) for link in checked.links] == [("it <= use.x", "proven")]
    read = {(variable, skip): steps for variable, skip, steps in frames}
    assert ("subset",) in read["c0", "c1"]
    assert [(items, skip) for items, skip, _ in (s for s in read["c1", "it"] if len(s) == 3)] == [
        (False, None),
        (True, "it"),
        (True, "it"),
    ]
    for variable, skip, steps in frames:
        beliefs = [step for step in steps if len(step) == 3]
        assert all(without == skip for items, without, _ in beliefs if items)
        assert variable not in {"c0", "c1"} or beliefs[0][0] is False
        assert ("subset",) not in steps or steps.index(("subset",)) == len(steps) - 1
        for _, without, found in beliefs:
            if without == "it":
                one_c, one_b = {"flag": "on", "xs": ["c"]}, {"flag": "on", "xs": ["b"]}
                assert (found.is_valid(one_c), found.is_valid(one_b)) == (True, False)


def test_a_return_a_policy_s_silent_walk_reads_is_left_as_the_walk_leaves_it() -> None:
    """A policy walks a loop's body silently to a fixpoint before it is read aloud, under the
    beliefs the walk reads it under: the return is unreached there as the walk leaves it."""
    source = (
        'c1 = get()\nfor it in c1.items:\n    if it in ("a",):\n        if c1.x in (2,):\n'
        "            return c1\n        stop(c1)\n    stop(c1)\nstop(c1)\n"
    )
    anywhere = read_policy(
        {
            "name": "anywhere",
            "initial": "s",
            "bad": [],
            "transitions": [{"from": "s", "tool": "get", "to": "s"}],
        }
    )
    task = read_task("t", {}, True, stops={"get": PAIRED})
    checked = verify(read_program(source), _paired(), task, policies=[anywhere])
    assert (checked.weak, checked.returns, checked.unproven) == (False, (), ())
    assert checked.unreached == (Unreached(UNDER, "c1", ("c1.x", "it")),)


def test_a_record_the_candidates_asked_is_not_asked_again_by_the_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`f(a=c1.x, b=it)` lists eight records, four of which `f` refuses: valgebra is asked of
    each once, those the candidates tried first among them (`_Walk.once`)."""
    asked = []
    built = verifier._Walk.built

    def counted(self: Any, placed: Any, env: Any, now: Any) -> str:
        asked.append(repr(sorted(placed.items())))
        return built(self, placed, env, now)

    monkeypatch.setattr(verifier._Walk, "built", counted)
    source = "c1 = get()\nfor it in c1.items:\n    u = f(a=c1.x, b=it)\nstop(c1)"
    links = verify(read_program(source), _paired(), read_task("t", {}, True)).links
    assert [link.verdict for link in links if link.claim == F_RECORD] == ["proven"]
    assert len(asked) == len(set(asked)) == 4


def test_a_holder_asked_for_an_item_holds_it_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The item asked for is placed in its holder's array, met with its own belief, so the
    holder's belief is read without it: read with it, the question names one item twice."""
    read: list[bool] = []
    asking: list[None] = []
    built, carrying = verifier._Walk.built, verifier._Walk.carrying

    def asked(self: Any, *placed: Any) -> str:
        asking.append(None)
        try:
            return built(self, *placed)
        finally:
            asking.pop()

    def carried(self: Any, env: Any, variable: str, meet: Any, skip: Any = None) -> Any:
        belief = carrying(self, env, variable, meet, skip)
        if asking and variable == "c1" and not isinstance(skip, str):
            read.append(belief is meet)
        return belief

    monkeypatch.setattr(verifier._Walk, "built", asked)
    monkeypatch.setattr(verifier._Walk, "carrying", carried)
    source = "c1 = get()\nfor it in c1.items:\n    u = f(a=c1.x, b=it)\nstop(c1)"
    verify(read_program(source), _paired(), read_task("t", {}, True))
    assert read
    assert all(read)


def test_a_value_given_whole_twice_is_tried_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """`h(a=it, b=it)` refuses an item read twice, so the listing asks of records placing one
    item whole twice: the value given whole is the one tried, once, and made once
    (`_Walk.made`)."""
    made = verifier._Walk.made
    kept: list[tuple[Any, ...]] = []

    def counted(
        self: Any, variable: str, held: Any, belief: Any, given: Any, found: Any
    ) -> tuple[Any, ...]:
        values = made(self, variable, held, belief, given, found)
        if any(not path for path, _ in given):
            kept.append(values)
        return values

    monkeypatch.setattr(verifier._Walk, "made", counted)
    apart = [
        {"properties": {"a": {"const": one}, "b": {"const": other}}}
        for one, other in (("a", "b"), ("b", "a"))
    ]
    both = {"type": "object", "properties": {"a": {"enum": ["a", "b"]}, "b": {"enum": ["a", "b"]}}}
    h = read_contract({"name": "h", "inputSchema": both | {"required": ["a", "b"], "anyOf": apart}})
    source = "c1 = get()\nfor it in c1.items:\n    u = h(a=it, b=it)\nstop(c1)"
    links = verify(read_program(source), {**_paired(), "h": h}, read_task("t", {}, True)).links
    claim = "the arguments of h <= its input schema"
    assert [link.verdict for link in links if link.claim == claim] == ["refuted"]
    assert kept
    assert all(len(values) == 1 for values in kept)


def test_a_record_of_an_item_and_its_holder_no_schema_lists_is_refuted_by_one_value() -> None:
    """Under the tests `c1.id` is "x" and the item "y": no schema lists a string, but valgebra
    proves a result with that `id` holding that item, so the record `f` refuses is a witness,
    as a run shows."""
    held = {
        "type": "object",
        "properties": {
            "id": {"type": "string"},
            "xs": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["id", "xs"],
    }
    get = {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": held}
    refused = {"properties": {"a": {"const": "x"}, "b": {"const": "y"}}, "required": ["a", "b"]}
    taken = {"a": {"type": "string"}, "b": {"type": "string"}}
    f = {"name": "f", "inputSchema": {"type": "object", "properties": taken, "not": refused}}
    tools = {"get": read_contract(get), "f": read_contract(f)}
    source = (
        'c1 = get()\nfor it in c1.xs:\n    if it in ("y",):\n        if c1.id in ("x",):\n'
        "            u = f(a=c1.id, b=it)\nstop(c1)"
    )
    task = read_task("t", {}, True)
    links = verify(read_program(source), tools, task).links
    claim = "the arguments of f <= its input schema"
    assert [(link.verdict, link.counterexample) for link in links if link.claim == claim] == [
        ("refuted", ({"a": "x", "b": "y"},))
    ]
    calls = {"get": lambda: {"id": "x", "xs": ["y"]}, "f": dict}
    (broken,) = run(read_program(source), tools, task, {}, calls).broken
    assert broken.startswith("f refuses its arguments")


#: Two results whose `x` decides their items, as `PAIRED`'s does, listed whole.
PAIRED_LISTED = [{"x": 1, "items": ["a"]}, {"x": 2, "items": ["b"]}]


@pytest.mark.parametrize("tested", [True, False], ids=["under-an-item-test", "untested"])
def test_a_record_holding_a_tested_item_s_holder_is_refuted_off_the_product_by_no_value(
    *, tested: bool
) -> None:
    """Untested, valgebra refutes the record of `c1`'s set and "k" for `g`, by the result with `x`
    2. Under the test on the item, `c1`'s belief holds the result with `x` 1 alone, so the
    record is no witness: the link is proven, and no run breaks it."""
    listed = {
        "type": "object",
        "properties": {
            "x": {"enum": [1, 2]},
            "items": {"type": "array", "items": {"enum": ["a", "b"]}},
        },
        "required": ["x", "items"],
        "enum": PAIRED_LISTED,
    }
    get = {"name": "get", "inputSchema": {"type": "object"}, "outputSchema": listed}
    tools = _paired() | {"get": read_contract(get)}
    call = 'u = g(r=c1, y="k")'
    body = f'if it in ("a",):\n        {call}' if tested else call
    source = f"c1 = get()\nfor it in c1.items:\n    {body}\nstop(c1)"
    task = read_task("t", {}, True)
    (link,) = [
        link for link in verify(read_program(source), tools, task).links if link.claim == G_RECORD
    ]
    found = () if tested else ({"r": PAIRED_LISTED[1], "y": "k"},)
    assert (link.verdict, link.counterexample) == ("proven" if tested else "refuted", found)
    for result in PAIRED_LISTED:
        calls = {"get": lambda result=result: result, "g": dict}
        ran = run(read_program(source), tools, task, {}, calls)
        assert (ran.why is None) == (tested or result["x"] == 1)


def test_an_item_s_record_given_in_another_key_order_is_tried_once() -> None:
    """Where `r.n` is 1 every item of `r.rs` has `t` "x", and an item may lack `k`. The examples
    give the item one record no item takes there, `t` "y", spelled in four key orders, and then
    `{"t": "x"}`: the four are one record, tried once, so the walk reaches the fifth within the
    records it tries for an item, and it is the witness that `x.k` may be absent."""
    item = {
        "type": "object",
        "properties": {"t": {"enum": ["x", "y"]}, "k": {"type": "string"}},
        "required": ["t"],
    }
    tools = {
        "get": read_contract(
            {
                "name": "get",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {"n": {"enum": [1, 2]}, "rs": {"type": "array", "items": item}},
                    "required": ["n", "rs"],
                    "if": {"properties": {"n": {"const": 1}}},
                    "then": {
                        "properties": {"rs": {"items": {"properties": {"t": {"const": "x"}}}}}
                    },
                },
                "annotations": {"readOnlyHint": True},
            }
        ),
        "use": read_contract(
            {
                "name": "use",
                "inputSchema": {
                    "type": "object",
                    "properties": {"tag": {"type": "string"}},
                    "required": ["tag"],
                },
                "outputSchema": {"type": "object", "properties": {}},
            }
        ),
    }
    source = "r = get()\nif r.n in (1,):\n    for x in r.rs:\n        u = use(tag=x.k)\nstop(r)"
    spelled = itertools.permutations([("t", "y"), ("a", 1), ("b", 2)])
    examples = {"x": [*(dict(order) for order in itertools.islice(spelled, 4)), {"t": "x"}]}
    found = verify(read_program(source), tools, read_task("tag", {}, {}), examples=examples)
    assert [link for link in found.links if link.verdict != "proven"] == [
        Link("then.for:x", "x.k is a value the program holds", "refuted", ({"t": "x"},))
    ]


@pytest.mark.left_open
def test_an_item_named_as_its_holder_reads_the_outer_holder_as_the_program_holds_it() -> None:
    """Where `r.n` is 1, every `k` of every `ys` item of every `rs` item lies in [7, 8] on two
    multiples, which leaves 7.7. The inner loop's item takes its holder's name, and the body
    tests `r.n` to 1 before it passes `x.k` to `use`, which takes 7.7 alone: `r` is read as the
    program holds it there, tested, so no value but 7.7 stands as a counterexample, though
    valgebra leaves the inclusion open."""
    inner = {"type": "object", "properties": {"k": {"type": "number"}}, "required": ["k"]}
    outer = {
        "type": "object",
        "properties": {"ys": {"type": "array", "items": inner}},
        "required": ["ys"],
    }
    both = {"allOf": [{"multipleOf": 0.7}, {"multipleOf": 1.1}], "minimum": 7, "maximum": 8}
    tools = {
        "get": read_contract(
            {
                "name": "get",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "n": {"enum": [1, 2]},
                        "rs": {"type": "array", "items": outer},
                    },
                    "required": ["n", "rs"],
                    "if": {"properties": {"n": {"const": 1}}},
                    "then": {
                        "properties": {
                            "rs": {
                                "items": {
                                    "properties": {"ys": {"items": {"properties": {"k": both}}}}
                                }
                            }
                        }
                    },
                },
                "annotations": {"readOnlyHint": True},
            }
        ),
        "use": read_contract(
            {
                "name": "use",
                "inputSchema": {
                    "type": "object",
                    "properties": {"tag": {"const": 7.7}},
                    "required": ["tag"],
                },
                "outputSchema": {"type": "object", "properties": {}},
            }
        ),
    }
    source = (
        "r = get()\nfor x in r.rs:\n    for x in x.ys:\n        if r.n in (1,):\n"
        "            u = use(tag=x.k)\nstop(r)"
    )
    found = verify(read_program(source), tools, read_task("tag", {}, {}))
    [link] = [link for link in found.links if link.claim == "x.k <= use.tag"]
    assert link.verdict != "refuted"
    assert link.counterexample == ()


def test_a_null_item_is_the_witness_where_a_loop_passes_items_for_a_string() -> None:
    """`get` lists strings and nulls, and `use` takes a string: the loop passes each item to
    it, and an array holding a null is one `get` may return, so the null is the witness."""
    tools = {
        "get": read_contract(
            {
                "name": "get",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {"rs": {"type": "array", "items": {"type": ["string", "null"]}}},
                    "required": ["rs"],
                },
                "annotations": {"readOnlyHint": True},
            }
        ),
        "use": read_contract(
            {
                "name": "use",
                "inputSchema": {
                    "type": "object",
                    "properties": {"tag": {"type": "string"}},
                    "required": ["tag"],
                },
                "outputSchema": {"type": "object", "properties": {}},
            }
        ),
    }
    source = "r = get()\nfor x in r.rs:\n    u = use(tag=x)\nstop(r)"
    found = verify(read_program(source), tools, read_task("tag", {}, {}))
    assert [link for link in found.links if link.verdict != "proven"] == [
        Link("for:x", "x <= use.tag", "refuted", (None,))
    ]


#: A number on two multiples within [7, 8]: 7.7 alone, which the sampler draws no value of and
#: valgebra proves inside it, though it leaves open whether the set holds any value at all.
TWO_MULTIPLES = {
    "type": "number",
    "allOf": [{"multipleOf": 0.7}, {"multipleOf": 1.1}],
    "minimum": 7,
    "maximum": 8,
}


@pytest.mark.parametrize(
    "given",
    [
        [{"w": 7.7, "rs": []}],
        [*({"w": float(w), "rs": []} for w in range(1, 5)), {"w": 7.7, "rs": []}],
    ],
    ids=["one in the set", "past four outside it"],
)
@pytest.mark.left_open
def test_an_array_s_holder_is_templated_on_a_value_given_for_it_inside_its_set(
    given: list[dict[str, Any]],
) -> None:
    """`get` returns `w` on two multiples, which leaves valgebra the emptiness of its result
    open, and lists records whose `k` `use` may refuse. A record of the result given in its
    set, after any number given outside it, is the template the array of such records is
    placed in, so `x.k` is refuted with a witness."""
    item = {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]}
    tools = {
        "get": read_contract(
            {
                "name": "get",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {"w": TWO_MULTIPLES, "rs": {"type": "array", "items": item}},
                    "required": ["w", "rs"],
                },
                "annotations": {"readOnlyHint": True},
            }
        ),
        "use": read_contract(
            {
                "name": "use",
                "inputSchema": {
                    "type": "object",
                    "properties": {"tag": {"type": "string", "pattern": "^t"}},
                    "required": ["tag"],
                },
                "outputSchema": {"type": "object", "properties": {}},
            }
        ),
    }
    source = "r = get()\nfor x in r.rs:\n    u = use(tag=x.k)\nstop(r)"
    found = verify(read_program(source), tools, read_task("tag", {}, {}), examples={"r": given})
    assert [link for link in found.links if link.verdict != "proven"] == [
        Link("for:x", "x.k <= use.tag", "refuted", ("",))
    ]


def test_a_record_holding_an_item_valgebra_leaves_open_is_refuted_by_the_item_itself() -> None:
    """`use` takes an array of more than two items with the flag alone, and `it` is an array of
    items all apart: valgebra leaves open whether the record lies inside the input set, and
    whether one array is such an item. The item tried is the witness, as membership shows it."""
    apart = {"type": "array", "uniqueItems": True}
    record = {"type": "object", "properties": {"xs": {"type": "array", "items": apart}}}
    use = read_contract(
        {
            "name": "use",
            "inputSchema": {
                "type": "object",
                "properties": {"x": {}, "f": {"type": "boolean"}},
                "required": ["x", "f"],
                "anyOf": [
                    {"properties": {"x": {"type": "array", "maxItems": 2}}},
                    {"properties": {"f": {"const": True}}},
                ],
            },
        }
    )
    task = read_task("t", {"r": record | {"required": ["xs"]}}, {})
    source = "for it in r.xs:\n    u = use(x=it, f=False)\nstop(r)"
    links = verify(read_program(source, inputs=["r"]), {"use": use}, task).links
    (link,) = [link for link in links if link.verdict != "proven"]
    assert (link.claim, link.verdict) == (RECORD, "refuted")
    ((item, flag),) = [tuple(one.values()) for one in link.counterexample]
    assert len(item) > 2
    assert flag is False


def test_an_input_s_template_is_drawn_through_the_task_s_definitions() -> None:
    """The task's inputs are one object schema, and `r`'s `w` refers into its `$defs`: a
    multiple of 0.3 that is none of 0.6, which valgebra leaves open whether any value meets, and
    `r` lists records whose `k` `use` may refuse. `r` is drawn through the task's definitions,
    and the value drawn is the template the array of such records is placed in, so `x.k` is
    refuted with a witness."""
    item = {"type": "object", "properties": {"k": {"type": "string"}}, "required": ["k"]}
    inputs = {
        "type": "object",
        "$defs": {"sparse": SPARSE},
        "properties": {
            "r": {
                "type": "object",
                "properties": {
                    "w": {"$ref": "#/$defs/sparse"},
                    "rs": {"type": "array", "items": item},
                },
                "required": ["w", "rs"],
            }
        },
        "required": ["r"],
    }
    use = read_contract(
        {
            "name": "use",
            "inputSchema": {
                "type": "object",
                "properties": {"tag": {"type": "string", "pattern": "^t"}},
                "required": ["tag"],
            },
            "outputSchema": {"type": "object", "properties": {}},
        }
    )
    source = "for x in r.rs:\n    u = use(tag=x.k)\nstop(r)"
    found = verify(read_program(source, inputs=["r"]), {"use": use}, read_task("tag", inputs, {}))
    assert [link for link in found.links if link.verdict != "proven"] == [
        Link("for:x", "x.k <= use.tag", "refuted", ("",))
    ]


STRINGS = {"type": "array", "items": {"type": "string"}}
NAMED = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
TWO_IDS = {"type": "object", "properties": {"id": {"enum": ["a", "b"]}}, "required": ["id"]}
#: A destructive booking tried in each iteration, the handler running on into the next.
TRIED = (
    "c1 = retry(get())\n"
    "for it in c1.xs:\n"
    "    try:\n"
    "        c2 = book(id={argument})\n"
    "    except ToolError:\n"
    "        pass\n"
    "{after}return c1\n"
)
#: The same booking made once more after the loop.
AFTER = "try:\n    c3 = book(id=c1.id)\nexcept ToolError:\n    return c1\n"
ANY_OBJECT = read_task("hold", {}, {"type": "object"})


def _booking(holder: dict[str, Any]) -> dict[str, Contract]:
    held = {
        "type": "object",
        "properties": {"id": {"type": "string"}, "xs": holder},
        "required": ["id", "xs"],
    }
    get = {
        "name": "get",
        "inputSchema": {"type": "object"},
        "outputSchema": held,
        "annotations": {"readOnlyHint": True},
    }
    book = {
        "name": "book",
        "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}},
        "outputSchema": {"type": "object"},
        "annotations": {"destructiveHint": True},
    }
    return {contract.name: contract for contract in (read_contract(get), read_contract(book))}


def _retried(holder: dict[str, Any], source: str, **checked: Any) -> list[Link]:
    found = verify(read_program(source), _booking(holder), ANY_OBJECT, errors=True, **checked)
    return [link for link in found.links if link.claim == "book may be retried"]


def _booked(holder: dict[str, Any], source: str, items: list[Any]) -> list[dict[str, Any]]:
    """Return each booking a run over ``items`` makes, every one answering with an error."""
    made: list[dict[str, Any]] = []

    def book(**arguments: Any) -> Any:
        made.append(arguments)
        message = "timed out after the booking was written"
        raise ToolError(message)

    tools = {"get": lambda: {"id": "bk_1", "xs": items}, "book": book}
    run(read_program(source), _booking(holder), ANY_OBJECT, {}, tools)
    return made


@pytest.mark.parametrize(
    ("holder", "argument", "verdict"),
    [
        (STRINGS, "c1.id", "refuted"),
        pytest.param(
            {"type": "array", "items": {"enum": ["a", "b"]}},
            "it",
            "refuted",
            marks=pytest.mark.left_open,
        ),
        ({"type": "array", "items": NAMED}, "it.id", "refuted"),
        ({"type": "array", "items": NAMED, "uniqueItems": True}, "it.id", "undecided"),
        ({"type": "array", "items": TWO_IDS, "uniqueItems": True}, "it.id", "undecided"),
        ({**STRINGS, "uniqueItems": True}, "it", None),
        ({**STRINGS, "maxItems": 1}, "c1.id", None),
    ],
    ids=[
        "the holder's field",
        "an item of two values",
        "a field of an item",
        "a field of a unique item",
        "a field of a unique item of two values",
        "a unique item",
        "one item at most",
    ],
)
def test_an_attempt_whose_handler_runs_out_comes_before_the_next_iteration_s_call(
    holder: dict[str, Any], argument: str, verdict: str | None
) -> None:
    # A call on the same arguments is the same operation wherever it is written (Mansoor et
    # al. 2026, §4.5): the next iteration repeats the attempt where its arguments may be equal.
    source = TRIED.format(argument=argument, after="")
    found = _retried(holder, source)
    assert [(link.where, link.verdict) for link in found] == (
        [] if verdict is None else [("for:it", verdict)]
    )
    if verdict == "refuted":
        (witness,) = found[0].counterexample
        booked = _booked(holder, source, witness)
        assert len(booked) == 2
        assert booked[0] == booked[1]
    if verdict == "undecided":
        assert found[0].counterexample == ()


#: A second call in the body of `TRIED`'s loop, whose handler runs out too.
TRIED_AGAIN = "    try:\n        c3 = {call}\n    except ToolError:\n        pass\n"
#: A booking whose handler runs out, written at the depth of a test's side or a loop's body.
TRIED_BELOW = (
    "        try:\n            c2 = book(id=c1.id)\n        except ToolError:\n            pass\n"
)


@pytest.mark.parametrize(
    ("statement", "where"),
    [('    if it == "a":\n', "for:it.then"), ("    for jt in c1.one:\n", "for:it.for:jt")],
    ids=["in-one-side-of-a-test", "in-a-loop-of-one-item-at-most"],
)
def test_an_attempt_whose_handler_runs_out_at_any_depth_comes_before_the_next_iteration(
    statement: str, where: str
) -> None:
    """The booking's handler runs out in one side of a test, or in a loop that runs once at
    most: the next iteration of the outer loop books `c1.id` again after it."""
    tools = _booking(STRINGS)
    held = {
        "type": "object",
        "properties": {"id": {"type": "string"}, "xs": STRINGS, "one": {**STRINGS, "maxItems": 1}},
        "required": ["id", "xs", "one"],
    }
    get = {
        "name": "get",
        "inputSchema": {"type": "object"},
        "outputSchema": held,
        "annotations": {"readOnlyHint": True},
    }
    tools["get"] = read_contract(get)
    source = f"c1 = retry(get())\nfor it in c1.xs:\n{statement}{TRIED_BELOW}return c1\n"
    found = verify(read_program(source), tools, ANY_OBJECT, errors=True).links
    retried = [link for link in found if link.claim == "book may be retried"]
    assert [(link.where, link.verdict) for link in retried] == [(where, "refuted")]


def test_a_unique_array_witnessing_two_iterations_is_built_of_the_seed_s_draws() -> None:
    """The item's pattern names no value, so its slot's members are the one value drawn for it,
    and the second item of a unique array comes from the slot's first draws on the seed's
    stream: two verifications on one seed show the same array, on which the run books the
    holder's id twice."""
    coded = {
        "type": "array",
        "items": {"type": "string", "pattern": "^x[0-9]{6}$"},
        "uniqueItems": True,
    }
    source = TRIED.format(argument="c1.id", after="")
    shown = []
    for _ in range(2):
        (link,) = _retried(coded, source, seed=0)
        assert (link.where, link.verdict) == ("for:it", "refuted")
        (witness,) = link.counterexample
        shown.append(witness)
    assert shown[0] == shown[1]
    assert len(set(shown[0])) == len(shown[0]) == 2
    assert _booked(coded, source, shown[0]) == [{"id": "bk_1"}] * 2


@pytest.mark.left_open
def test_an_array_holding_a_value_no_draw_names_is_witnessed_by_the_examples_given() -> None:
    """The array holds "x123456", which neither the item's slot's members nor its draws name,
    so only an example given for `it` builds an array the program may hold repeating the
    booking."""
    held = {"type": "array", "items": {"type": "string"}, "contains": {"const": "x123456"}}
    source = TRIED.format(argument="it", after="")
    (bare,) = _retried(held, source)
    assert (bare.where, bare.verdict, bare.counterexample) == ("for:it", "undecided", ())
    (given,) = _retried(held, source, examples={"it": ["x123456"]})
    assert (given.where, given.verdict) == ("for:it", "refuted")
    assert given.counterexample == (["x123456", "x123456"],)
    assert _booked(held, source, ["x123456", "x123456"]) == [{"id": "x123456"}] * 2


def test_an_example_is_tried_once_and_one_outside_the_item_s_set_not_at_all() -> None:
    """A unique array repeats the booking of `c1.id` on two items apart: "q" given four times is
    one value, and 1 is no string, so the array pairs "q" with the slot's first member rather
    than stopping at four values tried."""
    unique = {**STRINGS, "uniqueItems": True}
    source = TRIED.format(argument="c1.id", after="")
    (link,) = _retried(unique, source, examples={"it": ["q", 1, "q", "q", "q"]})
    assert (link.where, link.verdict) == ("for:it", "refuted")
    (witness,) = link.counterexample
    assert witness[0] == "q"
    assert len(set(witness)) == len(witness) == 2
    assert _booked(unique, source, witness) == [{"id": "bk_1"}] * 2


def test_each_loop_and_equality_its_calls_read_is_witnessed_by_an_array_of_its_own() -> None:
    """In a unique array two items' ids are never equal, so no array repeats `book(id=it.id)`,
    while two items repeat `file(id=c1.id)`: each question is answered for itself."""
    unique = {"type": "array", "items": NAMED, "uniqueItems": True}
    tools = _booking(unique)
    file = {
        "name": "file",
        "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}},
        "outputSchema": {"type": "object"},
        "annotations": {"destructiveHint": True},
    }
    tools["file"] = read_contract(file)
    source = TRIED.format(argument="it.id", after="").replace(
        "        pass\n", "        pass\n" + TRIED_AGAIN.format(call="file(id=c1.id)")
    )
    found = verify(read_program(source), tools, ANY_OBJECT, errors=True).links
    retried = {link.claim: link for link in found if link.claim.endswith("may be retried")}
    assert (
        retried["book may be retried"].verdict,
        retried["book may be retried"].counterexample,
    ) == (
        "undecided",
        (),
    )
    filed = retried["file may be retried"]
    assert filed.verdict == "refuted"
    (witness,) = filed.counterexample
    assert len(witness) == len({item["id"] for item in witness}) == 2


def test_an_array_witnessing_a_loop_is_built_once_for_every_call_that_asks_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two bookings of `c1.id` in the body each outlive their iteration, and the next
    iteration's two bookings are checked against both: the array is built once."""
    tried = verifier._tried
    built: list[str] = []

    def counted(given: Any, slot: Any, seed: int) -> Any:
        built.append(str(slot.schema))
        return tried(given, slot, seed)

    monkeypatch.setattr(verifier, "_tried", counted)
    source = TRIED.format(argument="c1.id", after="").replace(
        "        pass\n", "        pass\n" + TRIED_AGAIN.format(call="book(id=c1.id)")
    )
    found = _retried(STRINGS, source)
    assert [(link.where, link.verdict) for link in found] == [
        ("for:it", "refuted"),
        ("for:it.error:book", "refuted"),
        ("for:it", "refuted"),
    ]
    assert len(built) == 1


def test_an_idempotent_booking_repeated_across_iterations_is_proven_with_no_array() -> None:
    """The next iteration repeats the booking on two items, but the tool is idempotent: the
    link is proven, resting on the annotation, and shows no array."""
    tools = _booking(STRINGS)
    tools["book"] = replace(tools["book"], idempotent=True)
    source = TRIED.format(argument="c1.id", after="")
    found = verify(read_program(source), tools, ANY_OBJECT, errors=True).links
    (link,) = [link for link in found if link.claim == "book may be retried"]
    assert (link.where, link.verdict, link.counterexample) == ("for:it", "proven", ())


@pytest.mark.left_open
def test_an_item_of_two_values_is_refuted_on_the_array_repeating_one() -> None:
    (link,) = _retried(
        {"type": "array", "items": {"enum": ["a", "b"]}}, TRIED.format(argument="it", after="")
    )
    assert link.counterexample == (["a", "a"],)


def test_an_attempt_a_loop_leaves_comes_before_what_follows_it_where_an_item_was_read() -> None:
    source = TRIED.format(argument="c1.id", after=AFTER)
    assert [(link.where, link.verdict) for link in _retried(STRINGS, source)] == [
        ("for:it", "refuted"),
        ("", "refuted"),
    ]
    # An array valgebra proves empty runs no iteration, so no attempt comes before the call.
    assert _retried({**STRINGS, "maxItems": 0}, source) == []
    # Where the loop's sides hold two policy states, only the side an item ran on reads it.
    booked = read_policy(
        {
            "name": "booked",
            "initial": "start",
            "bad": [],
            "transitions": [{"from": "start", "tool": "book", "to": "booked"}],
        }
    )
    found = _retried(STRINGS, source, policies=[booked])
    assert [(link.where, link.verdict) for link in found] == [
        ("for:it", "refuted"),
        ("items:it", "refuted"),
    ]


def test_an_inner_loop_repeats_a_call_on_the_outer_item_and_two_outer_items_do_not() -> None:
    source = (
        "c1 = retry(get())\n"
        "for it in c1.xs:\n"
        "    for jt in c1.xs:\n"
        "        try:\n"
        "            c2 = book(id=it)\n"
        "        except ToolError:\n"
        "            pass\n"
        "return c1\n"
    )
    unique = {**STRINGS, "uniqueItems": True}
    (link,) = _retried(unique, source)
    assert (link.where, link.verdict) == ("for:it.for:jt", "refuted")
    (witness,) = link.counterexample
    assert len(set(witness)) == len(witness) == 2
    booked = _booked(unique, source, witness)
    assert booked == [{"id": witness[0]}] * 2 + [{"id": witness[1]}] * 2


def test_a_call_on_a_held_value_may_repeat_an_earlier_iteration_s_call_on_the_item() -> None:
    # The two calls read two values, so a unique array keeps them apart nowhere: only their
    # sets meet, and an array of two items alone does not make them equal, so none is shown.
    source = (
        "c1 = retry(get())\n"
        "for it in c1.xs:\n"
        '    if it == "a":\n'
        "        try:\n"
        "            c2 = book(id=it)\n"
        "        except ToolError:\n"
        "            pass\n"
        "    else:\n"
        "        try:\n"
        "            c3 = book(id=c1.id)\n"
        "        except ToolError:\n"
        "            return c1\n"
        "return c1\n"
    )
    found = _retried({**STRINGS, "uniqueItems": True}, source)
    assert [(link.where, link.verdict, link.counterexample) for link in found] == [
        ("for:it.else", "refuted", ())
    ]


def test_a_call_on_a_value_each_iteration_reads_again_may_repeat_with_no_array_shown() -> None:
    # Each iteration's `get` returns a value of its own: the two meet only as sets.
    source = TRIED.format(argument="c4.id", after="").replace(
        "    try:\n", "    c4 = retry(get())\n    try:\n", 1
    )
    found = _retried(STRINGS, source)
    assert [(link.where, link.verdict, link.counterexample) for link in found] == [
        ("for:it", "refuted", ())
    ]


def test_a_call_on_a_name_nothing_binds_may_repeat_with_no_array_shown() -> None:
    # A name the program never binds holds no value to compare, so no array shows two equal.
    found = _retried(STRINGS, TRIED.format(argument="nope", after=""))
    assert [(link.where, link.verdict, link.counterexample) for link in found] == [
        ("for:it", "refuted", ())
    ]


def test_a_call_passing_an_argument_the_attempt_did_not_may_repeat_with_no_array_shown() -> None:
    # The earlier iteration's booking had no note, the later one has: equal ids do not make
    # the two calls equal, so no array is shown, though their sets meet.
    tools = _booking(STRINGS)
    noted = {
        "name": "book",
        "inputSchema": {
            "type": "object",
            "properties": {"id": {"type": "string"}, "note": {"type": "string"}},
        },
        "outputSchema": {"type": "object"},
        "annotations": {"destructiveHint": True},
    }
    tools["book"] = read_contract(noted)
    source = (
        "c1 = retry(get())\n"
        "for it in c1.xs:\n"
        "    try:\n"
        "        c2 = book(id=c1.id)\n"
        "    except ToolError:\n"
        "        pass\n"
        "    try:\n"
        "        c3 = book(id=c1.id, note=it)\n"
        "    except ToolError:\n"
        "        return c1\n"
        "return c1\n"
    )
    found = verify(read_program(source), tools, ANY_OBJECT, errors=True).links
    retried = [link for link in found if link.claim == "book may be retried"]
    assert [(link.where, link.verdict) for link in retried] == [
        ("for:it", "refuted"),
        ("for:it.error:book", "refuted"),
        ("for:it", "refuted"),
    ]
    assert retried[2].counterexample == ()


def test_a_retry_s_note_names_the_array_two_iterations_make_the_call_alike_over() -> None:
    source = TRIED.format(argument="c1.id", after="")
    checked = critique(source, _booking(STRINGS), ANY_OBJECT, errors=True)
    assert any(
        note.startswith(
            "refuted: book may be retried (at for:it, line 4); two iterations over ['', ''] make "
            "it on equal arguments; "
        )
        for note in checked.notes
    )
