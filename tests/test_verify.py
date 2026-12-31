from __future__ import annotations

import copy
import math
import random
import re
import sys
from collections import Counter
from dataclasses import replace
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st
from open_sets import SPARSE, UNMET

from valgebra_planning import verify as verifier
from valgebra_planning._instances import Mint
from valgebra_planning._valgebra import (
    Sampler,
    Unsupported,
    Validator,
    anything,
    compile_schema,
    nothing,
)
from valgebra_planning.codemode import repair
from valgebra_planning.contracts import (
    Contract,
    Slot,
    emptiness,
    inside,
    listed,
    read_contract,
    read_postcondition,
    read_task,
    sides,
)
from valgebra_planning.critic import read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.program import (
    Block,
    Branch,
    Call,
    For,
    Next,
    Ref,
    Return,
    Stop,
    render,
    steps,
)
from valgebra_planning.run import run
from valgebra_planning.verify import (
    _NONE,
    DRAWS,
    Link,
    Tie,
    Unproven,
    Unreached,
    _meeting,
    _smaller,
    verify,
)


def _caller() -> str:
    """Return the name of the function that called the one calling this, as its source spells it.

    mutmut 3.10.0 runs a function it sweeps as a copy named for its class and itself with a
    ``__mutmut_orig`` suffix, and a mutant with ``__mutmut_`` and its number: a test counting
    callers by name reads the name the source gives under a sweep as in a plain run.
    """
    name = sys._getframe(2).f_code.co_name
    return re.sub(r"^x(?:\u01c1[^\u01c1]+\u01c1|_)(.+?)__mutmut_(?:orig|\d+)$", r"\1", name)


ORDER_ID = {"type": "string", "pattern": "^ord_[0-9]+$"}
SPECS: list[dict[str, object]] = [
    {
        "name": "find_order",
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": ORDER_ID},
            "required": ["order_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "order": {
                    "type": "object",
                    "properties": {
                        "status": {"enum": ["open", "shipped", "lost"]},
                        "total": {"type": "integer", "minimum": 0},
                    },
                    "required": ["status", "total"],
                }
            },
            "required": ["order"],
        },
    },
    {
        "name": "refund",
        "inputSchema": {
            "type": "object",
            "properties": {"order_id": ORDER_ID, "status": {"const": "shipped"}},
            "required": ["order_id", "status"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {"refund_id": {"type": "string", "pattern": "^re_"}},
            "required": ["refund_id"],
        },
    },
    {
        "name": "pay",
        "inputSchema": {
            "type": "object",
            "properties": {"card": {"type": "string"}, "iban": {"type": "string"}},
            "oneOf": [{"required": ["card"]}, {"required": ["iban"]}],
        },
    },
]
TOOLS = {contract.name: contract for contract in map(read_contract, SPECS)}
TASK = read_task("refund an order", {"order_id": ORDER_ID}, {"type": "string", "pattern": "^re_"})

FIND = Call("find_order", (("order_id", Ref("order_id")),), "c1")
STATUS = Ref("c1", ("order", "status"))
REFUND = Call("refund", (("order_id", Ref("order_id")), ("status", STATUS)), "c2")
GUARDED = Block(
    (FIND,),
    Branch(
        STATUS,
        "refund",
        "status",
        Block((REFUND,), Return(Ref("c2", ("refund_id",)))),
        Block((), Stop(STATUS)),
    ),
)


def test_a_guarded_program_is_proven_link_by_link_and_its_stop_is_a_gap() -> None:
    result = verify(GUARDED, TOOLS, TASK)
    assert result.count("proven") == 4
    assert result.count("refuted") == result.count("undecided") == 0
    assert [(gap.where, gap.ref) for gap in result.gaps] == [("else", "c1.order.status")]
    assert not result.proven


def test_the_naive_chain_is_refuted_at_the_one_binding_that_is_wrong() -> None:
    naive = Block((FIND, REFUND), Return(Ref("c2", ("refund_id",))))
    result = verify(naive, TOOLS, TASK)
    refuted = [link for link in result.links if link.verdict == "refuted"]
    assert [link.claim for link in refuted] == ["c1.order.status <= refund.status"]
    assert refuted[0].counterexample[0] in {"open", "lost"}
    assert result.count("proven") == 3


def test_an_example_given_is_tried_first() -> None:
    naive = Block((FIND, REFUND), Return(Ref("c2", ("refund_id",))))
    result = verify(naive, TOOLS, TASK, examples={"c1.order.status": ["lost"]})
    refuted = next(link for link in result.links if link.verdict == "refuted")
    assert refuted.counterexample == ("lost",)


def test_a_missing_argument_an_unknown_value_and_an_unknown_tool_are_refuted() -> None:
    program = Block(
        (
            FIND,
            Call("refund", (("order_id", Ref("order_id")),), "c2"),
            Call("ship", (), "c3"),
        ),
        Return(Ref("c1", ("order", "note"))),
    )
    claims = {
        link.claim for link in verify(program, TOOLS, TASK).links if link.verdict == "refuted"
    }
    assert claims == {
        "refund.status is bound",
        "ship is a tool",
        "c1.order.note is a value the program holds",
    }


def test_a_test_against_a_tool_or_an_argument_the_library_lacks_is_refuted() -> None:
    # A test reading no set walks neither branch, so a program whose every call and return
    # stands behind it would pass with nothing proven: the test is refuted, as a call is.
    for tool, argument, claim in (
        ("ship", "order_id", "ship is a tool"),
        ("refund", "order", "refund.order is an argument"),
    ):
        tested = Block(
            (FIND,),
            Branch(
                Ref("order_id"),
                tool,
                argument,
                Block((Call("refund", (("order_id", Ref("order_id")),), "c2"),), Return(Ref("c2"))),
                Block((), Stop(Ref("order_id"))),
            ),
        )
        links = verify(tested, TOOLS, TASK).links
        assert [(link.claim, link.verdict) for link in links if link.verdict != "proven"] == [
            (claim, "refuted")
        ]
        assert {link.where for link in links} == {""}


def test_a_stop_names_a_value_the_program_holds() -> None:
    # A stop hands back the value it names, so a field the result may lack is refuted there,
    # as at a return, and a test showing the key reads it.
    say = read_contract(
        {
            "name": "say",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"status": {"type": "string"}, "reason": {"type": "string"}},
                "required": ["status"],
                "additionalProperties": False,
            },
        }
    )
    task = read_task("say", {"t": {"type": "string"}}, True, stops={"say": True})

    def links(source: str) -> list[tuple[str, str]]:
        checked = verify(read_program(source), {"say": say}, task)
        return [(link.claim, link.verdict) for link in checked.links if link.verdict != "proven"]

    assert links("c1 = say(text=t)\nstop(c1.reason)\n") == [
        ("c1.reason is a value the program holds", "refuted")
    ]
    assert links("c1 = say(text=t)\nstop(c1.status)\n") == []
    assert links('c1 = say(text=t)\nif "reason" in c1:\n    stop(c1.reason)\nstop(c1)\n') == []


def test_a_weak_program_reaches_the_return_it_counts() -> None:
    """A return under a test no value meets is proven of no value, and makes no program weak.

    A weak solution reaches the goal on some execution (Cimatti et al. 2003, Def. 2.10): a
    status the result never takes reaches its return on none, so the program only stops.
    """
    say = read_contract(
        {
            "name": "say",
            "inputSchema": {
                "type": "object",
                "properties": {"text": {"type": "string"}},
                "required": ["text"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"status": {"enum": ["spoken", "queued"]}},
                "required": ["status"],
                "additionalProperties": False,
            },
        }
    )
    task = read_task("say", {"t": {"type": "string"}}, {"type": "string"}, stops={"say": True})
    program = 'c1 = say(text=t)\nif c1.status in ("{}",):\n    return c1.status\nstop(c1)\n'
    lost = verify(read_program(program.format("lost")), {"say": say}, task)
    assert (lost.verified, lost.weak, lost.returns) == (True, False, ())
    spoken = verify(read_program(program.format("spoken")), {"say": say}, task)
    assert (spoken.verified, spoken.weak, spoken.returns) == (True, True, ("then",))
    met = repair(lambda _: program.format("lost"), {"say": say}, task, rounds=2, accept="weak")
    assert not met.accepted


def _reading(output: dict[str, Any]) -> dict[str, Any]:
    """Return a library of one tool, `g`, taking nothing and returning ``output``."""
    spec = {"name": "g", "inputSchema": {"type": "object"}, "outputSchema": output}
    return {"g": read_contract(spec)}


#: A result holding `a`, and one holding `k`, whose one member is `"x"`, beside `v`.
HOLDING_A = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
ONE_MEMBER = {
    "type": "object",
    "properties": {"k": {"enum": ["x"]}, "v": {"type": "integer"}},
    "required": ["k", "v"],
}


@pytest.mark.parametrize(
    ("output", "program"),
    [
        (HOLDING_A, 'r = g()\nif "a" in r:\n    return r.a\nstop(r)\n'),
        (ONE_MEMBER, 'r = g()\nif r.k == "x":\n    return r.v\nstop(r)\n'),
        (ONE_MEMBER, 'r = g()\nif r.k in ("x",):\n    return r.v\nstop(r)\n'),
    ],
)
def test_a_stop_a_test_left_no_value_is_no_gap(output: dict[str, Any], program: str) -> None:
    """A stop no value reaches is no terminal state, so a program ending there is strong.

    Its belief is empty and adds nothing to the final beliefs (Bertoli et al. 2006, Thm. 3.5):
    the runner refuses a result outside its output set before any test reads it.
    """
    checked = verify(
        read_program(program), _reading(output), read_task("n", {}, {"type": "integer"})
    )
    assert (checked.proven, checked.gaps) == (True, ())


def test_a_stop_some_value_reaches_is_a_gap() -> None:
    lacking = {"type": "object", "properties": {"a": {"type": "integer"}}}
    program = 'r = g()\nif "a" in r:\n    return r.a\nstop(r)\n'
    checked = verify(
        read_program(program), _reading(lacking), read_task("n", {}, {"type": "integer"})
    )
    assert checked.verified
    assert [gap.where for gap in checked.gaps] == ["else"]


def test_a_stop_a_member_reaches_asks_no_emptiness(monkeypatch: pytest.MonkeyPatch) -> None:
    # A known member the test left in its set shows the stop is reached, so valgebra is asked
    # no emptiness of it; a set no member lies in is asked once, and its answer kept.
    asked: list[object] = []

    def counted(values: Validator[Any]) -> str:
        asked.append(values)
        return emptiness(values)

    monkeypatch.setattr(verifier, "emptiness", counted)
    monkeypatch.setattr(verifier, "_EMPTIED", {})
    lacking = {"type": "object", "properties": {"a": {"type": "integer"}}}
    program = read_program('r = g()\nif "a" in r:\n    return r.a\nstop(r)\n')
    task = read_task("n", {}, {"type": "integer"})
    checked = verify(program, _reading(lacking), task)
    assert [gap.where for gap in checked.gaps] == ["else"]
    assert asked == []
    for _ in range(2):
        checked = verify(program, _reading(HOLDING_A), task)
        assert (checked.proven, checked.gaps) == (True, ())
    assert len(asked) == 1


def test_a_stop_two_tests_leave_no_value_only_together_is_a_gap() -> None:
    # Each test narrows its own field, `k` to `"y"` and `v` to 1, and each set alone is held:
    # the record relating them is not asked, so the stop stays a gap, never a wrong proof.
    related = {
        "type": "object",
        "oneOf": [
            {"properties": {"k": {"const": "x"}, "v": {"const": 2}}, "required": ["k", "v"]},
            {"properties": {"k": {"const": "y"}, "v": {"const": 1}}, "required": ["k", "v"]},
        ],
        "properties": {"k": {"enum": ["x", "y"]}, "v": {"enum": [1, 2]}},
        "required": ["k", "v"],
    }
    program = 'r = g()\nif r.k == "x":\n    return r.v\nif r.v == 1:\n    return r.v\nstop(r)\n'
    checked = verify(
        read_program(program), _reading(related), read_task("n", {}, {"type": "integer"})
    )
    assert checked.verified
    assert [gap.where for gap in checked.gaps] == ["else.else"]


def test_a_field_a_test_shows_present_is_read_on_to_the_key_its_record_may_lack() -> None:
    # A result whose `kind` is `p` holds `a`, whose `b` is optional: under the test the read
    # passes `a` and stops at `b`, lacking on a value of `a`.
    kinded = {
        "type": "object",
        "properties": {
            "kind": {"enum": ["p", "q"]},
            "a": {"type": "object", "properties": {"b": {"type": "string"}}},
        },
        "required": ["kind"],
        "oneOf": [
            {"properties": {"kind": {"const": "p"}}, "required": ["a"]},
            {"properties": {"kind": {"const": "q"}}},
        ],
    }
    program = read_program('r = g()\nif r.kind in ("p",):\n    return r.a.b\nstop(r)\n')
    checked = verify(program, _reading(kinded), read_task("n", {}, True))
    assert [(link.claim, link.verdict, link.counterexample) for link in checked.links] == [
        ("r.a.b is a value the program holds", "refuted", ({},))
    ]


def test_a_field_valgebra_shows_a_value_lacks_is_refuted_where_no_draw_lacks_it() -> None:
    # No value drawn for the result has the `n` the test admits, so none is found lacking
    # `status`: valgebra's answer on the belief refutes the read alone.
    counted = {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "status": {"type": "string"}},
        "required": ["n"],
    }
    program = read_program("r = g()\nif r.n in (987654321,):\n    return r.status\nstop(r)\n")
    checked = verify(program, _reading(counted), read_task("n", {}, True))
    assert [(link.claim, link.verdict) for link in checked.links] == [
        ("r.status is a value the program holds", "refuted")
    ]


def test_a_record_the_input_schema_relates_is_asked_whole() -> None:
    card = read_task("pay", {"card": {"type": "string"}, "iban": {"type": "string"}}, True)
    both = Block(
        (Call("pay", (("card", Ref("card")), ("iban", Ref("iban"))), "c1"),),
        Stop(Ref("card")),
    )
    record = next(link for link in verify(both, TOOLS, card).links if "arguments" in link.claim)
    assert record.verdict == "refuted"
    assert set(record.counterexample[0]) == {"card", "iban"}
    one = Block((Call("pay", (("card", Ref("card")),), "c1"),), Stop(Ref("card")))
    record = next(link for link in verify(one, TOOLS, card).links if "arguments" in link.claim)
    assert record.verdict != "refuted"


def test_an_argument_whose_name_ends_in_a_question_mark_is_read_as_written() -> None:
    # valgebra's dict display reads `x?` as an optional `x`, which the relation never names.
    act = read_contract(
        {
            "name": "act",
            "inputSchema": {
                "type": "object",
                "properties": {"x?": {"type": "integer"}, "y": {"type": "integer"}},
                "dependentRequired": {"x?": ["y"]},
            },
        }
    )
    task = read_task("act", {"n": {"type": "integer"}}, True)
    alone = Block((Call("act", (("x?", Ref("n")),), "c1"),), Stop(Ref("n")))
    checked = verify(alone, {"act": act}, task)
    record = next(link for link in checked.links if "arguments" in link.claim)
    assert record.verdict == "refuted"
    assert set(record.counterexample[0]) == {"x?"}
    broken = run(alone, {"act": act}, task, {"n": 1}, {"act": lambda **_: {}})
    assert broken.broken == ("act refuses its arguments (y: dependentRequired)",)


def test_a_program_reads_as_python() -> None:
    assert render(GUARDED) == (
        "c1 = find_order(order_id=order_id)\n"
        "if c1.order.status in refund.status:\n"
        "    c2 = refund(order_id=order_id, status=c1.order.status)\n"
        "    return c2.refund_id\n"
        "else:\n"
        "    stop(c1.order.status)"
    )
    assert steps(GUARDED) == 3


#: Arguments `x` and `y`, with `y` the same as `x` where `x` is 1 or 2.
PAIRED = {
    "type": "object",
    "required": ["x", "y"],
    "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
    "if": {"properties": {"x": {"const": 1}}},
    "then": {"properties": {"y": {"const": 1}}},
    "else": {"properties": {"y": {"const": 2}}},
}


def _paired(output: object) -> tuple[Link, Validator]:
    """Return the argument record's link of `pair(x=r.a, y=r.b)`, and `get`'s output set."""
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": output})
    pair = read_contract({"name": "pair", "inputSchema": PAIRED})
    source = read_program("r = get()\nu = pair(x=r.a, y=r.b)\nreturn r")
    links = verify(source, {"get": get, "pair": pair}, read_task("pair", {}, True)).links
    assert get.returns is not None
    return next(link for link in links if "arguments" in link.claim), get.returns


def test_a_record_no_call_makes_is_never_a_witness() -> None:
    # `a` and `b` are equal on every result, so every call makes a record the input set holds.
    equal = {
        "type": "object",
        "required": ["a", "b"],
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "allOf": [
            {
                "oneOf": [
                    {"properties": {"a": {"const": 1}, "b": {"const": 1}}},
                    {"properties": {"a": {"const": 2}, "b": {"const": 2}}},
                ]
            }
        ],
    }
    record, _ = _paired(equal)
    assert (record.verdict, record.counterexample) == ("undecided", ())


def test_a_record_of_a_constant_and_a_field_is_never_refuted_off_the_product() -> None:
    """`b` is 1 on every result, so `pair(x=1, y=r.b)` makes the record the input set holds;
    the field's declared set is every integer, so the product holds records no call makes,
    and the link is undecided: a field is no whole value the program holds, a constant beside
    it or not."""
    one = {
        "type": "object",
        "required": ["a", "b"],
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
        "not": {"properties": {"b": {"not": {"const": 1}}}},
    }
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": one})
    pair = read_contract({"name": "pair", "inputSchema": PAIRED})
    source = read_program("r = get()\nu = pair(x=1, y=r.b)\nreturn r")
    tools, task = {"get": get, "pair": pair}, read_task("pair", {}, True)
    links = verify(source, tools, task).links
    record = next(link for link in links if "arguments" in link.claim)
    assert (record.verdict, record.counterexample) == ("undecided", ())
    calls = {"get": lambda: {"a": 0, "b": 1}, "pair": dict}
    assert run(source, tools, task, {}, calls).why is None


@pytest.mark.parametrize(("side", "verdict"), [(8, "proven"), (9, "undecided")])
def test_a_call_listing_records_up_to_the_bound_is_proven_off_its_listing(
    side: int, verdict: str
) -> None:
    """`x` and `y` are equal on every result, each listing ``side`` names, so the call makes one
    of ``side`` squared records: 64, `_RECORDS`, are read whole, and the one `pair` refuses is
    no call's; 81 are more than the listing reads, and the link is left open."""
    names = [f"s{i}" for i in range(side)]
    values = {"enum": names}
    equal = {
        "type": "object",
        "properties": {"x": values, "y": values},
        "required": ["x", "y"],
        "enum": [{"x": name, "y": name} for name in names],
    }
    refused = {"properties": {"a": {"const": "s0"}, "b": {"const": "s1"}}, "required": ["a", "b"]}
    taken = {"type": "object", "properties": {"a": values, "b": values}, "not": refused}
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": equal})
    pair = read_contract({"name": "pair", "inputSchema": taken})
    program = read_program("r = get()\nu = pair(a=r.x, b=r.y)\nreturn r")
    links = verify(program, {"get": get, "pair": pair}, read_task("pair", {}, True)).links
    record = next(link for link in links if "arguments" in link.claim)
    assert (record.verdict, record.counterexample) == (verdict, ())
    assert (side * side <= verifier._RECORDS) == (verdict == "proven")


def test_a_constant_beside_listed_fields_lists_the_constant_alone() -> None:
    """`a` takes any string, which its schema lists none of, but the call passes "k" there
    alone: with `x` and `y` equal on every result, the call makes one of four records, and the
    one `pair` refuses is no call's."""
    values = {"enum": ["s0", "s1"]}
    equal = {
        "type": "object",
        "properties": {"x": values, "y": values},
        "required": ["x", "y"],
        "enum": [{"x": "s0", "y": "s0"}, {"x": "s1", "y": "s1"}],
    }
    refused = {"properties": {"b": {"const": "s0"}, "c": {"const": "s1"}}, "required": ["b", "c"]}
    taken = {
        "type": "object",
        "properties": {"a": {"type": "string"}, "b": values, "c": values},
        "not": refused,
    }
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": equal})
    pair = read_contract({"name": "pair", "inputSchema": taken})
    program = read_program('r = get()\nu = pair(a="k", b=r.x, c=r.y)\nreturn r')
    links = verify(program, {"get": get, "pair": pair}, read_task("pair", {}, True)).links
    record = next(link for link in links if "arguments" in link.claim)
    assert (record.verdict, record.counterexample) == ("proven", ())


def test_a_record_a_call_makes_refutes_two_fields_of_one_value() -> None:
    apart = {
        "type": "object",
        "required": ["a", "b"],
        "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
    }
    record, returns = _paired(apart)
    assert record.verdict == "refuted"
    [found] = record.counterexample
    assert returns.is_valid({"a": found["x"], "b": found["y"]})


@pytest.mark.parametrize(
    ("held", "taken", "witness"),
    [
        ({"type": "string"}, {"type": "string", "minLength": 1}, ""),
        ({"type": "string", "minLength": 201}, {"type": "string", "maxLength": 200}, "x" * 201),
        ({"type": "integer", "minimum": -1000}, {"type": "integer", "minimum": 1}, 0),
        ({"const": 1e400}, {"const": 0}, math.inf),
        ({"enum": [-1e400]}, {"const": 0}, -math.inf),
        ({"const": 10**400}, {"const": 0}, 10**400),
    ],
    ids=["empty", "one-past-the-bound", "zero", "infinity", "less-infinity", "past-a-float"],
)
def test_a_witness_is_shrunk_before_it_is_shown(
    held: object, taken: object, witness: object
) -> None:
    """A drawn witness is as long as the draw: it is shrunk while it stays one the program may
    hold and outside the set it refutes, length first, so the reader sees the smallest."""
    reader = read_contract(
        {
            "name": "read",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {"type": "object", "properties": {"v": held}, "required": ["v"]},
        }
    )
    taker = read_contract(
        {
            "name": "take",
            "inputSchema": {"type": "object", "properties": {"v": taken}, "required": ["v"]},
        }
    )
    program = read_program("c1 = read()\nc2 = take(v=c1.v)\nreturn c2\n")
    links = verify(program, {"read": reader, "take": taker}, read_task("t", {}, True)).links
    (refuted,) = [link for link in links if link.claim == "c1.v <= take.v"]
    assert refuted.verdict == "refuted"
    (found,) = refuted.counterexample
    if isinstance(witness, str) and witness:
        assert isinstance(found, str)
        assert len(found) == len(witness)
    else:
        assert found == witness


def test_a_field_its_set_leaves_open_is_proven_off_the_root_s_own_set() -> None:
    """`a` is declared any integer, so its own set holds values `take` refuses, but every
    result the output schema lists holds 0 or 1 there: the root's set proves the link."""
    held = {
        "type": "object",
        "properties": {"a": {"type": "integer"}},
        "required": ["a"],
        "enum": [{"a": 0}, {"a": 1}],
    }
    get = read_contract({"name": "get", "inputSchema": {"type": "object"}, "outputSchema": held})
    taken = {"type": "object", "properties": {"v": NONNEGATIVE}, "required": ["v"]}
    take = read_contract({"name": "take", "inputSchema": taken})
    program = read_program("r = get()\nu = take(v=r.a)\nreturn r")
    links = verify(program, {"get": get, "take": take}, read_task("t", {}, True)).links
    assert [(link.verdict, link.counterexample) for link in links if "take.v" in link.claim] == [
        ("proven", ())
    ]


def test_a_tool_that_refuses_arguments_it_admits_is_never_retried() -> None:
    """A retry of a tool whose contract `refuses` is refuted, its refusal being no transient
    error, and a call to it with no error block leaves that error uncovered."""
    plain = {
        "get_params": read_contract(
            {
                "name": "get_params",
                "annotations": {"readOnlyHint": True},
                "inputSchema": {
                    "type": "object",
                    "properties": {"run_id": {"type": "string"}},
                    "required": ["run_id"],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {"params": {"type": "array", "items": {"type": "number"}}},
                    "required": ["params"],
                },
            }
        )
    }
    tools = {"get_params": replace(plain["get_params"], refuses=True)}
    task = read_task(
        "params", {"run_id": {"type": "string"}}, {"type": "array", "items": {"type": "number"}}
    )
    retried = verify(
        read_program("c1 = retry(get_params(run_id=run_id))\nreturn c1.params\n"),
        tools,
        task,
    )
    assert [
        (link.claim, link.verdict, link.assumed)
        for link in retried.links
        if "retried" in link.claim
    ] == [("get_params may be retried", "refuted", ())]
    bare = verify(
        read_program("c1 = get_params(run_id=run_id)\nreturn c1.params\n"),
        tools,
        task,
    )
    assert not bare.proven
    assert [gap.ref for gap in bare.gaps] == ["an error of get_params"]
    assert verify(
        read_program("c1 = get_params(run_id=run_id)\nreturn c1.params\n"), plain, task
    ).proven


def test_a_gap_says_whether_the_program_holds_a_value_there() -> None:
    # A stop names a value the program holds; an error no block handles ends a path that holds
    # one only where the task gave an input or a call returned before.
    number = {"type": "object", "properties": {"n": {"type": "integer"}}}
    count = read_contract(
        {"name": "count", "inputSchema": {"type": "object"}, "outputSchema": number}, refuses=True
    )
    source = 'c1 = count()\nif "n" in c1:\n    return c1.n\nelse:\n    stop(c1)\n'
    found = []
    for inputs in ({}, {"k": {"type": "string"}}):
        task = read_task("how many", inputs, {"type": "integer"})
        checked = verify(read_program(source), {"count": count}, task)
        found.append(sorted((gap.ref, gap.held) for gap in checked.gaps))
    assert found == [
        [("an error of count", False), ("c1", True)],
        [("an error of count", True), ("c1", True)],
    ]


def test_a_record_lacking_a_field_is_shrunk_before_it_is_shown() -> None:
    """A record a program reads a field it lacks from is shrunk as a link's witness is: while
    it stays one the output's declared set holds and the call may return, and lacks the field,
    so the reader sees the smallest record that refutes the reference."""
    reader = read_contract(
        {
            "name": "read",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"name": {"type": "string", "maxLength": 4000}},
                "required": ["name"],
                "additionalProperties": False,
            },
        }
    )
    program = read_program("c1 = read()\nreturn c1.other\n")
    links = verify(program, {"read": reader}, read_task("t", {}, True)).links
    (refuted,) = [link for link in links if link.claim == "c1.other is a value the program holds"]
    assert refuted.verdict == "refuted"
    assert refuted.counterexample == ({"name": ""},)


def test_a_record_lacking_a_field_is_sought_only_as_far_as_the_first_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The walk draws its values for the record at once, and asks each into the record's set
    only as it reads it, so a read the first value drawn is found lacking reads none of the
    rest; the record it tries is written as text once, to tell it from those tried before."""
    reader = read_contract(
        {
            "name": "read",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"name": {"type": "string", "maxLength": 4000}},
                "required": ["name"],
                "additionalProperties": False,
            },
        }
    )
    drawn: list[int] = []
    read: list[Any] = []
    draw = verifier._Walk.draw

    def counted(self: Any, slot: Any) -> Any:
        values = draw(self, slot)
        drawn.append(len(values))

        def each() -> Any:
            for value in values:
                read.append(value)
                yield value

        return each()

    texts: Counter[str] = Counter()
    text = verifier._text

    def written(value: Any) -> str:
        texts[_caller()] += 1
        return text(value)

    monkeypatch.setattr(verifier._Walk, "draw", counted)
    monkeypatch.setattr(verifier, "_text", written)
    program = read_program("c1 = read()\nreturn c1.other\n")
    (refuted,) = verify(program, {"read": reader}, read_task("t", {}, True)).links
    assert (refuted.verdict, refuted.counterexample) == ("refuted", ({"name": ""},))
    assert (drawn, len(read), texts) == ([verifier.DRAWS], 1, {"lacking": 1})


@given(
    st.recursive(
        st.none() | st.booleans() | st.integers() | st.floats(allow_nan=False) | st.text(),
        lambda items: st.lists(items) | st.dictionaries(st.text(), items),
        max_leaves=6,
    )
)
def test_every_json_value_shrinks_to_values_of_its_kind_nearer_the_smallest(value: Any) -> None:
    for candidate in _smaller(value):
        assert type(candidate) is type(value)
        assert candidate != value
        if isinstance(value, int | float):
            assert abs(candidate) < abs(value)
            assert candidate == 0 or (candidate > 0) == (value > 0)


def test_a_text_is_cut_to_empty_one_then_by_halves_and_an_array_shrinks_each_item_in_place() -> (
    None
):
    # Eight characters are cut to 0, 1, then 8 less a half, a quarter and an eighth.
    assert list(_smaller("abcdefgh")) == ["", "a", "abcd", "abcdef", "abcdefg"]
    # Three items are cut to 0, 1 and 2, then each item is shrunk where it stands.
    assert list(_smaller(["ab", 4, "c"])) == [
        [],
        ["ab"],
        ["ab", 4],
        ["", 4, "c"],
        ["a", 4, "c"],
        ["ab", 0, "c"],
        ["ab", 2, "c"],
        ["ab", 4, ""],
    ]


def test_a_cut_s_lengths_are_read_once_for_each_length() -> None:
    # The lengths a cut tries are its length's alone, so a text and an array of one length, and
    # the text cut again, read them once: the second and the third read the first's kept.
    text, items = "abcdefghijk" * 29, list(range(319))
    before = verifier._lengths.cache_info()
    cuts = [len(cut) for cut in _smaller(text)]
    assert cuts == [0, 1, 160, 240, 280, 300, 310, 315, 317, 318]
    assert [len(cut) for cut in _smaller(items)][: len(cuts)] == cuts
    assert [len(cut) for cut in _smaller(text)] == cuts
    after = verifier._lengths.cache_info()
    assert after.hits - before.hits >= 2
    assert after.hits + after.misses - before.hits - before.misses == 3


def test_a_record_shrinks_with_its_items_read_once_and_no_union_built(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A shrink builds each value it tries: a key fewer is the record copied less the key, so its
    # items are read once, for the fields shrunk in place, and each kind a value is told by is a
    # class or a tuple of them, never a union built at the call.
    class Counted(dict[str, Any]):
        read = 0

        def items(self) -> Any:
            Counted.read += 1
            return super().items()

    kinds: list[Any] = []

    def told(value: object, kind: Any) -> bool:
        kinds.append(kind)
        return isinstance(value, kind)

    monkeypatch.setattr(verifier, "isinstance", told, raising=False)
    shrunk = list(_smaller(Counted(a="xy", b=3, c=[1.5])))
    monkeypatch.undo()
    assert [list(record.items()) for record in shrunk] == [
        [("b", 3), ("c", [1.5])],
        [("a", "xy"), ("c", [1.5])],
        [("a", "xy"), ("b", 3)],
        [("a", ""), ("b", 3), ("c", [1.5])],
        [("a", "x"), ("b", 3), ("c", [1.5])],
        [("a", "xy"), ("b", 0), ("c", [1.5])],
        [("a", "xy"), ("b", 1), ("c", [1.5])],
        [("a", "xy"), ("b", 3), ("c", [])],
        [("a", "xy"), ("b", 3), ("c", [0.0])],
    ]
    assert Counted.read == 1
    assert kinds
    assert not any(isinstance(kind, type(int | str)) for kind in kinds)


def test_a_number_goes_to_zero_then_halves_toward_it() -> None:
    assert [list(_smaller(value)) for value in (8, -8, 1, 8.0, -9.0, 1.5)] == [
        [0, 4],
        [0, -4],
        [0],
        [0.0, 4.0],
        [0.0, -4.0],
        [0.0],
    ]


@pytest.mark.parametrize(
    ("held", "taken"),
    [
        ({"type": "integer", "minimum": 5}, {"type": "integer", "minimum": 1000}),
        ({"type": "integer", "minimum": -1000}, {"type": "integer", "minimum": -3, "maximum": 3}),
    ],
    ids=["zero-is-held-by-none", "zero-is-taken"],
)
def test_a_shrunk_witness_stays_held_and_outside(
    held: dict[str, Any], taken: dict[str, Any]
) -> None:
    # Zero is no value the program holds in the first, and one the argument takes in the second:
    # the witness shrinks toward it and stops short, a value that still refutes.
    reader = read_contract(
        {
            "name": "read",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {"type": "object", "properties": {"v": held}, "required": ["v"]},
        }
    )
    taker = read_contract(
        {
            "name": "take",
            "inputSchema": {"type": "object", "properties": {"v": taken}, "required": ["v"]},
        }
    )
    program = read_program("c1 = read()\nc2 = take(v=c1.v)\nreturn c2\n")
    links = verify(program, {"read": reader, "take": taker}, read_task("t", {}, True)).links
    (refuted,) = [link for link in links if link.claim == "c1.v <= take.v"]
    (found,) = refuted.counterexample
    assert found != 0
    assert compile_schema(held).is_valid(found)
    assert not compile_schema(taken).is_valid(found)


def _looked(schema: dict[str, Any]) -> dict[str, Any]:
    """Return the tools of a program that looks at ``schema`` and tests it."""
    look = {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": schema}
    return {"look": read_contract(look)}


_LOOKED: dict[str, Any] = {
    "type": "object",
    "properties": {
        "status": {"enum": ["open", "shipped", "lost"]},
        "at": {
            "type": "object",
            "properties": {"total": {"type": "integer", "minimum": 0, "maximum": 9}},
            "required": ["total"],
        },
        "note": {"type": "string", "pattern": "^n"},
    },
    "required": ["status", "at", "note"],
}
_TESTED = (
    "c1 = look()\n"
    'if c1.status in ("open", "shipped"):\n'
    "    if c1.at.total in (3, 9):\n"
    "        return c1\n"
    "    return c1\n"
    'if c1.status in ("open",):\n'
    "    return c1\n"
    "if c1.at.total in (10,):\n"
    "    return c1\n"
    "return c1\n"
)
#: Each status but `lost` needs `more` in a set valgebra leaves open, and the exclusive union with
#: it, where valgebra decides the one whose `more` is any value.
_UNLESS_LOST: list[dict[str, Any]] = [
    {"properties": {"status": {"const": "lost"}}},
    {"required": ["more"], "properties": {"more": SPARSE}},
]


@pytest.mark.parametrize(
    ("more", "open_shown", "open_asked"),
    [
        ({}, (), ()),
        ({"allOf": [{"properties": {"status": {"const": "lost"}}}]}, (), ()),
        ({"not": {"properties": {"status": {"const": "lost"}}}}, (), ()),
        ({"additionalProperties": False}, (), ()),
        ({"dependentRequired": {"status": ["more"]}}, (), ()),
        pytest.param(
            {"oneOf": _UNLESS_LOST},
            (),
            ("then.then", "then.else"),
            marks=pytest.mark.left_open,
        ),
        ({"minProperties": 9, "additionalProperties": False}, (), ()),
    ],
    ids=["plain", "allOf", "not", "closed", "dependent", "oneOf", "empty"],
)
def test_the_returns_reached_are_the_ones_the_whole_belief_shows(
    more: dict[str, Any],
    open_shown: tuple[str, ...],
    open_asked: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A return shown field by field is one the belief asked whole reaches, and no other is,
    where valgebra decides the belief whole. Of the exclusive union it decides the side of `lost`,
    which needs no `more`: a status other than `lost` needs one, which no value shown carries and
    a value drawn does, so each return is reached, and asked whole the first two are not."""
    tools, task = _looked({**_LOOKED, **more}), read_task("look", {}, True)
    program = read_program(_TESTED)
    shown = verify(program, tools, task)
    monkeypatch.setattr(verifier._Walk, "holds", lambda *_, **__: False)
    asked = verify(program, tools, task)
    assert tuple(left.where for left in shown.unproven) == open_shown
    assert tuple(left.where for left in asked.unproven) == open_shown + open_asked
    kept = tuple(where for where in shown.returns if where not in open_asked)
    assert replace(asked, unproven=()) == replace(shown, returns=kept, unproven=())


def test_each_loop_over_an_array_of_no_item_leaves_its_own_return_unreached() -> None:
    none = {"type": "array", "maxItems": 0}
    task = read_task("t", {"xs": none, "ys": none}, True)
    source = "for x in xs:\n    return x\nfor y in ys:\n    return y\nreturn xs\n"
    checked = verify(read_program(source, task.held), {}, task)
    assert [(left.where, left.returned) for left in checked.unreached] == [
        ("for:x", "x"),
        ("for:y", "y"),
    ]


@pytest.mark.left_open
def test_a_value_proven_empty_is_read_past_one_a_value_drawn_holds() -> None:
    """Under the exclusive union valgebra leaves `c1`'s belief open, and a value drawn holds
    it; no value meets `c2`'s total in (10,), so the return under both is unreached, the values
    narrowed read in order past `c1` to `c2` (`_Walk.reach`)."""
    tools = _looked({**_LOOKED, "oneOf": _UNLESS_LOST})
    source = (
        "c1 = look()\nc2 = look()\n"
        'if c1.status in ("open", "shipped"):\n'
        "    if c2.at.total in (10,):\n"
        "        return c1\n"
        "    return c2\n"
        "return c1\n"
    )
    checked = verify(read_program(source), tools, read_task("look", {}, True))
    assert checked.unreached == (Unreached("then.then", "c1", ("c2.at.total",)),)
    assert (checked.returns, checked.unproven) == (("then.else", "else"), ())


@pytest.mark.left_open
def test_a_return_s_value_is_drawn_only_where_valgebra_leaves_its_belief_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Under `dependentRequired` no value shown carries `more`, and valgebra proves each belief
    holds a value, so none is drawn; under the exclusive union it proves neither, and a value
    drawn, carrying `more`, shows each return reached."""
    drawn: list[str] = []
    draws = verifier._Walk.draws
    monkeypatch.setattr(
        verifier._Walk, "draws", lambda self, *a: drawn.append(a[0]) or draws(self, *a)
    )
    program, task = read_program(_TESTED), read_task("look", {}, True)
    dependent = {**_LOOKED, "dependentRequired": {"status": ["more"]}}
    assert verify(program, _looked(dependent), task).unproven == ()
    assert drawn == []
    assert verify(program, _looked({**_LOOKED, "oneOf": _UNLESS_LOST}), task).unproven == ()
    assert set(drawn) == {"c1"}


@pytest.mark.left_open
def test_a_value_refutes_only_where_a_result_is_proven_to_hold_it() -> None:
    """`b` lies outside `take.k`, and refutes where some result of `look` holds it. No result meets
    `w` where it is a multiple of 0.9 and none of 0.3, which valgebra leaves open, and the link is
    undecided there: an open answer proves no result holds `b`."""
    taking = {"type": "object", "properties": {"k": {"const": "a"}}, "required": ["k"]}
    take = {"name": "take", "inputSchema": taking, "outputSchema": {"type": "object"}}
    program = read_program("c1 = look()\nc2 = take(k=c1.k)\nreturn c2\n")

    def link(**beside: dict[str, Any]) -> tuple[str, tuple[Any, ...]]:
        held = {"k": {"enum": ["a", "b"]}, **beside}
        tools = _looked({"type": "object", "properties": held, "required": [*held]})
        tools["take"] = read_contract(take)
        links = verify(program, tools, read_task("look", {}, True)).links
        (found,) = [one for one in links if one.claim == "c1.k <= take.k"]
        return found.verdict, found.counterexample

    assert link() == ("refuted", ("b",))
    assert link(w=UNMET) == ("undecided", ())


def _beside(v: dict[str, Any], w: dict[str, Any]) -> dict[str, Any]:
    """Return a record requiring `v` and holding no key but it and `w`."""
    return {
        "type": "object",
        "properties": {"v": v, "w": w},
        "required": ["v"],
        "additionalProperties": False,
    }


@pytest.mark.left_open
def test_a_field_no_member_meets_is_drawn_from_its_own_schema(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`w` lists no values, so its members are edges, whose one record lacks `s`, and the first
    record drawn holds no `w`: a value drawn from `w`'s schema, carrying `s`, put in it shows the
    return reached, `v` leaving the belief open. With any `v` valgebra proves the belief holds a
    value, and nothing is drawn for `w`."""
    streamed: list[tuple[str, ...]] = []
    stream = Slot.stream
    monkeypatch.setattr(
        Slot, "stream", lambda self, *a: streamed.append(self.path) or stream(self, *a)
    )
    w = {"type": "object", "properties": {"s": {"type": "string", "pattern": "^r[0-9]+$"}}}
    program = read_program(
        'c1 = look()\nif "w" in c1:\n    if "s" in c1.w:\n        return c1.w.s\n'
        "    stop(c1.w)\nstop(c1)\n"
    )
    task = read_task("look", {}, True)
    verification = verify(program, _looked(_beside(SPARSE, w)), task)
    assert verification.verified
    assert verification.returns == ("then.then",)
    assert verification.unproven == ()
    assert ("w",) in streamed
    streamed.clear()
    assert verify(program, _looked(_beside({}, w)), task).returns == ("then.then",)
    assert ("w",) not in streamed


@pytest.mark.left_open
def test_a_field_below_a_record_is_met_before_the_record() -> None:
    """The member `"0"` that `c1.w.s`'s test names lies among a string's edges and in no value
    drawn; met first, `w` finds no member carrying it, so `s` is met first and `w` keeps it."""
    w = {"type": "object", "properties": {"s": {"type": "string"}}}
    program = read_program(
        'c1 = look()\nif "w" in c1:\n    if "s" in c1.w:\n        if c1.w.s in ("0",):\n'
        "            return c1.w.s\n        stop(c1.w.s)\n    stop(c1.w)\nstop(c1)\n"
    )
    looked = _looked(_beside(SPARSE, w))
    verification = verify(program, looked, read_task("look", {}, True))
    assert verification.verified
    assert verification.returns == ("then.then.then",)
    assert verification.unproven == ()


#: `_LOOKED`'s statuses over an array of items, where each status but `lost` needs `more`.
_OPENED = {
    "type": "object",
    "properties": {
        "status": {"enum": ["open", "shipped", "lost"]},
        "items": {"type": "array", "items": {"enum": ["a", "b"]}},
    },
    "required": ["status", "items"],
    "oneOf": _UNLESS_LOST,
}


@pytest.mark.parametrize(
    ("source", "returns"),
    [
        ("c1 = look()\nreturn c1.x\n", ("",)),
        ("c1 = look()\nif c1.y in ('a',):\n    return c1.x\nstop(c1)\n", ("then",)),
        ("c1 = look()\nif c1.y in ('z',):\n    return c1.x\nstop(c1)\n", ()),
        ("c1 = look()\nreturn c1.in_.x\n", ("",)),
        ("c1 = look()\nreturn c1.none\n", ()),
        ("c1 = look()\nreturn c2.x\n", ()),
    ],
    ids=["a field", "under a test", "no run there", "below a field", "no field", "no value"],
)
def test_a_return_reading_a_field_the_result_may_lack_stands_where_a_run_holding_it_returns(
    source: str, returns: tuple[str, ...]
) -> None:
    fields = {"x": {"type": "string"}, "y": {"enum": ["a", "b"]}}
    record = {"type": "object", "properties": fields, "additionalProperties": False}
    shown = {**record, "properties": {**fields, "in_": record}, "required": ["y"]}
    checked = verify(read_program(source), _looked(shown), read_task("t", {}, {"type": "string"}))
    assert checked.returns == returns


@pytest.mark.parametrize(
    ("source", "inputs", "returns", "unproven"),
    [
        (
            (
                'c1 = look()\nif c1.status in ("open",):\n    if q in ("a",):\n        return c1\n'
                "    stop(c1)\nstop(c1)\n"
            ),
            {"q": {"type": "string"}},
            ("then.then",),
            (),
        ),
        (
            (
                'c1 = look()\nfor it in c1.items:\n    if c1.status in ("open",):\n'
                '        if it in ("a",):\n            return c1\n        stop(c1)\n    stop(c1)\n'
                "stop(c1)\n"
            ),
            {},
            ("for:it.then.then",),
            (),
        ),
    ],
    ids=["a-value-drawn-before-a-value-proven", "a-holder-proven-through-its-item"],
)
@pytest.mark.left_open
def test_a_return_counts_only_where_each_value_a_test_narrowed_is_proven_to_meet_it(
    source: str,
    inputs: dict[str, Any],
    returns: tuple[str, ...],
    unproven: tuple[tuple[str, tuple[str, ...]], ...],
) -> None:
    """A status but `lost` needs `more`, of an exclusive union valgebra leaves open, which no
    value shown carries and a value drawn does: a return under that test and one on an input
    is reached, as a run on a value with `more` returns there. Under a test on the result's
    item as well, a value built holding the item, its holder's test read with it, proves the
    return."""
    program = read_program(source)
    task = read_task("t", inputs, True)
    checked = verify(program, _looked(_OPENED), task)
    assert checked.returns == returns
    assert tuple((left.where, left.tested) for left in checked.unproven) == unproven
    value = {"status": "open", "more": 0.3, "items": ["a"]}
    calls = {"look": lambda: value}
    assert run(program, _looked(_OPENED), task, {"q": "a"} if inputs else {}, calls).outcome == (
        "returned"
    )


_PEEK = read_contract(
    {
        "name": "peek",
        "inputSchema": {"type": "object"},
        "outputSchema": {
            "type": "object",
            "properties": {"k": {"enum": ["a", "b"]}},
            "required": ["k"],
        },
    }
)
_SPLIT_AT_A = read_policy(
    {
        "name": "split at a",
        "initial": "s",
        "bad": [],
        "transitions": [
            {
                "from": "s",
                "tool": "peek",
                "result": {"properties": {"k": {"const": "a"}}},
                "to": "s",
            }
        ],
    }
)
#: How each of a policy's two cases leaves a return: unmet, unproven, or reached.
_LEFT_BY = {"unmet": ("c1", None), "unproven": (None, "c1"), "reached": (None, None)}


@pytest.mark.parametrize(
    ("first", "second", "returns", "unproven", "unreached"),
    [
        ("unproven", "reached", ("case:c1:1",), (), ()),
        ("reached", "unproven", ("case:c1:0",), (), ()),
        ("unproven", "unmet", (), ("case:c1:0",), ()),
        ("unmet", "unproven", (), ("case:c1:1",), ()),
        ("unmet", "unmet", (), (), ("case:c1:0",)),
        ("unproven", "unproven", (), ("case:c1:0",), ()),
    ],
)
def test_a_return_counts_where_a_case_proves_it_reached_and_is_unproven_where_one_leaves_it_open(
    first: str,
    second: str,
    returns: tuple[str, ...],
    unproven: tuple[str, ...],
    unreached: tuple[str, ...],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A policy splitting the result walks the return once a case: it counts where a case proves
    it reached, is unproven where none does and one leaves it open, and is unreached where
    each proves no value meets the tests on the way."""
    answers = iter((_LEFT_BY[first], _LEFT_BY[second]))
    monkeypatch.setattr(verifier._Walk, "reach", lambda *_: next(answers))
    program = read_program("c1 = peek()\nreturn c1\n")
    checked = verify(program, {"peek": _PEEK}, read_task("t", {}, True), policies=[_SPLIT_AT_A])
    assert checked.returns == returns
    assert checked.unproven == tuple(Unproven(where, "c1", ("c1",)) for where in unproven)
    assert checked.unreached == tuple(Unreached(where, "c1", ("c1",)) for where in unreached)


def test_a_return_two_cases_leave_at_two_places_is_told_at_the_first() -> None:
    """The case holding no `b` leaves the whole side, and the other the test inside it."""
    source = (
        "c1 = peek()\nif c1.k in ('b',):\n    if c1.k in ('a',):\n        return c1.k\n"
        "    return c1\nreturn c1\n"
    )
    task = read_task("t", {}, True)
    checked = verify(read_program(source), {"peek": _PEEK}, task, policies=[_SPLIT_AT_A])
    assert [(one.where, one.returned) for one in checked.unreached] == [("case:c1:0.then", "c1.k")]


def test_a_return_its_fields_show_asks_no_whole_belief(monkeypatch: pytest.MonkeyPatch) -> None:
    """The whole belief of a result of many fields is dear, and its tested fields are not."""
    asked = []
    belief = verifier._Walk.belief
    monkeypatch.setattr(
        verifier._Walk, "belief", lambda self, *a: asked.append(a[1]) or belief(self, *a)
    )
    task = read_task("look", {}, True)
    program = read_program('c1 = look()\nif c1.status in ("open",):\n    return c1\nreturn c1\n')
    assert verify(program, _looked(_LOOKED), task).returns == ("then", "else")
    assert asked == []
    # Tied through an `anyOf` of one branch, which the slot walk does not read, `status`'s own
    # set leaves the side open and the belief is asked; tied through an `allOf`, its own set
    # settles one side.
    tied = {**_LOOKED, "anyOf": [{"properties": {"status": {"const": "lost"}}}]}
    assert verify(program, _looked(tied), task).returns == ("else",)
    assert asked == ["c1", "c1"]
    assert verify(program, _looked(_all_of(tied)), task).returns == ("else",)
    assert asked == ["c1", "c1", "c1"]


def test_a_value_tested_whole_is_asked_whole() -> None:
    """A test on the result itself narrows every field, so no field shows a return reached."""
    tools, task = _looked(_LOOKED), read_task("look", {}, True)
    inner = '    if c1.status in ("lost",):\n        return c1\n'
    source = f'c1 = look()\nif "gone" in c1:\n{inner}return c1\n'
    assert verify(read_program(source), tools, task).returns == ("then.then", "then.else", "else")
    shut = _looked({**_LOOKED, "additionalProperties": False})
    assert verify(read_program(source), shut, task).returns == ("else",)


@pytest.mark.parametrize(("first", "second"), [("look", "tied"), ("tied", "look")])
def test_a_return_is_reached_where_every_value_tested_is(first: str, second: str) -> None:
    """One value shown to meet its tests says nothing of another, whichever is read first."""
    tied = {
        "name": "tied",
        "inputSchema": {"type": "object"},
        "outputSchema": {**_LOOKED, "allOf": [{"properties": {"status": {"const": "lost"}}}]},
    }
    tools = {**_looked(_LOOKED), "tied": read_contract(tied)}
    program = read_program(
        f'c1 = {first}()\nc2 = {second}()\nif c1.status in ("open",):\n'
        '    if c2.status in ("open",):\n        return c1\nreturn c1\n'
    )
    reached = verify(program, tools, read_task("look", {}, True)).returns
    assert "then.then" not in reached
    assert "else" in reached


def test_a_record_tested_for_a_key_is_asked_whole() -> None:
    """A record a test narrows is met by the value tried there, and no member stands for it."""
    task = read_task("look", {}, True)
    program = read_program('c1 = look()\nif "gone" in c1.at:\n    return c1\nreturn c1\n')
    assert verify(program, _looked(_LOOKED), task).returns == ("then", "else")
    at = {**_LOOKED["properties"]["at"], "additionalProperties": False}
    shut = _looked({**_LOOKED, "properties": {**_LOOKED["properties"], "at": at}})
    assert list(shut["look"].shown())
    assert verify(program, shut, task).returns == ("else",)


def test_a_program_no_rule_reads_builds_no_record_and_draws_once_a_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A policy alone reads a plain call's record, and a witness alone needs a drawn value: the
    one showing the call returns, drawn once a contract (`Contract.empty`)."""

    def refused(*_: object, **__: object) -> None:
        raise AssertionError

    task = read_task("look", {}, True)
    program = read_program("c1 = look()\nreturn c1\n")
    tools = _looked(_LOOKED)
    monkeypatch.setattr(verifier, "record_of", refused)
    assert verify(program, tools, task).proven
    monkeypatch.setattr(verifier.random, "Random", refused)
    assert verify(program, tools, task).proven


def _passing(meta: dict[str, Any], **related: object) -> dict[str, Any]:
    """Return a tool reading a ``meta`` and one taking it beside a text, as ``related`` relates."""
    read: dict[str, Any] = {
        "name": "read",
        "inputSchema": {"type": "object"},
        "outputSchema": {
            "type": "object",
            "properties": {"meta": {"type": "object", **meta}},
            "required": ["meta"],
        },
    }
    send: dict[str, Any] = {
        "name": "send",
        "inputSchema": {
            "type": "object",
            "properties": {"meta": {"type": "object"}, "text": {"type": "string"}},
            "required": ["meta", "text"],
            **related,
        },
        "outputSchema": {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        },
    }
    return {spec["name"]: read_contract(spec) for spec in (read, send)}


def _flat(*keys: str) -> dict[str, Any]:
    """Return what relates the two: the text is ``go``, or ``meta`` holds no key but ``keys``."""
    shut = {"properties": dict.fromkeys(keys, True), "additionalProperties": False}
    return {"anyOf": [{"properties": {"text": {"const": "go"}}}, {"properties": {"meta": shut}}]}


ONE_OF = {"oneOf": [{"required": ["id"]}, {"required": ["sku"]}]}


@pytest.mark.parametrize(
    ("meta", "keys", "value"),
    [
        (ONE_OF, ["id", "sku"], {"id": 1, "more": 1}),
        ({"not": {"required": ["old"]}}, ["id"], {"more": 1}),
        ({"required": ["id?"]}, ["id?"], {"id?": 1, "more": 1}),
        ({"anyOf": ONE_OF["oneOf"]}, ["id", "sku"], {"id": 1, "more": 1}),
        ({}, ["id"], {"more": 1}),
    ],
    ids=["oneOf", "not", "key", "anyOf", "plain"],
)
def test_a_call_s_record_holds_each_argument_s_whole_set(
    meta: dict[str, Any], keys: list[str], value: dict[str, Any]
) -> None:
    """A value the argument may hold and the input schema refuses beside another is never proven."""
    tools = _passing(meta, **_flat(*keys))
    task = read_task("send", {"x": {"type": "string"}}, {"type": "boolean"})
    assert tools["read"].result("meta").values.is_valid(value)
    assert not tools["send"].accepts.is_valid({"meta": value, "text": "t"})
    program = "c1 = read()\nc2 = send(meta=c1.meta, text={})\nreturn c2.ok\n"
    assert not verify(read_program(program.format("x")), tools, task).proven
    assert verify(read_program(program.format('"go"')), tools, task).proven


@pytest.mark.parametrize(
    "meta",
    [ONE_OF, {"not": {"required": ["old"]}}, {"dependentRequired": {"id": ["sku"]}}],
    ids=["oneOf", "not", "dependent"],
)
def test_a_call_s_record_inside_its_input_schema_is_proven(meta: dict[str, Any]) -> None:
    """The input schema asks of the argument, beside the text, what the argument's own set holds."""
    asked = {"anyOf": [{"properties": {"text": {"const": "go"}}}, {"properties": {"meta": meta}}]}
    task = read_task("send", {"x": {"type": "string"}}, {"type": "boolean"})
    program = read_program("c1 = read()\nc2 = send(meta=c1.meta, text=x)\nreturn c2.ok\n")
    assert verify(program, _passing(meta, **asked), task).proven


def test_an_argument_record_is_refuted_by_the_examples_its_references_are_given() -> None:
    """A record of two arguments read from one value is refuted by an example of each read."""
    get = read_contract(
        {
            "name": "get",
            "inputSchema": {"type": "object"},
            "outputSchema": {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                "required": ["a", "b"],
            },
        }
    )
    both = {"properties": {"a": {"const": "x"}, "b": {"const": "y"}}, "required": ["a", "b"]}
    send = read_contract(
        {
            "name": "send",
            "inputSchema": {
                "type": "object",
                "properties": {"a": {"type": "string"}, "b": {"type": "string"}},
                "required": ["a", "b"],
                "not": both,
            },
        }
    )
    program = read_program("r = get()\ns = send(a=r.a, b=r.b)\nreturn s\n")
    tools, task = {"get": get, "send": send}, read_task("send", {}, {})
    given = verify(program, tools, task, examples={"r.a": ["x"], "r.b": ["y"]})
    (record,) = [link for link in given.links if "input schema" in link.claim]
    assert (record.verdict, record.counterexample) == ("refuted", ({"a": "x", "b": "y"},))
    (drawn,) = [link for link in verify(program, tools, task).links if "input schema" in link.claim]
    assert drawn.verdict == "undecided"


def _forbidding(names: str, refused: dict[str, str]) -> tuple[dict[str, Contract], Block]:
    """Return `get` giving one record of string ``names``, `send` refusing ``refused`` alone, and
    a program passing each field of the one record to `send`'s argument of the same name."""
    fields = {name: {"type": "string"} for name in names}
    get = read_contract(
        {
            "name": "get",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": fields, "required": list(names)},
        }
    )
    pinned = {name: {"const": value} for name, value in refused.items()}
    send = read_contract(
        {
            "name": "send",
            "inputSchema": {
                "type": "object",
                "properties": fields,
                "required": list(names),
                "not": {"properties": pinned, "required": list(refused)},
            },
        }
    )
    passed = ", ".join(f"{name}=r.{name}" for name in names)
    return {"get": get, "send": send}, read_program(f"r = get()\ns = send({passed})\nreturn s\n")


def _record_verdict(names: str, refused: dict[str, str], examples: dict[str, list[str]]) -> str:
    tools, program = _forbidding(names, refused)
    found = verify(program, tools, read_task("send", {}, {}), examples=examples)
    (record,) = [link for link in found.links if "input schema" in link.claim]
    return record.verdict


def test_a_constant_s_argument_offers_the_constant_to_its_record_s_witness() -> None:
    # A constant is the one value its argument holds, so the record's witness carries it: a
    # draw from the argument's slot rarely equals it.
    tools, _ = _forbidding("ab", {"a": "x", "b": "y"})
    program = read_program('r = get()\ns = send(a="x", b=r.b)\nreturn s\n')
    found = verify(program, tools, read_task("send", {}, {}), examples={"r.b": ["y"]})
    (record,) = [link for link in found.links if "input schema" in link.claim]
    assert (record.verdict, record.counterexample) == ("refuted", ({"a": "x", "b": "y"},))


def test_a_record_s_witness_search_reads_three_values_an_argument_first() -> None:
    # Each argument offers its first three values, examples before draws: a witness only a
    # fourth value of one argument carries is not met, and the record reads undecided.
    examples = {"r.a": ["p", "q", "x"], "r.b": ["y"]}
    assert _record_verdict("ab", {"a": "x", "b": "y"}, examples) == "refuted"
    examples["r.a"].insert(0, "o")
    assert _record_verdict("ab", {"a": "x", "b": "y"}, examples) == "undecided"


@pytest.mark.parametrize(("place", "verdict"), [(63, "refuted"), (64, "undecided")])
def test_a_record_s_witness_search_tries_sixty_four_records(place: int, verdict: str) -> None:
    # Four arguments of three values each make 81 records, tried in their product's order; the
    # one refused is the record at ``place``, met within the first 64 and not past them.
    values = {name: [f"{name}0", f"{name}1", f"{name}2"] for name in "abcd"}
    digits = [place // 27, place // 9 % 3, place // 3 % 3, place % 3]
    refused = {name: values[name][digit] for name, digit in zip("abcd", digits, strict=True)}
    examples = {f"r.{name}": listed for name, listed in values.items()}
    assert _record_verdict("abcd", refused, examples) == verdict


def test_a_program_verified_again_asks_no_difference_again() -> None:
    """What a test leaves in a set and out of it, and each inclusion, is asked of its sets once."""
    goal = {"enum": ["open", "shipped", "lost"]}
    task = read_task("look", {}, goal)
    program = read_program(
        'c1 = look()\nif c1.status in ("open",):\n    return c1.status\n'
        'if c1.status in ("lost",):\n    return c1.status\nreturn c1.status\n'
    )
    first = verify(program, _looked(_LOOKED), task)
    assert first.proven
    asked = [kept.cache_info() for kept in (sides, inside)]
    assert verify(program, _looked(_LOOKED), task) == first
    again = [kept.cache_info() for kept in (sides, inside)]
    assert [info.misses for info in again] == [info.misses for info in asked]
    assert [new.hits - old.hits for new, old in zip(again, asked, strict=True)] == [2, 3]


def test_a_field_a_record_may_lack_read_again_asks_no_inclusion_again() -> None:
    """A field read off its record, and off the belief a test leaves, is asked of its sets once.

    Past the read that may lack it, the record met with the objects holding the key lies in them, so
    the key is not asked of it, and a value shown lacking it answers for its record."""
    look = read_contract(
        {
            "name": "look",
            "inputSchema": {"type": "object"},
            "outputSchema": {
                "type": "object",
                "properties": {"kind": {"enum": ["a", "b"]}, "status": {"type": "string"}},
                "required": ["kind"],
            },
        }
    )
    task = read_task("look", {}, {"type": "string"})
    program = read_program(
        'c1 = look()\nif c1.kind in ("a",):\n    return c1.status\nreturn c1.kind\n'
    )
    first = verify(program, {"look": look}, task)
    assert [link.verdict for link in first.links] == ["refuted", "proven"]
    asked = inside.cache_info()
    assert verify(program, {"look": look}, task) == first
    again = inside.cache_info()
    assert again.misses == asked.misses
    assert again.hits - asked.hits == 3


def test_a_record_lacking_a_key_is_shrunk_once_a_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    """The record is kept by all its shrinking reads, so no answer rests on one asked before."""
    text = {"type": "string", "maxLength": 40}
    fields = {"a": text, "b": {"enum": ["w", "x"]}, "c": text}
    gives = {"type": "object", "properties": fields, "required": ["b", "c"]}
    tried: list[Any] = []
    smaller = verifier._smaller

    def counted(value: Any) -> Any:
        tried.append(value)
        return smaller(value)

    monkeypatch.setattr(verifier, "_smaller", counted)
    look, other = (
        read_contract({"name": "look", "inputSchema": {"type": "object"}, "outputSchema": gives})
        for _ in range(2)
    )
    task = read_task("look", {}, text)

    def found(contract: Any, program: str) -> tuple[Any, bool]:
        tried.clear()
        links = verify(read_program(program), {"look": contract}, task).links
        (refuted,) = [link for link in links if link.verdict == "refuted"]
        return refuted.counterexample, bool(tried)

    plain = "c1 = look()\nreturn c1.a\n"
    tested = 'c1 = look()\nif c1.b in ("w",):\n    return c1.a\nreturn c1.b\n'
    assert found(look, plain) == (({"b": "x", "c": ""},), True)
    assert found(look, plain) == (({"b": "x", "c": ""},), False)
    assert found(look, tested) == (({"b": "w", "c": ""},), True)
    assert found(other, plain) == (({"b": "x", "c": ""},), True)
    full = len(other.kept)
    monkeypatch.setattr(verifier, "_REFS", full)
    assert found(other, tested) == (({"b": "w", "c": ""},), True)
    assert found(other, tested) == (({"b": "w", "c": ""},), True)
    assert len(other.kept) == full


def test_a_key_is_sought_in_the_values_a_contract_shows_once_a_path(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each key of a result is asked by its own path, and a second program asks neither again."""
    fields = {"a": {"type": "string"}, "b": {"type": "string"}}
    gives = {"type": "object", "properties": fields, "minProperties": 1}
    listed = {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": gives}
    look = {"look": read_contract(listed)}
    sought: list[tuple[str, ...]] = []
    holds = verifier._Walk.holds

    def counted(self: Any, *args: Any, lacks: tuple[str, ...] = (), **rest: Any) -> bool:
        if lacks:
            sought.append(lacks)
        return holds(self, *args, lacks=lacks, **rest)

    monkeypatch.setattr(verifier._Walk, "holds", counted)
    take = read_contract(
        {"name": "take", "inputSchema": {"type": "object", "properties": {"x": True, "y": True}}}
    )
    task = read_task("look", {}, True)
    for source in ("take(x=c1.a, y=c1.b)", "take(x=c1.b, y=c1.a)"):
        program = read_program(f"c1 = look()\nc2 = {source}\nreturn c1\n")
        links = verify(program, {**look, "take": take}, task).links
        assert [link.verdict for link in links].count("refuted") == 2
    assert sought == [("a",), ("b",)]


def test_a_key_a_value_shown_lacks_is_refuted_where_no_value_drawn_meets_the_tests() -> None:
    codes = {"enum": [f"w{at}" for at in range(400)]}
    fields = {"code": codes, "near": {"type": "string"}}
    gives = {"type": "object", "properties": fields, "required": ["code"]}
    listed = {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": gives}
    program = read_program('c1 = look()\nif c1.code in ("w200",):\n    return c1.near\nstop(c1)\n')
    task = read_task("look", {}, {"type": "string"})
    (link,) = verify(program, {"look": read_contract(listed)}, task).links
    assert (link.claim, link.verdict, link.counterexample) == (
        "c1.near is a value the program holds",
        "refuted",
        (),
    )


def test_a_key_the_result_s_own_set_was_asked_for_is_asked_of_it_no_more(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fields = {"a": {"type": "string"}, "b": {"type": "string"}}
    gives = {"type": "object", "properties": fields, "minProperties": 1}
    listed = {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": gives}
    look = read_contract(listed)
    asked: list[Any] = []
    inside = verifier.inside

    def counted(values: Any, question: Any) -> str:
        if values is look.results[0].values:
            asked.append(question)
        return inside(values, question)

    monkeypatch.setattr(verifier, "inside", counted)
    task = read_task("look", {}, {"type": "string"})
    (link,) = verify(read_program("c1 = look()\nreturn c1.a\n"), {"look": look}, task).links
    assert (link.verdict, len(asked)) == ("refuted", 1)


def test_a_record_kept_is_the_one_a_contract_never_asked_before_gives() -> None:
    """A test, the seed and a loop's item each move the record, whichever program came first."""
    text = {"type": "string", "maxLength": 9}
    fields = {
        "a": text,
        "b": {"enum": ["w", "x"]},
        "c": text,
        "l": {"type": "array", "items": text},
    }
    gives = {"type": "object", "properties": fields, "required": ["b", "c", "l"]}
    schemas = {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": gives}
    task = read_task("look", {}, text)
    programs = [
        read_program(f"c1 = look()\n{rest}")
        for rest in (
            "return c1.a\n",
            'if c1.c in ("",):\n    return c1.c\nreturn c1.a\n',
            "for x in c1.l:\n    return c1.a\nreturn c1.c\n",
        )
    ]
    kept = {"look": read_contract(schemas)}
    found = set()
    for seed in range(4):
        for program in programs:
            fresh = verify(program, {"look": read_contract(schemas)}, task, seed=seed)
            assert verify(program, kept, task, seed=seed) == fresh
            found |= {repr(link.counterexample) for link in fresh.links if link.counterexample}
    assert len(found) > len(programs)


def test_each_key_a_read_may_lack_is_shown_past_it() -> None:
    """Past a read two keys of whose path may be missing, both records hold theirs."""
    text = {"type": "string"}
    inner = {"type": "object", "properties": {"b": text}}
    listed = {
        "look": ({"type": "object"}, {"type": "object", "properties": {"a": inner}}),
        "take": ({"type": "object", "properties": {"one": inner | {"required": ["b"]}}}, text),
    }
    contracts = {
        name: read_contract({"name": name, "inputSchema": takes, "outputSchema": gives})
        for name, (takes, gives) in listed.items()
    }
    program = read_program(
        'c1 = look()\nif c1.a.b in ("x",):\n    c2 = take(one=c1.a)\n    return c2\nreturn c1.a.b\n'
    )
    checked = verify(program, contracts, read_task("look", {}, text))
    assert [(link.claim, link.verdict) for link in checked.links] == [
        ("c1.a.b is a value the program holds", "refuted"),
        ("c1.a <= take.one", "proven"),
        ("return c2 <= goal", "proven"),
        ("return c1.a.b <= goal", "proven"),
    ]


def _split_by_two_guards() -> tuple[Any, ...]:
    """Return a program testing a result a policy's two guards split into cases."""
    get = read_contract(
        {
            "name": "get",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"v": {"enum": ["a", "ab", "b", 1, None]}},
                "required": ["v"],
            },
            "annotations": {"readOnlyHint": True},
        }
    )
    guarded = [
        {"from": "s0", "tool": "get", "result": {"properties": {"v": guard}}, "to": to}
        for guard, to in (({"type": "string", "maxLength": 2}, "short"), ({"type": "string"}, "s"))
    ]
    policy = read_policy({"name": "read", "initial": "s0", "bad": [], "transitions": guarded})
    program = read_program('c1 = get()\nif c1.v in ("a",):\n    return c1.v\nreturn c1.v\n')
    return program, {"get": get}, read_task("a value", {}, True), {"policies": [policy]}


def _stopped_or_returned() -> tuple[Any, ...]:
    """Return a program that returns past a test on a status, or stops where a task allows."""
    say = read_contract(
        {
            "name": "say",
            "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
            "outputSchema": {
                "type": "object",
                "properties": {"status": {"enum": ["spoken", "queued"]}},
                "required": ["status"],
            },
        }
    )
    task = read_task("say", {"t": {"type": "string"}}, {"type": "string"}, stops={"say": True})
    program = read_program(
        'c1 = say(text=t)\nif c1.status in ("lost",):\n    return c1.status\nstop(c1)\n'
    )
    return program, {"say": say}, task, {}


def _tied_fields_passed_on() -> tuple[Any, ...]:
    """Return a program passing on two fields its schema ties, and their items in a loop."""
    pair = {"type": "object", "properties": {"a": {"enum": [1, 2]}, "b": {"enum": [1, 2]}}}
    tied = {
        **pair,
        "required": ["a", "b"],
        "oneOf": [{"properties": {"a": {"const": n}, "b": {"const": n}}} for n in (1, 2)],
    }
    pay = {
        "name": "pay",
        "inputSchema": {
            **pair,
            "required": ["a", "b"],
            "not": {"properties": {"a": {"const": 1}, "b": {"const": 2}}, "required": ["a", "b"]},
        },
        "outputSchema": {"type": "object"},
    }
    many = {"type": "object", "properties": {"rs": {"type": "array", "items": tied}}}
    tools = {**_looked(tied), **_reading({**many, "required": ["rs"]}), "pay": read_contract(pay)}
    program = read_program(
        "c1 = look()\nc2 = pay(a=c1.a, b=c1.b)\n"
        "c3 = g()\nfor x in c3.rs:\n    c4 = pay(a=x.a, b=x.b)\nreturn c2\n"
    )
    return program, tools, read_task("pay", {}, True), {}


@pytest.mark.parametrize(
    ("built", "asking"),
    [
        # Three cells, two parts each: two an inclusion proves empty, four asked whether they hold
        # a value, those inside a guard by `apart`, and a case at each of four branches.
        (
            _split_by_two_guards,
            {("_cells", "inside"): 6, ("_cells", "emptiness"): 2, ("reached", "emptiness"): 4},
        ),
        # The status the test leaves, and the result stopped on.
        (_stopped_or_returned, {("reach", "emptiness"): 1, ("tolerated", "inside"): 1}),
        # The record `pay` refuses, as the first result holds it, and as the items hold it.
        (_tied_fields_passed_on, {("member", "emptiness"): 1, ("built", "emptiness"): 9}),
    ],
    ids=["cases a policy's guards split", "a return past a test, and a stop", "a value found"],
)
def test_a_program_verified_again_asks_no_emptiness_and_no_inclusion_again(
    monkeypatch: pytest.MonkeyPatch, built: Any, asking: dict[tuple[str, str], int]
) -> None:
    """Whether a belief, a case or a value placed in one holds a value, and whether a case or a
    stop lies inside a guard or a task's set, is asked through the answers a verification keeps,
    so a program verified again, as a repair round verifies it, asks none of them again: each
    question it asks is answered by one kept."""
    program, tools, task, rules = built()
    callers: Counter[tuple[str, str]] = Counter()
    for name in ("emptiness", "inside"):
        kept = getattr(verifier, name)

        def asked(*sets: Any, kept: Any = kept, name: str = name) -> str:
            callers[_caller(), name] += 1
            return kept(*sets)

        monkeypatch.setattr(verifier, name, asked)
    first = verify(program, tools, task, **rules)
    assert {key: callers[key] for key in asking} == asking
    before = [emptiness.cache_info(), inside.cache_info()]
    callers.clear()
    assert verify(program, tools, task, **rules) == first
    after = [emptiness.cache_info(), inside.cache_info()]
    assert [now.misses - then.misses for now, then in zip(after, before, strict=True)] == [0, 0]
    # A policy's step asks its guards through `inside` too, so the walk's are among its hits.
    walked = dict.fromkeys(("emptiness", "inside"), 0)
    for (_, kind), count in callers.items():
        walked[kind] += count
    assert after[0].hits - before[0].hits == walked["emptiness"]
    assert after[1].hits - before[1].hits >= walked["inside"]


def test_a_part_whose_inclusion_is_left_open_is_dropped_where_its_emptiness_reads_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """valgebra may decide a part's emptiness where it leaves open the inclusion it is the same
    as: the strings of `v` cut by its two guards, read so, keep the part inside both and the one
    outside both, and the two each guard's emptiness reads empty are dropped."""
    _, tools, _, rules = _split_by_two_guards()
    guards = [transition.result for transition in rules["policies"][0].transitions]
    monkeypatch.setattr(verifier, "inside", lambda *_: "undecided")
    cut = verifier._cells(tools["get"].results[0].values, guards)
    assert [lying for _, lying in cut] == [(True, True), (False, False)]
    assert cut[0][0].is_valid({"v": "ab"})
    assert cut[1][0].is_valid({"v": None})


def test_a_call_s_cases_are_cut_once_by_its_set_and_its_guards() -> None:
    """A call's cases are kept by its result's set and the guards that cut it, so a program
    verified again, as a repair round verifies it, cuts none again: the cases it walks are the
    ones cut before."""
    program, tools, task, rules = _split_by_two_guards()
    first = verify(program, tools, task, **rules)
    cut = verifier._cut_by.cache_info()
    assert (cut.hits, cut.misses, cut.currsize) == (0, 1, 1)
    assert verify(program, tools, task, **rules) == first
    again = verifier._cut_by.cache_info()
    assert (again.hits, again.misses, again.currsize) == (1, 1, 1)


@pytest.mark.parametrize(
    ("built", "asked"),
    [
        # A case at each of four branches, and the value a return is reached with.
        (_split_by_two_guards, 5),
        # The value a return is reached with, and the result stopped on.
        (_stopped_or_returned, 2),
    ],
    ids=["cases a policy's guards split", "a return past a test"],
)
def test_a_belief_asked_again_is_the_one_built_before(
    monkeypatch: pytest.MonkeyPatch, built: Any, asked: int
) -> None:
    """A value's belief, its set met with each field a test narrowed, is kept by those sets, so a
    program verified again, as a repair round verifies it, builds none again: each belief it
    asks is one kept."""
    program, tools, task, rules = built()
    callers: Counter[str] = Counter()
    kept = verifier._met

    def met(*sets: Any) -> Any:
        callers[_caller()] += 1
        return kept(*sets)

    monkeypatch.setattr(verifier, "_met", met)
    first = verify(program, tools, task, **rules)
    assert callers == {"belief": asked}
    before = kept.cache_info()
    assert verify(program, tools, task, **rules) == first
    after = kept.cache_info()
    assert callers == {"belief": 2 * asked}
    assert (after.misses - before.misses, after.hits - before.hits) == (0, asked)


#: A record its root narrows `status` of, one holding `total` in `at` wherever `at` is, one whose
#: root alone requires `at.total`, and one listing items their root narrows `k` of. Each root
#: narrows through an `anyOf` of one branch, which the slot walk does not read, so its own set
#: settles what the field's leaves open; spelled with `allOf` (`_all_of`), the walk reads it in
#: the field's own set.
STATUS_NARROWED = {
    "type": "object",
    "properties": {"kind": {"enum": ["p", "q"]}, "status": {"type": "string"}},
    "required": ["kind", "status"],
    "anyOf": [{"properties": {"status": {"enum": ["open"]}}}],
}
TOTAL_HELD = {
    "type": "object",
    "properties": {
        "at": {
            "type": "object",
            "properties": {"total": {"type": "integer"}},
            "required": ["total"],
        }
    },
}
TOTAL_REQUIRED = {
    "type": "object",
    "properties": {"at": {"type": "object", "properties": {"total": {"type": "integer"}}}},
    "required": ["at"],
    "anyOf": [{"properties": {"at": {"required": ["total"]}}}],
}
K_NARROWED = {
    "type": "object",
    "properties": {
        "rs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"k": {"type": "string"}},
                "required": ["k"],
                "anyOf": [{"properties": {"k": {"enum": ["a", "b"]}}}],
            },
        }
    },
    "required": ["rs"],
}


def _all_of(schema: Any) -> Any:
    """Return ``schema`` with each `anyOf` spelled `allOf`: one branch, so the same set."""
    if isinstance(schema, dict):
        return {("allOf" if k == "anyOf" else k): _all_of(v) for k, v in schema.items()}
    if isinstance(schema, list):
        return [_all_of(v) for v in schema]
    return schema


@pytest.mark.parametrize(
    ("output", "source", "goal", "asked"),
    [
        # `status`'s set, then the root's, which settles it before the belief the test on
        # `kind` leaves; then `kind`'s set.
        (
            STATUS_NARROWED,
            'r = g()\nif r.kind in ("p",):\n    return r.status\nreturn r.kind\n',
            {"enum": ["open", "p", "q"]},
            3,
        ),
        # The key test, `r` holding `at` and `at`'s slot holding each `at` it carries, then `at`
        # holding `total`, which settles it before the root, and `total`'s slot; then the return.
        (TOTAL_HELD, 'r = g()\nif "at" in r:\n    return r.at.total\nstop(r)\n', {}, 6),
        # `at` holding `total`, which it leaves open, and `total`'s slot holding each `total` `at`
        # carries; then the return. The root settles it, and its answer is kept with the contract.
        (TOTAL_REQUIRED, "r = g()\nreturn r.at.total\n", {}, 3),
        # The array, `x` holding `k` and `k`'s slot holding each `k` it carries, then `k`'s set,
        # then `x`'s, which settles it before the array holding `x`.
        (K_NARROWED, "r = g()\nfor x in r.rs:\n    u = use(tag=x.k)\nstop(r)", {}, 5),
        # Spelled with `allOf`, `status`'s own set settles it; then `kind`'s.
        (
            _all_of(STATUS_NARROWED),
            'r = g()\nif r.kind in ("p",):\n    return r.status\nreturn r.kind\n',
            {"enum": ["open", "p", "q"]},
            2,
        ),
        # `at`'s own set requires `total`, which settles it; nothing else is asked.
        (_all_of(TOTAL_REQUIRED), "r = g()\nreturn r.at.total\n", {}, 1),
        # The array, `x` holding `k` and `k`'s slot holding each `k` it carries, then `k`'s set,
        # which settles it.
        (_all_of(K_NARROWED), "r = g()\nfor x in r.rs:\n    u = use(tag=x.k)\nstop(r)", {}, 4),
    ],
    ids=[
        "a field its root narrows",
        "a key its record requires",
        "a key its root requires",
        "an item's field",
        "a field an allOf narrows",
        "a key an allOf requires",
        "an item's field an allOf narrows",
    ],
)
def test_a_question_is_asked_of_each_set_in_turn_until_one_settles_it(
    output: dict[str, Any], source: str, goal: dict[str, Any], asked: int
) -> None:
    """A question is asked of the narrowest set first, and of no wider one once one settles it.

    A field's record is asked before its root, the root's own set before the belief its tests
    leave, and an item's own set before its array. Verified again, a verification reads each
    answer from the kept ones, so its hits count the questions it asks.
    """
    use = read_contract(
        {
            "name": "use",
            "inputSchema": {
                "type": "object",
                "properties": {"tag": {"enum": ["a", "b"]}},
                "required": ["tag"],
            },
        }
    )
    tools = {**_reading(output), "use": use}
    program, task = read_program(source), read_task("n", {}, goal)
    first = verify(program, tools, task)
    assert {link.verdict for link in first.links} == {"proven"}
    kept = inside.cache_info()
    assert verify(program, tools, task) == first
    again = inside.cache_info()
    assert (again.misses - kept.misses, again.hits - kept.hits) == (0, asked)


@pytest.mark.parametrize(
    "beside",
    [
        pytest.param({"type": "integer", "multipleOf": 2**60 + 1}, marks=pytest.mark.left_open),
        {"type": "array", "uniqueItems": True},
        {"type": "integer"},
    ],
    ids=["multiple", "unique", "plain"],
)
def test_a_value_found_refutes_a_link_on_a_field_beside_one_a_predicate_reads(
    beside: dict[str, Any],
) -> None:
    """A whole value holding the field's outside its target is a proof, whatever reads the rest."""
    fields = {"a": beside, "b": {"type": "integer", "minimum": 0}}
    look = {"type": "object", "properties": fields, "required": ["a", "b"]}
    task = read_task("look", {}, {"type": "integer", "maximum": 5})
    (link,) = verify(read_program("c1 = look()\nreturn c1.b\n"), _looked(look), task).links
    assert (link.verdict, link.counterexample) == ("refuted", (6,))


def test_a_member_is_shown_by_a_value_found_and_refused_by_its_field(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The belief is asked whole of neither: a witness is many of them, each dear."""
    asked = []
    belief = verifier._Walk.belief
    monkeypatch.setattr(
        verifier._Walk, "belief", lambda self, *a: asked.append(a[1]) or belief(self, *a)
    )
    task = read_task("look", {}, {"const": "open"})
    source = (
        "c1 = look()\n"
        "if c1.at.total in (3, 9):\n    return c1.status\n"
        'if c1.status in ("lost",):\n    return c1.at.total\n'
        "return c1.note\n"
    )
    links = verify(read_program(source), _looked(_LOOKED), task).links
    assert [link.verdict for link in links] == ["refuted"] * 3
    assert all(link.counterexample for link in links)
    assert asked == []


def test_a_value_found_keeps_each_field_the_program_is_shown_with() -> None:
    """Two fields a schema ties hold their values together or not at all: no value found
    carries the record `pay` refuses, 1 and 2, and the schemas list every record the call can
    make, of which valgebra proves no result carries that one, so the link is proven."""
    tied = {
        "type": "object",
        "properties": {"a": {"enum": [1, 2]}, "b": {"enum": [1, 2]}},
        "required": ["a", "b"],
        "oneOf": [{"properties": {"a": {"const": n}, "b": {"const": n}}} for n in (1, 2)],
    }
    pay = {
        "name": "pay",
        "inputSchema": {
            "type": "object",
            "properties": {"a": {"enum": [1, 2]}, "b": {"enum": [1, 2]}},
            "required": ["a", "b"],
            "not": {"properties": {"a": {"const": 1}, "b": {"const": 2}}, "required": ["a", "b"]},
        },
        "outputSchema": {"type": "object"},
    }
    tools = {**_looked(tied), "pay": read_contract(pay)}
    program = read_program("c1 = look()\nc2 = pay(a=c1.a, b=c1.b)\nreturn c2\n")
    (record,) = [
        link
        for link in verify(program, tools, read_task("pay", {}, True)).links
        if link.claim.startswith("the arguments")
    ]
    assert record.counterexample == ()
    assert record.verdict == "proven"


def test_a_slot_keeps_the_values_a_seed_draws_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every verification of a contract draws them first, so they are drawn once a seed."""
    draws = []
    draw = Sampler.draw

    def counted(self: Sampler, schema: Any, tries: int) -> list[Any]:
        if tries == verifier.DRAWS:
            draws.append(schema)
        return draw(self, schema, tries)

    monkeypatch.setattr(Sampler, "draw", counted)
    # The draws are kept for the process, so the count starts from none drawn or kept.
    monkeypatch.setattr("valgebra_planning.contracts._KEPT", {})
    monkeypatch.setattr("valgebra_planning.contracts._MET", set())
    task = read_task("look", {}, {"type": "boolean"})
    program = read_program(
        "c1 = look()\nif c1.at.total in (3, 9):\n    return c1.status\nreturn c1.note\n"
    )
    tools = _looked(_LOOKED)
    once = verify(program, tools, task)
    assert [len(link.counterexample) for link in once.links] == [1, 1]
    assert len(draws) == 2
    # The walk's draw past the slot's first values is kept the first time its path is met, so a
    # second verification and a third read it again.
    assert verify(program, tools, task).links == once.links
    assert len(draws) == 2
    assert verify(program, tools, task).links == once.links
    assert len(draws) == 2
    verify(program, tools, task, seed=7)
    assert verify(program, tools, task).links == once.links
    assert verify(program, _looked(_LOOKED), task).links == once.links


@pytest.mark.parametrize(
    ("source", "inside"),
    [
        ("c1 = look()\nreturn c1.at\n", "witness"),
        ("c1 = look()\nreturn c1.more\n", "lacking"),
        ("c1 = look()\nc2 = put(at=c1.at, like=c1.like)\nreturn c2\n", "record"),
    ],
    ids=["value", "lacking", "record"],
)
def test_a_witness_a_caller_writes_is_not_the_slots(source: str, inside: str) -> None:
    """A link's witness is its own value: writing one leaves the next verification's as it was."""
    at = {"type": "object", "properties": {"n": {"const": 1}}, "required": ["n"]}
    looked = {
        "type": "object",
        "properties": {"at": at, "like": at, "more": {"type": "integer"}},
        "required": ["at", "like"],
    }
    put = {
        "name": "put",
        "inputSchema": {
            "type": "object",
            "properties": {"at": at, "like": at},
            "not": {"required": ["at", "like"]},
        },
        "outputSchema": {"type": "string"},
    }
    tools = {**_looked(looked), "put": read_contract(put)}
    program, task = read_program(source), read_task("look", {}, {"type": "string"})

    def witness() -> Any:
        (link,) = [link for link in verify(program, tools, task).links if link.counterexample]
        return link.counterexample[0]

    first = witness()
    kept = copy.deepcopy(first)
    written = first if inside == "witness" else first["at"]
    written["extra"] = "written by the caller"
    assert witness() == kept


def test_a_slot_s_kept_draws_are_those_a_seeded_stream_draws() -> None:
    """By any seed and count in turn, and what the stream draws next is what it drew next.

    The schema names a definition of its root's, which the draw reads there.
    """
    note = {"$ref": "#/$defs/note"}
    defined = _LOOKED | {"$defs": {"note": _LOOKED["properties"]["note"]}}
    slot = _looked(defined | {"properties": _LOOKED["properties"] | {"note": note}})["look"].result(
        "note"
    )
    assert slot.schema == note
    for seed, tries in ((0, 4), (0, 9), (7, 9), (0, 4), (0, 4)):
        rng = random.Random(seed)
        values, state = slot.stream(seed, tries)
        assert list(values) == Sampler(slot.root, rng).draw(slot.schema, tries)
        assert state == rng.getstate()


def test_a_witness_is_the_one_a_walk_s_stream_draws(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first draw of a walk is kept and the next goes on from where it left the stream."""
    monkeypatch.setattr(verifier._Walk, "shrunk", lambda *a: a[-1])
    code = {"type": "string", "pattern": "^[a-z]{8}$"}
    fields = {"code": {"$ref": "#/$defs/code"}, "ok": {"type": "boolean"}}
    looked = {"type": "object", "properties": fields, "required": ["code", "ok"]}
    tools = _looked(looked | {"$defs": {"code": code}})
    program = read_program(
        "c1 = look()\nif c1.ok in (True,):\n    return c1.code\nreturn c1.code\n"
    )
    rng = random.Random(0)
    drawn = [Sampler(code, rng).draw(code, verifier.DRAWS)[0] for _ in range(2)]
    assert drawn[0] != drawn[1]
    for _ in range(2):
        links = verify(program, tools, read_task("look", {}, {"type": "boolean"})).links
        assert [link.counterexample for link in links] == [(value,) for value in drawn]


def test_a_value_drawn_for_an_object_is_no_witness_where_a_test_inside_it_refuses_it() -> None:
    """Moving the tested field into its set makes another object, so it shows nothing of this."""
    program = read_program("c1 = look()\nif c1.at.total in (3, 9):\n    return c1.at\nstop(c1)\n")
    tools = _looked(_LOOKED)

    def goal(total: dict[str, Any]) -> Link:
        output = {"type": "object", "properties": {"total": total}}
        return verify(program, tools, read_task("look", {}, output)).links[0]

    held, narrower = goal({"enum": [3, 9]}), goal({"const": 3})
    assert (held.verdict, held.counterexample) == ("proven", ())
    assert (narrower.verdict, narrower.counterexample) == ("refuted", ({"total": 9},))


def _nested(members: list[dict[str, int]], x: dict[str, Any]) -> dict[str, Any]:
    """Return the tools of a program testing a result's `a` into `chk.x` and its `a.b` apart.

    `a` is one of ``members``, each holding `b` and `c`; `two.v` holds 2 alone.
    """
    a = {
        "type": "object",
        "properties": {"b": {"enum": [1, 2]}, "c": {"enum": [5, 6]}},
        "required": ["b", "c"],
        "enum": members,
    }
    tools = _looked({"type": "object", "properties": {"a": a}, "required": ["a"]})
    for name, key, value in (("chk", "x", x), ("two", "v", {"const": 2})):
        spec = {"type": "object", "properties": {key: value}, "required": [key]}
        tools[name] = read_contract({"name": name, "inputSchema": spec})
    return tools


@pytest.mark.parametrize("outer", [True, False], ids=["record-first", "field-first"])
def test_a_value_found_carries_a_field_tested_inside_a_tested_record(
    monkeypatch: pytest.MonkeyPatch, *, outer: bool
) -> None:
    """The `a` of a value found carries `b` 1 under both tests, as each value of the belief does,
    so it is the member with `c` 6, whatever order the tests come in."""
    asked = []
    belief = verifier._Walk.belief
    monkeypatch.setattr(
        verifier._Walk, "belief", lambda self, *a: asked.append(a[1]) or belief(self, *a)
    )
    first, second = ("c1.a in chk.x", "c1.a.b in (1,)")[:: 1 if outer else -1]
    tested = f"if {first}:\n    if {second}:\n        return c1.a.c\n    stop(c1)\n"
    source = f"c1 = look()\n{tested}stop(c1)\n"
    x = {"type": "object", "properties": {"c": {"enum": [5, 6]}}}
    tools = _nested([{"b": 2, "c": 5}, {"b": 1, "c": 6}], x)
    (link,) = verify(read_program(source), tools, read_task("c", {}, {"const": 5})).links
    assert (link.verdict, link.counterexample, asked) == ("refuted", (6,), [])


def test_a_value_found_keeps_a_tested_record_inside_its_test() -> None:
    """`chk.x` keeps the `a` whose `b` is 2, so no value is tested into `b` 1 after it: a value
    whose `a` were met with `chk.x` and then given `b` 1 lies in the result's set and in neither
    test, and would show `two` called with 1 and the return reached."""
    source = (
        "c1 = look()\nif c1.a in chk.x:\n    if c1.a.b in (1,):\n        u = two(v=c1.a.b)\n"
        "        return c1\n    stop(c1)\nstop(c1)\n"
    )
    members = [{"b": 2, "c": 5}, {"b": 1, "c": 5}]
    tools = _nested(members, {"type": "object", "properties": {"b": {"const": 2}}})
    task = read_task("a", {}, {"type": "object"})
    checked = verify(read_program(source), tools, task)
    assert ([link.verdict for link in checked.links], checked.returns) == (["proven"] * 2, ())
    for member in members:
        calls = {"look": lambda member=member: {"a": member}, "two": lambda **_: {}}
        assert run(read_program(source), tools, task, {}, calls).outcome == "stopped"


#: A run's flags: two booleans held on every run, one that may be null, one a run may lack.
RUN_FLAGS = read_contract(
    {
        "name": "get_run",
        "inputSchema": {
            "type": "object",
            "properties": {"run_id": {"type": "string"}},
            "required": ["run_id"],
        },
        "outputSchema": {
            "type": "object",
            "properties": {
                "approved": {"type": "boolean"},
                "finished": {"type": "boolean"},
                "maybe": {"type": ["boolean", "null"]},
                "deleted": {"type": "boolean"},
            },
            "required": ["approved", "finished", "maybe"],
        },
    }
)


def test_a_return_names_each_other_value_held_inside_the_goal_where_asked() -> None:
    # The goal does not tell `finished` from `approved`, the one the plan returns; `maybe` only
    # meets the goal, and `deleted` is never shown present, so neither ties.
    tools = {"get_run": RUN_FLAGS}
    task = read_task("deleted", {"run_id": {"type": "string"}}, {"type": "boolean"})
    found = plan(tools, task)
    assert found.program is not None
    assert render(found.program).splitlines()[-1] == "return c1.approved"
    checked = verify(found.program, tools, task, ties=True)
    assert checked.tied == (Tie("", "c1.approved", ("c1.finished",)),)
    assert verify(found.program, tools, task).tied == ()


def _unproven(checked: verifier.Verification) -> list[tuple[str, str, str]]:
    """Return where each link not proven stands, its claim and its verdict."""
    return [
        (link.where, link.claim, link.verdict) for link in checked.links if link.verdict != "proven"
    ]


def _taking(output: dict[str, Any], taken: object) -> dict[str, Any]:
    """Return `g`, returning ``output``, and `take`, whose one argument `v` lies in ``taken``."""
    spec = {
        "name": "take",
        "inputSchema": {"type": "object", "properties": {"v": taken}, "required": ["v"]},
    }
    return {**_reading(output), "take": read_contract(spec)}


#: A task asking for any value, the argument a nonnegative integer fills, and the task's intent
#: fixing a refund's status.
ANY_VALUE = read_task("any", {}, True)
NONNEGATIVE = {"type": "integer", "minimum": 0}
SHIPPED = {"refund": {"status": "shipped"}}


def test_a_return_is_read_from_an_input_it_reaches_along_two_bindings() -> None:
    # `c2` reads `order_id` itself and through `c1`, so the walk back from it meets the input
    # twice and reads it once.
    task = read_task("refund", {"order_id": ORDER_ID}, TASK.goal_schema, reads=["order_id"])
    links = verify(GUARDED, TOOLS, task).links
    assert [(link.where, link.verdict) for link in links if "is read from" in link.claim] == [
        ("then", "proven")
    ]


def test_a_loop_over_a_value_the_program_does_not_hold_is_refuted_and_walked_no_further() -> None:
    source = (
        "c1 = find_order(order_id=order_id)\n"
        "for x in c1.order.items:\n"
        "    c2 = refund(order_id=order_id, status=x)\n"
        "return c1.order.status\n"
    )
    checked = verify(read_program(source), TOOLS, TASK)
    assert _unproven(checked) == [("", "c1.order.items is a value the program holds", "refuted")]
    assert (checked.returns, checked.gaps) == ((), ())


def test_an_argument_the_walk_cannot_read_tells_two_attempts_apart_nowhere() -> None:
    # The first attempt's `order_id` reads no value, so the call in its error block, on the same
    # status, may be the same call made again: a retry of a tool that may act.
    source = (
        "try:\n"
        '    c1 = refund(order_id=c9.order_id, status="shipped")\n'
        "except ToolError:\n"
        '    c2 = refund(order_id=order_id, status="shipped")\n'
        "    return c2.refund_id\n"
        "return c1.refund_id\n"
    )
    assert _unproven(verify(read_program(source), TOOLS, TASK)) == [
        ("", "c9.order_id is a value the program holds", "refuted"),
        ("error:refund", "refund may be retried", "refuted"),
    ]


def test_a_constant_for_an_argument_the_tool_lacks_is_refuted_as_the_argument() -> None:
    source = 'c1 = refund(order_id=order_id, status="shipped", note="x")\nreturn c1.refund_id\n'
    checked = verify(read_program(source), TOOLS, TASK)
    assert _unproven(checked) == [("", "refund.note is an argument", "refuted")]
    assert not [link for link in checked.links if "<= refund.note" in link.claim]


def test_an_argument_the_task_fixes_is_proven_of_a_held_value_only_inside_the_constant() -> None:
    fixed = read_task("refund", {"order_id": ORDER_ID}, TASK.goal_schema, constants=SHIPPED)
    claim = "refund.status is the task's 'shipped'"
    guarded = verify(GUARDED, TOOLS, fixed).links
    assert [(link.where, link.verdict) for link in guarded if link.claim == claim] == [
        ("then", "proven")
    ]
    naive = Block((FIND, REFUND), Return(Ref("c2", ("refund_id",))))
    (refuted,) = [link for link in verify(naive, TOOLS, fixed).links if link.claim == claim]
    assert refuted.verdict == "refuted"
    assert refuted.counterexample[0] in {"open", "lost"}
    # A value the program does not hold is refuted where it is bound, and asked of its argument
    # as though it were there; the task's constant is asked of no set.
    noted = Call("refund", (("order_id", Ref("order_id")), ("status", Ref("c1", ("note",)))), "c2")
    unheld = verify(Block((FIND, noted), Return(Ref("c2", ("refund_id",)))), TOOLS, fixed)
    assert {claim for _, claim, _ in _unproven(unheld)} == {
        "c1.note is a value the program holds",
        "c1.note <= refund.status",
    }


@pytest.mark.parametrize(
    ("fixed", "written", "same"),
    [
        (1, "1.0", True),
        (0, "-0.0", True),
        (1.0, "1", True),
        (1, "2", False),
        (1, "1.5", False),
        (1, "True", False),
    ],
)
def test_a_constant_the_task_fixes_is_compared_as_the_json_value_the_run_compares(
    fixed: object, written: str, *, same: bool
) -> None:
    """Two numbers of one value are one JSON value, and a boolean is no number (JSON Schema
    2020-12 Core, §4.2.2), as the runner holds an argument to the task's constant."""
    act = read_contract(
        {
            "name": "act",
            "inputSchema": {"type": "object", "properties": {"n": {}}, "required": ["n"]},
            "annotations": {"readOnlyHint": True},
        }
    )
    task = read_task("t", {}, True, constants={"act": {"n": fixed}})
    program = read_program(f"c1 = act(n={written})\nreturn c1\n")
    (link,) = [link for link in verify(program, {"act": act}, task).links if "task's" in link.claim]
    assert link.verdict == ("proven" if same else "refuted")
    ran = run(program, {"act": act}, task, {}, {"act": lambda **_: None})
    assert (ran.outcome == "returned") is same


@pytest.mark.parametrize(
    ("first", "then", "same"),
    [
        ("1", "1.0", True),
        ("0", "-0.0", True),
        ("2.0", "2", True),
        ("[1, 2]", "[1.0, 2]", True),
        ('{"a": 0}', '{"a": -0.0}', True),
        ("1", "2", False),
        ("1", "1.5", False),
        ("[1]", "[1.5]", False),
        ('{"a": 1}', '{"a": 1.5}', False),
    ],
)
def test_a_literal_key_is_the_json_value_the_run_compares(
    first: str, then: str, *, same: bool
) -> None:
    """A flow rule's `key` and a policy's `per` read a literal as the runner does, a JSON value:
    numbers by their value, at any depth of an array or an object."""
    number = {"type": "object", "properties": {"id": {}}, "required": ["id"]}
    shown = {"type": "object", "properties": {"d": {"type": "number"}}, "required": ["d"]}
    taking = {"type": "object", "properties": {"id": {}, "d": {"type": "number"}}}
    read = {"readOnlyHint": True}
    tools = {
        "measure": read_contract(
            {"name": "measure", "inputSchema": number, "outputSchema": shown, "annotations": read}
        ),
        "act": read_contract(
            {"name": "act", "inputSchema": {**taking, "required": ["id", "d"]}, "annotations": read}
        ),
        "ask": read_contract({"name": "ask", "inputSchema": number, "annotations": read}),
    }
    made = {"measure": lambda **_: {"d": 2.0}, "act": lambda **_: None, "ask": lambda **_: {}}
    task = read_task("t", {}, True)
    keyed = read_flow(
        {
            "name": "keyed",
            "sources": ["measure"],
            "sink": {"tool": "act", "argument": "d"},
            "only": True,
            "key": "id",
        }
    )
    asked = read_policy(
        {
            "name": "asked",
            "initial": "unasked",
            "bad": ["violated"],
            "per": "id",
            "transitions": [
                {"from": "unasked", "tool": "ask", "to": "yes"},
                {"from": "yes", "tool": "measure", "to": "unasked"},
                {"from": "unasked", "tool": "measure", "to": "violated"},
            ],
        }
    )
    flowed = read_program(f"c1 = measure(id={first})\nc2 = act(id={then}, d=c1.d)\nreturn c1\n")
    assert verify(flowed, tools, task, flows=[keyed]).verified is same
    assert (run(flowed, tools, task, {}, made, flows=[keyed]).outcome == "returned") is same
    policed = read_program(f"c1 = ask(id={first})\nc2 = measure(id={then})\nreturn c2\n")
    assert verify(policed, tools, task, policies=[asked]).verified is same
    assert (run(policed, tools, task, {}, made, policies=[asked]).outcome == "returned") is same


def test_a_constant_beside_a_held_value_refutes_a_record_with_the_constant_in_place() -> None:
    # Where `x` is 1 `y` must be 1 too, and `r.b` is any integer: the record a call makes holds
    # the constant where the program writes it.
    holding_b = {"type": "object", "properties": {"b": {"type": "integer"}}, "required": ["b"]}
    pair = read_contract(
        {
            "name": "pair",
            "inputSchema": {
                "type": "object",
                "required": ["x", "y"],
                "properties": {"x": {"enum": [1, 2]}, "y": {"type": "integer"}},
                "if": {"properties": {"x": {"const": 1}}},
                "then": {"properties": {"y": {"const": 1}}},
            },
        }
    )
    tools = {**_reading(holding_b), "pair": pair}
    links = verify(read_program("r = g()\nu = pair(x=1, y=r.b)\nreturn r"), tools, ANY_VALUE).links
    (record,) = [link for link in links if "arguments" in link.claim]
    assert record.verdict == "refuted"
    [found] = record.counterexample
    assert found["x"] == 1
    assert found["y"] != 1
    assert compile_schema(holding_b).is_valid({"b": found["y"]})


@pytest.mark.parametrize(
    ("source", "verdict"),
    [
        ("u = act(x=n, y=0)", "refuted"),
        ("u = act(x=n, y=m)", "refuted"),
        ("u = act(x=n, y=n)", "undecided"),
    ],
    ids=["a constant", "two inputs", "one input twice"],
)
def test_a_record_of_whole_values_refutes_unless_one_value_fills_two_arguments(
    source: str, verdict: str
) -> None:
    """A record no draw refutes is refuted where its arguments are apart, each a constant or a
    whole value read once: the product of their sets is every record the call makes. One value
    filling both makes only records equal at the two, so the product refutes none of them."""
    act = read_contract(
        {
            "name": "act",
            "inputSchema": {
                "type": "object",
                "required": ["x", "y"],
                "properties": {"x": {"type": "integer"}, "y": {"type": "integer"}},
                "not": {
                    "required": ["x", "y"],
                    "properties": {"x": {"const": 123456789}, "y": {"const": 0}},
                },
            },
        }
    )
    task = read_task("act", {"n": {"type": "integer"}, "m": {"type": "integer"}}, True)
    links = verify(read_program(f"{source}\nreturn n\n"), {"act": act}, task).links
    (record,) = [link for link in links if "arguments" in link.claim]
    assert (record.verdict, record.counterexample) == (verdict, ())


def test_a_field_refused_apart_from_its_resource_is_asked_of_the_root() -> None:
    """The field refers into the resource its root's `$id` names, which no document holds once
    the field is read apart: it takes any value, and the root, read whole, decides the link."""
    identified = {
        "$id": "https://example.com/result",
        "type": "object",
        "$defs": {"leaf": {"type": "integer"}},
        "properties": {"a": {"$ref": "#/$defs/leaf"}},
        "required": ["a"],
    }
    tools, program = _reading(identified), read_program("r = g()\nreturn r.a\n")
    (whole,) = verify(program, tools, read_task("n", {}, {"type": "integer"})).links
    assert whole.verdict == "proven"
    positive = read_task("n", {}, NONNEGATIVE)
    (refuted,) = verify(program, tools, positive, examples={"r.a": [-5]}).links
    assert (refuted.verdict, refuted.counterexample) == ("refuted", (-1,))


def test_past_the_bound_a_set_a_test_left_is_asked_its_emptiness_each_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The kept answers are full, so the set a test left is asked again and its answer not kept.
    asked: list[object] = []

    def counted(values: Validator[Any]) -> str:
        asked.append(values)
        return emptiness(values)

    full: dict[Any, str] = dict.fromkeys(range(verifier._REFS), "undecided")
    monkeypatch.setattr(verifier, "emptiness", counted)
    monkeypatch.setattr(verifier, "_EMPTIED", full)
    program = read_program('r = g()\nif "a" in r:\n    return r.a\nstop(r)\n')
    task = read_task("n", {}, {"type": "integer"})
    for _ in range(2):
        checked = verify(program, _reading(HOLDING_A), task)
        assert (checked.proven, checked.gaps) == (True, ())
    assert len(asked) == 2
    assert len(full) == verifier._REFS


#: `move` and `go` take a robot somewhere, `go` returning whether it arrived; `where` and `peek`
#: read where it stands, `peek` returning no value the program reads, as `move` does.
TO = {"type": "object", "properties": {"to": {"type": "string"}}, "required": ["to"]}
AT = {"type": "object", "properties": {"at": {"type": "string"}}, "required": ["at"]}
ARRIVING = {
    contract.name: contract
    for contract in map(
        read_contract,
        [
            {"name": "move", "inputSchema": TO},
            {
                "name": "go",
                "inputSchema": TO,
                "outputSchema": {
                    "type": "object",
                    "properties": {"ok": {"type": "boolean"}},
                    "required": ["ok"],
                },
            },
            {
                "name": "where",
                "annotations": {"readOnlyHint": True},
                "inputSchema": AT,
                "outputSchema": {
                    "type": "object",
                    "properties": {"here": {"type": "boolean"}},
                    "required": ["here"],
                },
            },
            {"name": "peek", "annotations": {"readOnlyHint": True}, "inputSchema": AT},
        ],
    )
}
ARRIVE = read_task("arrive", {"p": {"type": "string"}}, {"const": True})


def _arrived(after: str, read: str, source: str) -> verifier.Verification:
    """Verify ``source`` under the library's claim: ``read`` shows the robot ``after`` moved."""
    post = read_postcondition(
        {
            "after": after,
            "read": read,
            "with": {"at": "to"},
            "when": {"properties": {"ok": {"const": True}}, "required": ["ok"]},
            "shows": {"properties": {"here": {"const": True}}},
        },
        ARRIVING,
    )
    return verify(read_program(source), ARRIVING, ARRIVE, postconditions=[post])


def test_a_read_after_a_call_whose_result_the_program_does_not_hold_is_shown_nothing() -> None:
    # No value `move` returns is held, so none is shown inside the claim's `when`.
    moved = _arrived("move", "where", "c1 = move(to=p)\nc2 = where(at=p)\nreturn c2.here\n")
    (returned,) = [link for link in moved.links if link.claim.startswith("return")]
    assert (returned.verdict, returned.counterexample, returned.assumed) == (
        "refuted",
        (False,),
        (),
    )
    went = _arrived(
        "go",
        "where",
        "c1 = go(to=p)\nif c1.ok in (True,):\n    c2 = where(at=p)\n    return c2.here\nstop(c1)\n",
    )
    (returned,) = [link for link in went.links if link.claim.startswith("return")]
    assert (returned.verdict, returned.assumed) == ("proven", ("the postcondition of go on where",))


def test_each_side_of_a_test_names_the_postcondition_its_value_was_narrowed_by() -> None:
    source = (
        "c1 = go(to=p)\n"
        "if c1.ok in (True,):\n"
        "    c2 = where(at=p)\n"
        '    if "more" in c2:\n'
        "        return c2.here\n"
        "    else:\n"
        "        return c2.here\n"
        "stop(c1)\n"
    )
    links = _arrived("go", "where", source).links
    assert [(link.where, link.assumed) for link in links if link.claim.startswith("return")] == [
        ("then.then", ("the postcondition of go on where",)),
        ("then.else", ("the postcondition of go on where",)),
    ]


@pytest.mark.parametrize(
    ("to", "at", "same"),
    [("1", "1.0", True), ("1.0", "1", True), ("0", "-0.0", True), ("1", "1.5", False)],
)
def test_a_read_on_a_literal_is_under_a_claim_where_the_literals_are_one_json_value(
    to: str, at: str, *, same: bool
) -> None:
    """`where(at=1.0)` after `go(to=1)` is the read the claim names, as the runner holds it."""

    def number(key: str) -> dict[str, Any]:
        return {"type": "object", "properties": {key: {"type": "number"}}, "required": [key]}

    ok = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    here = {"type": "object", "properties": {"here": {"type": "boolean"}}, "required": ["here"]}
    tools = {
        "go": read_contract({"name": "go", "inputSchema": number("to"), "outputSchema": ok}),
        "where": read_contract(
            {
                "name": "where",
                "inputSchema": number("at"),
                "outputSchema": here,
                "annotations": {"readOnlyHint": True},
            }
        ),
    }
    post = read_postcondition(
        {
            "after": "go",
            "read": "where",
            "with": {"at": "to"},
            "when": {"properties": {"ok": {"const": True}}, "required": ["ok"]},
            "shows": {"properties": {"here": {"const": True}}},
        },
        tools,
    )
    read = f"if c1.ok in (True,):\n    c2 = where(at={at})\n    return c2.here\n"
    source = f"c1 = go(to={to})\n{read}stop(c1)\n"
    program, task = read_program(source), read_task("arrive", {}, {"const": True})
    (returned,) = [
        link
        for link in verify(program, tools, task, postconditions=[post]).links
        if link.claim.startswith("return")
    ]
    assert returned.verdict == ("proven" if same else "refuted")
    # A read on another value is no read the claim names: the runner holds nothing of it.
    calls = {"go": lambda **_: {"ok": True}, "where": lambda **_: {"here": False}}
    ran = run(program, tools, task, {}, calls, postconditions=[post])
    assert any("postcondition" in broken for broken in ran.broken) is same


def test_a_read_whose_result_the_program_does_not_hold_holds_nothing_a_claim_shows() -> None:
    peeked = _arrived(
        "go",
        "peek",
        "c1 = go(to=p)\nif c1.ok in (True,):\n    c2 = peek(at=p)\n    return c2.here\nstop(c1)\n",
    )
    assert _unproven(peeked) == [("then", "c2.here is a value the program holds", "refuted")]
    assert peeked.returns == ()


def test_a_rule_on_its_sources_asks_nothing_of_a_literal_nor_of_a_value_the_program_lacks() -> None:
    statuses = read_flow(
        {
            "name": "statuses",
            "sources": ["find_order"],
            "sink": {"tool": "refund", "argument": "status"},
        }
    )

    def flowed(status: str) -> list[tuple[str, str]]:
        source = (
            "c1 = find_order(order_id=order_id)\n"
            f"c2 = refund(order_id=order_id, status={status})\n"
            "return c2.refund_id\n"
        )
        links = verify(read_program(source), TOOLS, TASK, flows=[statuses]).links
        return [(link.claim, link.verdict) for link in links if link.claim.startswith("flow")]

    assert flowed("c1.order.status") == [
        ("flow statuses: c1.order.status from find_order reaches refund.status", "refuted")
    ]
    assert flowed('"shipped"') == []
    assert flowed("c1.order.note") == []


@pytest.mark.parametrize(
    ("endorsed", "verdict"),
    [({"type": "number", "minimum": 0, "maximum": 1}, "proven"), ({"maximum": 0.5}, "refuted")],
    ids=["every distance", "a short one"],
)
def test_a_reading_an_action_left_stale_reaches_a_fresh_sink_only_inside_the_endorsed_set(
    endorsed: dict[str, Any], verdict: str
) -> None:
    distance = {"type": "number", "minimum": 0, "maximum": 1}
    rule = read_flow(
        {
            "name": "measured",
            "sources": ["measure"],
            "sink": {"tool": "grasp", "argument": "d"},
            "only": True,
            "fresh": True,
            "endorsed": endorsed,
        }
    )
    robot = {
        contract.name: contract
        for contract in map(
            read_contract,
            [
                {
                    "name": "measure",
                    "annotations": {"readOnlyHint": True},
                    "inputSchema": {"type": "object"},
                    "outputSchema": {
                        "type": "object",
                        "properties": {"d": distance},
                        "required": ["d"],
                    },
                },
                {"name": "walk", "inputSchema": {"type": "object"}},
                {
                    "name": "grasp",
                    "inputSchema": {
                        "type": "object",
                        "properties": {"d": {"type": "number"}},
                        "required": ["d"],
                    },
                },
            ],
        )
    }
    source = "c1 = measure()\nc2 = walk()\nc3 = grasp(d=c1.d)\nreturn c1\n"
    links = verify(read_program(source), robot, ANY_VALUE, flows=[rule]).links
    (link,) = [link for link in links if link.claim.startswith("flow")]
    assert (link.claim, link.verdict) == (
        "flow measured: c1.d from measure reaches grasp.d",
        verdict,
    )
    for found in link.counterexample:
        assert compile_schema(distance).is_valid(found)
        assert not compile_schema(endorsed).is_valid(found)


#: A grasp spends its own object's yes, and a grasp needs a log of any object first.
OBJECT_ID = {"type": "string", "pattern": "^obj_[0-9]+$"}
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
        ],
    }
)
LOGGED = read_policy(
    {
        "name": "a grasp is logged first",
        "initial": "quiet",
        "bad": ["unlogged"],
        "transitions": [
            {"from": "quiet", "tool": "log", "to": "logged"},
            {"from": "quiet", "tool": "grasp", "to": "unlogged"},
        ],
    }
)
HANDLING = {
    name: read_contract(
        {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": {"object_id": OBJECT_ID},
                "required": ["object_id"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"done": {"type": "boolean"}},
                "required": ["done"],
            },
        }
    )
    for name in ("confirm", "grasp", "log")
}
HANDLE = read_task("grasp", {"first": OBJECT_ID, "second": OBJECT_ID}, OBJECT_ID)


def _policed(source: str, *policies: Any) -> dict[str, str]:
    """Return each policy link's claim and verdict over ``source``."""
    links = verify(read_program(source), HANDLING, HANDLE, policies=policies).links
    return {link.claim: link.verdict for link in links if link.claim.startswith("policy")}


@pytest.mark.parametrize(("grasped", "yes"), [("first", "proven"), ("second", "undecided")])
@pytest.mark.parametrize("plain_first", [True, False], ids=["plain first", "plain last"])
def test_a_policy_with_per_beside_one_without_reads_its_own_key(
    grasped: str, yes: str, *, plain_first: bool
) -> None:
    # `second` may be `first` or not, so its grasp may spend the yes `first` was given or none,
    # whichever of the two policies comes first.
    policies = (LOGGED, ASKED) if plain_first else (ASKED, LOGGED)
    source = (
        "c1 = log(object_id=first)\n"
        "c2 = confirm(object_id=first)\n"
        f"c3 = grasp(object_id={grasped})\n"
        "return first\n"
    )
    assert _policed(source, *policies) == {
        "policy a grasp is logged first holds": "proven",
        "policy a grasp needs its own yes holds": yes,
    }


@pytest.mark.parametrize(
    ("grasped", "verdict"), [("first", "proven"), ("c1.other", "undecided"), ("third", "undecided")]
)
def test_a_key_the_walk_cannot_name_steps_its_policy_as_one_set_of_states(
    grasped: str, verdict: str
) -> None:
    # `c1` holds no `other` and the task no `third`: the grasp's object may be the one given a
    # yes or another, so the policy may end violated.
    source = f"c1 = confirm(object_id=first)\nc2 = grasp(object_id={grasped})\nreturn first\n"
    assert _policed(source, ASKED) == {"policy a grasp needs its own yes holds": verdict}


def test_a_witness_is_shrunk_through_a_bounded_number_of_steps() -> None:
    # Each step halves the value given, so the witness shown is the one the last step reached.
    held = {"type": "object", "properties": {"v": {"type": "integer"}}, "required": ["v"]}
    tools = _taking(held, {"const": 0})
    program = read_program("c1 = g()\nc2 = take(v=c1.v)\nreturn c1\n")
    links = verify(program, tools, ANY_VALUE, examples={"c1.v": [2**80]}).links
    (refuted,) = [link for link in links if link.claim == "c1.v <= take.v"]
    assert refuted.counterexample == (2 ** (80 - verifier._SHRINKS),)


def test_a_record_lacking_a_field_is_shrunk_through_a_bounded_number_of_steps() -> None:
    # `n` is required and positive, so each step halves it, and the record keeps lacking `k`.
    counted = {
        "type": "object",
        "properties": {"n": {"type": "integer", "minimum": 1}, "k": {"type": "string"}},
        "required": ["n"],
    }
    program = read_program("c1 = g()\nreturn c1.k\n")
    links = verify(program, _reading(counted), ANY_VALUE, examples={"c1": [{"n": 2**80}]}).links
    assert [link.counterexample for link in links] == [({"n": 2 ** (80 - verifier._SHRINKS)},)]


#: A result whose `a` is a text or a record, which lacks `b` only where `t` is 2, and then holds
#: `w` only as 7; `x` in it requires `b`. `t` lists 2 first, so the result the contract shows is
#: one whose `a` may lack `b`.
TIED_RECORD = {
    "type": "object",
    "properties": {
        "t": {"enum": [2, 1]},
        "a": {
            "type": ["object", "string"],
            "properties": {
                "b": {"type": "integer"},
                "w": {"type": "integer"},
                "x": {"type": "integer"},
            },
            "dependentRequired": {"x": ["b"]},
        },
    },
    "required": ["t", "a"],
    "if": {"properties": {"t": {"const": 1}}},
    "then": {"properties": {"a": {"type": "object", "required": ["b"]}}},
    "else": {"properties": {"a": {"properties": {"w": {"const": 7}}}}},
}


def test_a_record_lacking_a_field_is_an_object_its_own_set_holds_each_asked_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A text lacks no key, a record its own set refuses bare is no witness, and a record bare
    of the key already asked is not asked again; the root's belief is asked of the rest."""
    asked: list[Any] = []
    member = verifier._Walk.member

    def counted(self: Any, env: Any, variable: str, given: Any) -> bool:
        if variable == "c1":
            asked.append(given[0][1])
        return member(self, env, variable, given)

    monkeypatch.setattr(verifier._Walk, "member", counted)
    monkeypatch.setattr(verifier._Walk, "lacking_shrunk", lambda *a: a[-1])
    tried = ["text", {"x": 1, "b": 2}, {"w": 3, "b": 1}, {"w": 3, "b": 2}, {"w": 7, "b": 1}]
    program = read_program("c1 = g()\nreturn c1.a.b\n")
    (link,) = verify(program, _reading(TIED_RECORD), ANY_VALUE, examples={"c1.a": tried}).links
    assert (link.claim, link.verdict) == ("c1.a.b is a value the program holds", "refuted")
    assert link.counterexample == ({"w": 7},)
    assert asked == [{"w": 3}, {"w": 7}]


#: An array of items holding `z`, each lacking `k` only where `z` is 123456: a tie the array
#: states through an `anyOf` of one branch, which the slot walk does not read.
LACKING_K = {
    "type": "object",
    "properties": {
        "rs": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"k": {"type": "string"}, "z": {"type": "integer"}},
                "required": ["z"],
            },
            "anyOf": [
                {
                    "items": {
                        "if": {"not": {"required": ["k"]}},
                        "then": {"properties": {"z": {"const": 123456}}},
                    }
                }
            ],
        }
    },
    "required": ["rs"],
}


def test_an_item_lacking_a_field_is_tried_on_a_bounded_number_of_records(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each record tried for an item asks valgebra of an array holding it, so few are tried."""
    asked: list[Any] = []
    member = verifier._Walk.member

    def counted(self: Any, env: Any, variable: str, given: Any) -> bool:
        if variable == "x":
            asked.append(given)
        return member(self, env, variable, given)

    monkeypatch.setattr(verifier._Walk, "member", counted)
    program = read_program("r = g()\nfor x in r.rs:\n    u = take(v=x.k)\nstop(r)")
    links = verify(program, _taking(LACKING_K, {"type": "string"}), ANY_VALUE).links
    (link,) = [link for link in links if link.claim == "x.k is a value the program holds"]
    assert link.verdict != "proven"
    assert len(asked) == verifier._BUILT
    assert len({verifier._text(given) for given in asked}) == verifier._BUILT


def test_an_item_under_a_test_on_its_holder_whole_is_refuted_by_no_holder_from_before_it() -> None:
    """Where the result holds `k` every item is nonnegative, so the item the body passes is
    inside: the result the loop began with holds negative items, and refutes nothing here."""
    holder = {
        "type": "object",
        "properties": {"rs": {"type": "array", "items": {"type": "integer"}}, "k": {}},
        "required": ["rs"],
        "dependentSchemas": {"k": {"properties": {"rs": {"items": NONNEGATIVE}}}},
    }
    program = read_program(
        'r = g()\nfor x in r.rs:\n    if "k" in r:\n        u = take(v=x)\nstop(r)'
    )
    links = verify(program, _taking(holder, NONNEGATIVE), ANY_VALUE).links
    (link,) = [link for link in links if link.claim == "x <= take.v"]
    assert link.verdict != "refuted"
    assert link.counterexample == ()


#: A result no value drawn for lies in: its `code` matches a pattern the sampler cannot write.
UNDRAWN = {
    "type": "object",
    "properties": {
        "code": {"type": "string", "pattern": "^(?=q)qwertyuiop$"},
        "rs": {"type": "array", "items": {"type": "integer"}},
    },
    "required": ["code", "rs"],
}


def test_an_item_s_witness_is_shown_where_no_value_drawn_for_its_holder_is_a_template() -> None:
    """No result drawn serves to place the item in, and valgebra proves a result holding it."""
    assert Sampler(UNDRAWN, random.Random(0)).draw(UNDRAWN, verifier.DRAWS) == []
    program = read_program(
        "r = g()\ns = g()\n"
        "for x in r.rs:\n    u = take(v=x)\n"
        "for y in s.rs:\n    w = take(v=y)\n"
        "stop(r)"
    )
    links = verify(program, _taking(UNDRAWN, NONNEGATIVE), ANY_VALUE).links
    assert [(link.claim, link.verdict, link.counterexample) for link in links] == [
        ("x <= take.v", "refuted", (-1,)),
        ("y <= take.v", "refuted", (-1,)),
    ]


@pytest.mark.parametrize("error", [Unsupported, RecursionError])
def test_a_holder_the_sampler_refuses_still_shows_its_item_s_witness(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    """valgebra-jsonschema's sampler raises for a schema it cannot read: no result is drawn to
    place the item in, and valgebra proves a result holding it."""
    holder = {
        "type": "object",
        "properties": {"rs": {"type": "array", "items": {"type": "integer"}}},
        "required": ["rs"],
    }
    tools = _taking(holder, NONNEGATIVE)
    refused, draw = tools["g"].results[0].schema, Sampler.draw

    def refusing(self: Sampler, schema: Any, tries: int) -> list[Any]:
        if schema is refused:
            raise error(schema)
        return draw(self, schema, tries)

    monkeypatch.setattr(Sampler, "draw", refusing)
    monkeypatch.setattr("valgebra_planning.contracts._KEPT", {})
    monkeypatch.setattr("valgebra_planning.contracts._MET", set())
    program = read_program("r = g()\nfor x in r.rs:\n    u = take(v=x)\nstop(r)")
    (link,) = verify(program, tools, ANY_VALUE).links
    assert (link.verdict, link.counterexample) == ("refuted", (-1,))


@pytest.mark.parametrize("error", [Unsupported, RecursionError])
def test_a_value_the_sampler_refuses_to_draw_leaves_a_link_valgebra_s_verdict_alone(
    error: type[Exception], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The first draw of a walk and every later one find no value: each link is valgebra's.
    def refusing(*_: object) -> list[Any]:
        raise error

    monkeypatch.setattr(Sampler, "draw", refusing)
    monkeypatch.setattr("valgebra_planning.contracts._KEPT", {})
    monkeypatch.setattr("valgebra_planning.contracts._MET", set())
    named = {"type": "string", "pattern": "^g[0-9]$"}
    fields = {"v": named, "w": named}
    tools = _taking(
        {"type": "object", "properties": fields, "required": ["v", "w"]}, {"const": "g0"}
    )
    program = read_program("c1 = g()\nc2 = take(v=c1.v)\nc3 = take(v=c1.w)\nreturn c1\n")
    links = verify(program, tools, ANY_VALUE).links
    assert [(link.claim, link.verdict, link.counterexample) for link in links[:2]] == [
        ("c1.v <= take.v", "refuted", ()),
        ("c1.w <= take.v", "refuted", ()),
    ]


def test_an_iteration_ended_outside_a_loop_is_refuted() -> None:
    # The reader refuses `continue` outside a loop, but a program built of `Block` and `Next`
    # holds one, and a run breaks there: such a path neither returns nor stops, and was proven.
    checked = verify(Block((FIND,), Next()), TOOLS, TASK)
    assert not checked.proven
    assert (checked.links[-1].claim, checked.links[-1].verdict) == (
        "next ends an iteration of a loop",
        "refuted",
    )
    # Inside a loop the same end is the iteration's.
    listed = read_task("t", {"xs": {"type": "array", "items": {"type": "string"}}}, True)
    looped = Block((), For(Ref("xs"), "x", Block((), Next()), Block((), Stop(Ref("xs")))))
    claims = [link.claim for link in verify(looped, TOOLS, listed).links]
    assert "next ends an iteration of a loop" not in claims


@pytest.mark.parametrize(
    "output",
    [
        {
            "$id": "https://example.com/out",
            "type": "object",
            "$defs": {"leaf": {"type": "integer"}},
            "properties": {"a": {"$ref": "#/$defs/leaf"}, "n": {"type": "integer"}},
            "required": ["n"],
        },
        {
            "$ref": "#/$defs/R",
            "$defs": {
                "R": {
                    "$id": "https://example.com/r",
                    "type": "object",
                    "$defs": {"U": {"type": "integer"}},
                    "properties": {"a": {"$ref": "#/$defs/U"}, "n": {"type": "integer"}},
                    "required": ["n"],
                }
            },
        },
    ],
    ids=["under-the-root-s-id", "under-a-record-s-own-id"],
)
def test_a_field_resolving_only_in_its_own_resource_is_walked_and_planned(output: Any) -> None:
    # The field `a` resolves only inside the resource its record names, which the companion
    # refuses read apart from it: showing the values a key test meets asked it so, and raised.
    tools = {
        "g": read_contract(
            {
                "name": "g",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": output,
            }
        )
    }
    task = read_task("a", {}, {"type": "integer"})
    tested = read_program('r = g()\nif "a" in r:\n    return r.a\nelse:\n    stop(r)\n')
    assert [link.claim for link in verify(tested, tools, task).links] == ["return r.a <= goal"]
    found = plan(tools, task)
    assert found.program is not None
    assert verify(found.program, tools, task).proven


def test_an_argument_the_task_fixes_bound_to_no_value_held_is_refuted_once() -> None:
    # The binding is linked as a value held where the call is bound, and the constant's link
    # asked it again: the same refutation was added twice, each with a witness of its own.
    fixed = read_task(
        "refund an order",
        {"order_id": ORDER_ID},
        {"type": "string", "pattern": "^re_"},
        constants={"refund": {"status": "shipped"}},
    )
    program = read_program(
        "c1 = find_order(order_id=order_id)\n"
        "c2 = refund(order_id=order_id, status=c1.note)\n"
        "return c2.refund_id\n"
    )
    claims = [link.claim for link in verify(program, TOOLS, fixed).links]
    assert claims.count("c1.note is a value the program holds") == 1
    # A value held is still held to the task's constant.
    held = read_program(
        "c1 = find_order(order_id=order_id)\n"
        "c2 = refund(order_id=order_id, status=c1.order.status)\n"
        "return c2.refund_id\n"
    )
    verdicts = {link.claim: link.verdict for link in verify(held, TOOLS, fixed).links}
    assert verdicts["refund.status is the task's 'shipped'"] == "refuted"


def _walk() -> verifier._Walk:
    """Return a walk over no tools, of a task taking any value."""
    return verifier._Walk({}, ANY_VALUE, {}, errors=False, policies=(), flows=())


def test_a_key_is_never_apart_from_itself() -> None:
    # A policy's instances ask a key apart only from the other keys an instance holds, so no
    # program reaches this: one key holds one value on every run, even a key bound in no value,
    # which is apart from every other.
    walk = _walk()
    empty, held = (1, ("id",)), (2, ("id",))
    slot, env = _reading({"type": "object"})["g"].result(), {}
    for key, name, values in ((empty, "c1", nothing), (held, "c2", anything)):
        ref = Ref(name, ("id",))
        env[Ref(name)] = verifier._Held(anything, slot, version=key[0])
        env[ref] = verifier._Held(values, slot)
        walk.first[key] = env[ref], ref, 1
    assert walk.apart(env, empty, held)
    assert not walk.apart(env, empty, empty)


def test_a_key_the_path_shows_no_value_of_is_apart_from_none() -> None:
    # The mint of a loop's past values is a key no call passed. A value whose name the path never
    # bound, or binds to another version it kept nothing of, lies in no set the walk can name: no
    # program reaches it, as a key is asked of a path that passed it or of what came before.
    walk = _walk()
    slot, ref = _reading({"type": "object"})["g"].result(), Ref("c1", ("id",))
    walk.first[(1, ("id",))] = verifier._Held(nothing, slot), ref, 1
    walk.first[(2, ("id",))] = verifier._Held(nothing, slot), ref, 2
    env = {Ref("c1"): verifier._Held(anything, slot, version=2), ref: verifier._Held(nothing, slot)}
    assert walk.lying(env, (2, ("id",))) is nothing
    assert walk.lying(env, (1, ("id",))) is None
    assert walk.lying({}, (2, ("id",))) is None
    assert walk.lying(env, Mint("g", ("id",))) is None
    assert not walk.apart(env, (2, ("id",)), (1, ("id",)))
    assert not walk.apart(env, (1, ("id",)), (2, ("id",)))


def test_a_variable_whose_root_the_walk_does_not_hold_is_undecided_and_holds_no_value() -> None:
    # The walk asks only of a variable an input, a call or a loop bound, so no program reaches
    # this: a variable whose root is not held, though a field below it is, is undecided against
    # any set, whatever its own set answered, and is shown holding no value.
    field = verifier._Held(anything, _reading({"type": "object"})["g"].result())
    env = {Ref("c1", ("a",)): field}
    walk = _walk()
    assert walk.asked(env, "c1", anything, None) == "undecided"
    assert walk.asked(env, "c1", anything, "subset") == "undecided"
    assert not walk.member(env, "c1", [((), {"a": 1})])
    assert not walk.member(env, "c1", [(("a",), 1)])


def test_a_call_of_a_tool_the_library_lacks_is_refuted_where_it_stands() -> None:
    shipping = Block(
        (FIND,),
        Branch(
            STATUS,
            "refund",
            "status",
            Block((Call("ship", (), "c3"),), Return(Ref("order_id"))),
            Block((), Stop(STATUS)),
        ),
    )
    links = verify(shipping, TOOLS, TASK).links
    assert [(link.where, link.verdict) for link in links if link.claim == "ship is a tool"] == [
        ("then", "refuted")
    ]


def test_a_name_bound_again_holds_none_of_the_fields_its_last_value_held() -> None:
    rebound = Block(
        (FIND, Call("refund", (("order_id", Ref("order_id")), ("status", STATUS)), "c1")),
        Return(STATUS),
    )
    claims = {link.claim: link.verdict for link in verify(rebound, TOOLS, TASK).links}
    assert claims["c1.order.status is a value the program holds"] == "refuted"
    assert "return c1.order.status <= goal" not in claims


def test_an_input_is_read_fresh_only_before_every_call_that_may_act() -> None:
    """A task input is a reading made before the program ran: a call that may act, as one with
    no annotations may, comes between it and every call after."""
    task = read_task(
        "refund an order",
        {"order_id": ORDER_ID},
        {"type": "string", "pattern": "^re_"},
        fresh={"find_order": ["order_id"], "refund": ["order_id"]},
    )
    links = verify(GUARDED, TOOLS, task).links
    assert [
        (link.where, link.claim, link.verdict) for link in links if "read after" in link.claim
    ] == [
        ("", "find_order.order_id is read after every call before it that may act", "proven"),
        ("then", "refund.order_id is read after every call before it that may act", "refuted"),
    ]


def test_an_error_block_reads_every_value_held_before_a_call_that_may_have_acted_stale() -> None:
    """A refund that answered with an error may still have acted, so the order it names is
    read in its block after a call that may have acted, as it is after one that answered."""
    task = read_task(
        "refund an order",
        {"order_id": ORDER_ID},
        {"type": "string", "pattern": "^re_"},
        fresh={"refund": ["order_id"], "find_order": ["order_id"]},
    )
    program = read_program(
        "try:\n"
        '    c2 = refund(order_id=order_id, status="shipped")\n'
        "except ToolError:\n"
        "    c3 = find_order(order_id=order_id)\n"
        "    stop(c3)\n"
        "c4 = find_order(order_id=order_id)\n"
        "return c2.refund_id\n"
    )
    links = verify(program, TOOLS, task).links
    assert [(link.where, link.verdict) for link in links if "read after" in link.claim] == [
        ("", "proven"),
        ("error:refund", "refuted"),
        ("", "refuted"),
    ]


@pytest.mark.parametrize(
    ("trusted", "assumed"),
    [(False, ("the read-only annotations of the calls before it",)), (True, ())],
    ids=["hinted", "trusted"],
)
def test_an_argument_read_fresh_rests_on_the_annotations_unless_every_server_is_trusted(
    *, trusted: bool, assumed: tuple[str, ...]
) -> None:
    """A link proven over the annotations names them unless every server is trusted, and a
    refuted one names nothing. Each is the named tool's alone, though another call takes an
    argument of the same name."""
    tools = {name: replace(tool, trusted=trusted) for name, tool in TOOLS.items()}
    claim = "refund.{} is read after every call before it that may act"
    links = verify(GUARDED, tools, read_task("t", {"order_id": ORDER_ID}, True)).links
    fresh = read_task("t", {"order_id": ORDER_ID}, True, fresh={"refund": ["order_id", "status"]})
    assert list(verify(GUARDED, tools, fresh).links) == [
        *links[:3],
        Link("then", claim.format("order_id"), "refuted"),
        Link("then", claim.format("status"), "proven", (), assumed),
        *links[3:],
    ]


def test_a_record_proven_inside_its_input_schema_draws_no_witness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A witness is sought only for a record valgebra does not prove inside the input schema."""
    draws: list[Any] = []
    draw = Sampler.draw
    monkeypatch.setattr(Sampler, "draw", lambda self, *a: draws.append(a) or draw(self, *a))
    monkeypatch.setattr("valgebra_planning.contracts._KEPT", {})
    monkeypatch.setattr("valgebra_planning.contracts._MET", set())
    card = read_task("pay", {"card": {"type": "string"}, "iban": {"type": "string"}}, True)
    one = Block((Call("pay", (("card", Ref("card")),), "c1"),), Stop(Ref("card")))
    links = verify(one, TOOLS, card).links
    assert [(link.claim, link.verdict) for link in links] == [
        ("card <= pay.card", "proven"),
        ("the arguments of pay <= its input schema", "proven"),
    ]
    assert draws == []


def test_a_record_valgebra_leaves_open_is_refuted_by_a_value_found() -> None:
    """valgebra leaves open whether every array of bits holds each bit once; a drawn one
    holding a bit twice, which the input schema refuses, refutes the record."""
    bits = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": 1}}
    store = read_contract(
        {
            "name": "store",
            "inputSchema": {
                "type": "object",
                "properties": {"a": {**bits, "uniqueItems": True}},
                "required": ["a"],
                "minProperties": 1,
            },
        }
    )
    task = read_task("t", {"xs": {**bits, "minItems": 2}}, True)
    links = verify(read_program("c1 = store(a=xs)\nstop(xs)\n"), {"store": store}, task).links
    (record,) = [
        link for link in links if link.claim == "the arguments of store <= its input schema"
    ]
    assert record.verdict == "refuted"
    (value,) = record.counterexample
    assert len(set(value["a"])) < len(value["a"])
    # The argument alone is refuted so too, though valgebra leaves its inclusion open.
    (argument,) = [link for link in links if link.claim == "xs <= store.a"]
    assert argument.verdict == "refuted"
    (bits,) = argument.counterexample
    assert len(set(bits)) < len(bits)


#: The side of a test every statement below stands on.
UNDER = 'if order_id in ("ord_1",):\n'
KEY_TESTED = (
    '    c1 = find_order(order_id=order_id)\n    if "k" in c1.order.total:\n'
    "        stop(order_id)\n    stop(order_id)\n"
)


@pytest.mark.parametrize(
    ("body", "links"),
    [
        ("    stop(c9)\n", [("c9 is a value the program holds", "refuted", ())]),
        (
            "    if c9.x in (1,):\n        stop(order_id)\n    stop(order_id)\n",
            [("c9.x is a value the program holds", "refuted", ())],
        ),
        (
            KEY_TESTED,
            [
                ("order_id <= find_order.order_id", "proven", ()),
                ("c1.order.total is an object, whose keys `in` reads", "refuted", (0,)),
            ],
        ),
        (
            '    c1 = refund(order_id="ord_2", status="open")\n    stop(order_id)\n',
            [
                ("'ord_2' <= refund.order_id", "proven", ()),
                ("'open' <= refund.status", "refuted", ("open",)),
            ],
        ),
        (
            "    c1 = refund(order_id=order_id)\n    stop(order_id)\n",
            [
                ("order_id <= refund.order_id", "proven", ()),
                ("refund.status is bound", "refuted", ()),
            ],
        ),
    ],
    ids=["a-stop", "a-test", "a-key-test", "constants", "an-argument-left-out"],
)
def test_each_link_of_a_statement_under_a_test_stands_on_its_side(
    body: str, links: list[tuple[str, str, tuple[Any, ...]]]
) -> None:
    checked = verify(read_program(f"{UNDER}{body}stop(order_id)\n"), TOOLS, TASK)
    assert [(link.claim, link.verdict, link.counterexample) for link in checked.links] == links
    assert {link.where for link in checked.links} == {"then"}


def test_a_next_under_a_test_outside_a_loop_is_refuted_on_its_side() -> None:
    nexted = Block(
        (),
        Branch(
            Ref("order_id"),
            "",
            "",
            Block((), Next()),
            Block((), Stop(Ref("order_id"))),
            values=("ord_1",),
        ),
    )
    assert [
        (link.where, link.claim, link.verdict) for link in verify(nexted, TOOLS, TASK).links
    ] == [("then", "next ends an iteration of a loop", "refuted")]


def test_each_argument_a_task_fixes_is_read_on_each_call_to_its_tool() -> None:
    """A task fixing two arguments of one tool and one of another reads each on every call to
    its tool, beside the arguments it does not fix: a literal by equality, a value held by its
    set, and an argument left out as refuted."""
    constants = {
        "find_order": {"order_id": "ord_1"},
        "refund": {"order_id": "ord_1", "status": "shipped"},
    }
    fixed = read_task("t", {"order_id": ORDER_ID}, True, constants=constants)
    body = (
        "    c1 = find_order(order_id=order_id)\n"
        '    c2 = refund(order_id="ord_1", status=c1.order.status)\n'
        '    c3 = refund(status="shipped")\n'
        '    c4 = refund(order_id="ord_2", status="shipped")\n'
    )
    checked = verify(
        read_program(f"{UNDER}{body}    stop(order_id)\nstop(order_id)\n"), TOOLS, fixed
    )
    task = "refund.{} is the task's '{}'"
    assert [(link.claim, link.verdict, link.counterexample) for link in checked.links] == [
        ("order_id <= find_order.order_id", "proven", ()),
        ("find_order.order_id is the task's 'ord_1'", "proven", ()),
        ("'ord_1' <= refund.order_id", "proven", ()),
        ("c1.order.status <= refund.status", "refuted", ("open",)),
        (task.format("order_id", "ord_1"), "proven", ()),
        (task.format("status", "shipped"), "refuted", ("lost",)),
        ("'shipped' <= refund.status", "proven", ()),
        ("refund.order_id is bound", "refuted", ()),
        (task.format("order_id", "ord_1"), "refuted", ()),
        (task.format("status", "shipped"), "proven", ()),
        ("'ord_2' <= refund.order_id", "proven", ()),
        ("'shipped' <= refund.status", "proven", ()),
        (task.format("order_id", "ord_1"), "refuted", ("ord_2",)),
        (task.format("status", "shipped"), "proven", ()),
    ]
    assert {link.where for link in checked.links} == {"then"}


def test_a_value_is_read_from_every_input_any_argument_of_its_call_was() -> None:
    """A call reading one value twice and an input beside it was read from both inputs."""
    text = {"type": "string"}
    specs: list[dict[str, Any]] = [
        {
            "name": "pick",
            "inputSchema": {"type": "object", "properties": {"q": text}, "required": ["q"]},
            "outputSchema": {
                "type": "object",
                "properties": {"name": text},
                "required": ["name"],
            },
        },
        {
            "name": "join",
            "inputSchema": {
                "type": "object",
                "properties": {"a": text, "b": text, "c": text},
                "required": ["a", "b", "c"],
            },
            "outputSchema": {"type": "object"},
        },
    ]
    tools = {spec["name"]: read_contract(spec) for spec in specs}
    task = read_task("join", {"q1": text, "q2": text}, True, reads=["q1", "q2"])
    source = "c1 = pick(q=q1)\nc2 = join(a=q2, b=c1.name, c=c1.name)\nreturn c2\n"
    links = verify(read_program(source), tools, task).links
    assert [(link.claim, link.verdict) for link in links if "read from" in link.claim] == [
        ("return c2 is read from q1", "proven"),
        ("return c2 is read from q2", "proven"),
    ]


def test_a_return_names_each_value_tied_to_it_in_every_result_to_two_fields_down() -> None:
    """Each result read from the task's inputs is asked, to two fields down: every flag of both
    runs and both flags of the tree's record tie, and the flag three fields down is not read."""
    flag = {"type": "boolean"}
    branch = {"type": "object", "properties": {"g": flag}, "required": ["g"]}
    record = {"type": "object", "properties": {"b": flag, "e": flag, "f": branch}}
    tree = read_contract(
        {
            "name": "get_tree",
            "inputSchema": {"type": "object", "properties": {"run_id": {"type": "string"}}},
            "outputSchema": {
                "type": "object",
                "properties": {"a": {**record, "required": ["b", "e", "f"]}},
                "required": ["a"],
            },
        }
    )
    tools = {"get_run": RUN_FLAGS, "get_tree": tree}
    task = read_task("approved", {"run_id": {"type": "string"}}, flag, reads=["run_id"])
    source = (
        "c1 = get_run(run_id=run_id)\nc2 = get_run(run_id=run_id)\n"
        "c3 = get_tree(run_id=run_id)\nreturn c1.approved\n"
    )
    checked = verify(read_program(source), tools, task, ties=True)
    assert checked.tied == (
        Tie(
            "",
            "c1.approved",
            ("c1.finished", "c2.approved", "c2.finished", "c3.a.b", "c3.a.e"),
        ),
    )


def test_a_walk_s_later_draws_are_kept_by_the_seed_they_follow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every draw past a walk's first follows the state that first draw left: another seed draws
    its later values anew, where a seed met again reads them kept, and draws only its first
    values again once the slot holds another seed's."""
    draws: list[Any] = []
    draw = Sampler.draw

    def counted(self: Sampler, schema: Any, tries: int) -> list[Any]:
        if tries == verifier.DRAWS:
            draws.append(schema)
        return draw(self, schema, tries)

    monkeypatch.setattr(Sampler, "draw", counted)
    monkeypatch.setattr("valgebra_planning.contracts._KEPT", {})
    monkeypatch.setattr("valgebra_planning.contracts._MET", set())
    task = read_task("look", {}, {"type": "boolean"})
    program = read_program(
        "c1 = look()\nif c1.at.total in (3, 9):\n    return c1.status\nreturn c1.note\n"
    )
    tools, counts = _looked(_LOOKED), []
    for seed in (0, 0, 1, 0):
        draws.clear()
        verify(program, tools, task, seed=seed)
        counts.append(len(draws))
    assert counts == [2, 0, 2, 1]


def test_a_field_s_witness_is_shown_where_no_member_of_its_result_is_known() -> None:
    """No value of the result is known, its name taking none the sampler finds: valgebra proves
    a result holding the drawn count, which refutes the binding."""
    record = {
        "type": "object",
        "properties": {
            "name": {"type": "string", "minLength": 7, "pattern": "^q"},
            "n": {"type": "integer"},
        },
        "required": ["name", "n"],
    }
    take = read_contract(
        {
            "name": "take",
            "inputSchema": {
                "type": "object",
                "properties": {"v": {"type": "integer", "minimum": 5}},
                "required": ["v"],
            },
        }
    )
    tools = {**_looked(record), "take": take}
    assert list(tools["look"].shown()) == []
    links = verify(
        read_program("c1 = look()\nc2 = take(v=c1.n)\nstop(c1)\n"), tools, read_task("t", {}, True)
    ).links
    assert [(link.claim, link.verdict, link.counterexample) for link in links] == [
        ("c1.n <= take.v", "refuted", (0,))
    ]


def test_each_binding_past_one_the_program_lacks_is_linked() -> None:
    """A binding of a value the program does not hold, or of an argument the tool lacks, is
    refuted, and the binding after it is linked still."""
    for first in (("order_id", Ref("c9")), ("note", Ref("order_id"))):
        call = Call("refund", (first, ("status", STATUS)), "c2")
        claims = [
            link.claim for link in verify(Block((FIND, call), Stop(STATUS)), TOOLS, TASK).links
        ]
        assert "c1.order.status <= refund.status" in claims


def test_a_record_lacking_a_field_shrinks_only_to_records_the_program_may_hold() -> None:
    """A run whose status is `x` holds a place of kind `a`, a tie of the result's `oneOf`: the
    place shown lacking its total keeps its kind, the smaller place being no value it may hold."""
    place = {
        "type": "object",
        "properties": {"kind": {"enum": ["a", "b"]}, "total": {"type": "integer"}},
    }
    tied = {"required": ["kind"], "properties": {"kind": {"const": "a"}}}
    record = {
        "type": "object",
        "properties": {"status": {"enum": ["x", "y"]}, "at": place},
        "required": ["status", "at"],
        "oneOf": [
            {"properties": {"status": {"const": "x"}, "at": tied}},
            {"properties": {"status": {"const": "y"}}},
        ],
    }
    source = 'c1 = look()\nif c1.status in ("x",):\n    return c1.at.total\nstop(c1)\n'
    # Past the places of kind `b` given first, which no run with status `x` holds, every value
    # given is tried, the record holding no loop's item.
    places = {"c1.at": [{"kind": "b", "e": n} for n in range(5)] + [{"kind": "a", "e": 9}]}
    for examples in ({}, places):
        task = read_task("t", {}, True)
        (link,) = verify(read_program(source), _looked(record), task, examples=examples).links
        assert (link.claim, link.verdict, link.counterexample) == (
            "c1.at.total is a value the program holds",
            "refuted",
            ({"kind": "a"},),
        )


def test_a_witness_is_sought_among_the_first_eight_values_outside_the_target() -> None:
    """A run whose status is `x` holds a place of kind `a`: eight examples of kind `b` the
    program holds no value with fill the values tried, so the `a` after them is not tried, and
    valgebra refutes the link with no witness; drawn, `a` is the witness."""
    place = {
        "type": "object",
        "properties": {"kind": {"enum": ["a", "b"]}, "total": {"type": "integer"}},
        "required": ["kind"],
    }
    record = {
        "type": "object",
        "properties": {"status": {"enum": ["x", "y"]}, "at": place},
        "required": ["status", "at"],
        "oneOf": [
            {
                "properties": {
                    "status": {"const": "x"},
                    "at": {"properties": {"kind": {"const": "a"}}},
                }
            },
            {"properties": {"status": {"const": "y"}}},
        ],
    }
    take = read_contract(
        {
            "name": "take",
            "inputSchema": {
                "type": "object",
                "properties": {"k": {"const": "z"}},
                "required": ["k"],
            },
        }
    )
    tools = {**_looked(record), "take": take}
    source = (
        'c1 = look()\nif c1.status in ("x",):\n    c2 = take(k=c1.at.kind)\n    stop(c1)\n'
        "stop(c1)\n"
    )
    examples = {"c1.at.kind": ["b"] * 8 + ["a"]}
    for tried, witness in (({}, ("a",)), (examples, ())):
        (link,) = verify(
            read_program(source), tools, read_task("t", {}, True), examples=tried
        ).links
        assert (link.claim, link.verdict, link.counterexample) == (
            "c1.at.kind <= take.k",
            "refuted",
            witness,
        )


def test_a_value_found_is_shaped_by_the_tests_on_its_own_variable_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`c0.status` is tested to `shipped`, a value `peek`'s status never holds: the value found
    for `c1` takes no field of `c0`'s, so it shows each side of `c1`'s test reached without
    asking the belief."""
    asked = []
    belief = verifier._Walk.belief
    monkeypatch.setattr(
        verifier._Walk, "belief", lambda self, *a: asked.append(a[1]) or belief(self, *a)
    )
    peeked = {
        "type": "object",
        "properties": {"status": {"enum": ["a", "b"]}, "n": {"type": "integer"}},
        "required": ["status", "n"],
    }
    peek = read_contract(
        {"name": "peek", "inputSchema": {"type": "object"}, "outputSchema": peeked}
    )
    tools = {**_looked(_LOOKED), "peek": peek}
    source = (
        'c0 = look()\nif c0.status in ("shipped",):\n    c1 = peek()\n'
        '    if c1.status in ("a",):\n        return c1.n\n    return c1.n\n'
        "return c0.at.total\n"
    )
    links = verify(read_program(source), tools, read_task("t", {}, {"type": "integer"})).links
    assert [(link.where, link.verdict) for link in links] == [
        ("then.then", "proven"),
        ("then.else", "proven"),
        ("else", "proven"),
    ]
    assert asked == []


def test_a_record_a_field_fills_beside_a_constant_is_refuted_only_with_a_witness() -> None:
    """`take` refuses `k` = `x` with `a` = `q`, and `c1.f`, whose own set holds `q`, is never
    `q` in a record `look` returns: the product of the arguments' sets holds the refused
    record, which no call makes, so it is no witness. The schemas list both records the call
    can make, and valgebra proves no result carries the refused one, so the link is proven,
    the constant read first or last (`_Walk.listing`)."""
    looked = {
        "type": "object",
        "properties": {"f": {"enum": ["p", "q"]}},
        "required": ["f"],
        "not": {"properties": {"f": {"const": "q"}}, "required": ["f"]},
    }
    refused = {"properties": {"k": {"const": "x"}, "a": {"const": "q"}}, "required": ["k", "a"]}
    taking = {
        "type": "object",
        "properties": {"k": {"enum": ["x", "y"]}, "a": {"enum": ["p", "q"]}},
        "required": ["k", "a"],
        "not": refused,
    }
    tools = {**_looked(looked), "take": read_contract({"name": "take", "inputSchema": taking})}
    for bound in ('k="x", a=c1.f', 'a=c1.f, k="x"'):
        source = f"c1 = look()\nc2 = take({bound})\nstop(c1)\n"
        links = verify(read_program(source), tools, read_task("t", {}, True)).links
        record = [link for link in links if link.claim.startswith("the arguments of take")]
        assert [(link.verdict, link.counterexample) for link in record] == [("proven", ())]


@pytest.mark.parametrize(
    ("value", "kept"),
    [
        ({"a": 1, "b": {"c": 5, "d": 3}}, True),
        ({"a": 1, "b": {"c": 6, "d": 3}}, True),
        ({"a": 1, "b": {"c": 2, "d": 3}}, False),
        ({"a": 1, "b": {"c": 5}}, False),
        ({"b": {"c": 5, "d": 3}}, False),
        ({"a": 1, "b": {"c": 5, "d": 3}, "e": 0}, False),
    ],
)
def test_a_template_keeps_a_value_whole_but_at_the_path_it_opens(value: Any, *, kept: bool) -> None:
    """The values equal to the base but at `b.c`, which holds 5 or 6 there."""
    template = verifier._template({"a": 1, "b": {"c": 2, "d": 3}}, ("b", "c"), listed([5, 6]))
    assert template.is_valid(value) is kept


def test_a_template_through_a_value_that_is_no_record_opens_a_record_of_the_path_alone() -> None:
    template = verifier._template(7, ("x", "y"), listed([1]))
    assert template.is_valid({"x": {"y": 1}})
    assert not template.is_valid({"x": {"y": 2}})


@pytest.mark.parametrize(
    ("array", "arrays"),
    [
        ([1, 2], [[5], [5, 1, 2], [5, 2], [6], [6, 1, 2], [6, 2]]),
        ([], [[5], [6]]),
        ("ab", [[5], [6]]),
        ({"x": 1}, [[5], [6]]),
    ],
    ids=["two-items", "empty", "a-string", "an-object"],
)
def test_an_array_holding_a_member_is_built_beside_the_items_an_array_had(
    array: Any, arrays: list[list[Any]]
) -> None:
    """Each of the first two members stands alone, before the array's items, and in place of
    the first of them; an empty array, or a value that is no array, has no item, so each
    member stands alone."""
    assert verifier._arrays(array, [5, 6, 7]) == arrays


def test_each_field_a_reference_defines_is_drawn_with_its_definitions_resolved() -> None:
    """Both fields are read through a reference into the output schema's definitions: past
    the first slot's draws, the walk's stream draws the second with them resolved, and each
    link is refuted with a witness."""
    counted = {"type": "integer", "minimum": 0, "maximum": 9}
    looked = {
        "type": "object",
        "$defs": {"n": counted},
        "properties": {"a": {"$ref": "#/$defs/n"}, "b": {"$ref": "#/$defs/n"}},
        "required": ["a", "b"],
    }
    taking = {"type": "object", "properties": {"x": {"const": 99}}, "required": ["x"]}
    tools = {**_looked(looked), "take": read_contract({"name": "take", "inputSchema": taking})}
    source = "c1 = look()\nc2 = take(x=c1.a)\nc3 = take(x=c1.b)\nstop(c1)\n"
    links = verify(read_program(source), tools, read_task("t", {}, True)).links
    assert [(link.claim, link.verdict, link.counterexample) for link in links] == [
        ("c1.a <= take.x", "refuted", (0,)),
        ("c1.b <= take.x", "refuted", (0,)),
    ]


def test_a_value_found_shows_no_side_a_test_narrowed_to_values_no_member_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """`c1.x` is tested to `zzz`, which no known member of the field is: no value found holds
    the field there, a null in its place lying outside the set the test left, so the belief
    is asked whether the side is reached."""
    asked = []
    belief = verifier._Walk.belief
    monkeypatch.setattr(
        verifier._Walk, "belief", lambda self, *a: asked.append(a[1]) or belief(self, *a)
    )
    looked = {
        "type": "object",
        "properties": {"x": {"type": ["string", "null"]}, "n": {"type": "integer"}},
        "required": ["x", "n"],
    }
    source = 'c1 = look()\nif c1.x in ("zzz",):\n    return c1.n\nstop(c1)\n'
    task = read_task("t", {}, {"type": "integer"})
    links = verify(read_program(source), _looked(looked), task).links
    assert [(link.where, link.verdict) for link in links] == [("then", "proven")]
    assert asked == ["c1"]


@pytest.mark.parametrize(
    ("inner", "where"),
    [
        ('if code in ("robotarmgrip",):\n        stop(code)\n    c1', "then.else"),
        ('if code not in ("robotarmgrip",):\n        c1', "then.then"),
    ],
    ids=["after", "negated"],
)
def test_a_constant_an_outer_test_shows_is_a_witness_past_an_inner_one(
    inner: str, where: str
) -> None:
    """No value drawn of twelve letters is one of the two names, so the call is refuted on the
    name the outer test lists and the inner one leaves."""
    letters = {"type": "string", "pattern": "^[a-z]{12}$"}
    grip = {"type": "object", "properties": {"code": {"const": "robotarmgrip"}}}
    use = read_contract({"name": "use", "inputSchema": {**grip, "required": ["code"]}})
    program = read_program(
        'if code in ("robotarmgrip", "robotlegstep"):\n'
        f"    {inner} = use(code=code)\n"
        "    return code\n"
        "stop(code)\n"
    )
    links = verify(program, {"use": use}, read_task("t", {"code": letters}, True)).links
    assert [
        (link.where, link.verdict, link.counterexample)
        for link in links
        if link.claim == "code <= use.code"
    ] == [(where, "refuted", ("robotlegstep",))]


@pytest.mark.left_open
def test_an_argument_is_refuted_on_a_shown_value_past_one_a_tested_field_misses() -> None:
    """`get` guarantees two distinct items and an amount, and may add `k`, which lists one
    value; the program tests `c1.k.s` to "x" and passes the amount to `use`, which takes only
    amounts starting with 1. The record of the guaranteed fields lacks `k`, and no value of
    `k.s`'s own set the test admits is known, so it meets no test; the record with `k`'s listed
    value meets it and shows an amount `use` refuses, though valgebra leaves open whether the
    belief holds any value at all."""
    pair = {
        "type": "array",
        "items": {"enum": [1, 2]},
        "uniqueItems": True,
        "minItems": 2,
        "enum": [[1, 2]],
    }
    k = {
        "type": "object",
        "properties": {"s": {"type": "string", "pattern": "^[a-z]+$"}},
        "required": ["s"],
        "enum": [{"s": "x"}],
    }
    amount = {"type": "string", "pattern": "^[0-9]+$"}
    tools = {
        "get": read_contract(
            {
                "name": "get",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {"w": pair, "amt": amount, "k": k},
                    "required": ["w", "amt"],
                },
                "annotations": {"readOnlyHint": True},
            }
        ),
        "use": read_contract(
            {
                "name": "use",
                "inputSchema": {
                    "type": "object",
                    "properties": {"amt": {"type": "string", "pattern": "^1"}},
                    "required": ["amt"],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {"ok": {"const": True}},
                    "required": ["ok"],
                },
            }
        ),
    }
    program = read_program(
        'c1 = get()\nif "k" in c1:\n    if c1.k.s in ("x",):\n'
        "        c2 = use(amt=c1.amt)\n        return c2.ok\n    stop(c1)\nstop(c1)\n"
    )
    found = verify(program, tools, read_task("use it", {}, {"const": True}))
    assert found.links == (
        Link("then.then", "c1.amt <= use.amt", "refuted", ("7",)),
        Link("then.then", "return c2.ok <= goal", "proven"),
    )


@pytest.mark.left_open
def test_a_record_a_given_value_starts_takes_a_member_at_the_key_a_test_narrowed() -> None:
    """`get` guarantees two distinct items and may add `k`, which requires `s`, null or "y",
    and a numeric `t`, and whose `u` holds `t` to a leading 0; no member of `k` is known. The
    program tests that `k` is there and that `c1.k.s` is null, and passes `c1.k.t` to `use`,
    which takes only a `t` starting with 1. A value of the belief is built of the guaranteed
    record, `t` given and `s` placed at the null the test leaves it, and shows a `t` `use`
    refuses, though valgebra leaves open whether the belief holds any value at all."""
    pair = {
        "type": "array",
        "items": {"enum": [1, 2]},
        "uniqueItems": True,
        "minItems": 2,
        "enum": [[1, 2]],
    }
    k = {
        "type": "object",
        "properties": {
            "s": {"enum": [None, "y"]},
            "t": {"type": "string", "pattern": "^[0-9]+$"},
            "u": {"const": "z"},
        },
        "required": ["s", "t"],
        "dependentSchemas": {"u": {"properties": {"t": {"pattern": "^0"}}}},
    }
    tools = {
        "get": read_contract(
            {
                "name": "get",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {"w": pair, "k": k},
                    "required": ["w"],
                },
                "annotations": {"readOnlyHint": True},
            }
        ),
        "use": read_contract(
            {
                "name": "use",
                "inputSchema": {
                    "type": "object",
                    "properties": {"t": {"type": "string", "pattern": "^1"}},
                    "required": ["t"],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {"ok": {"const": True}},
                    "required": ["ok"],
                },
            }
        ),
    }
    program = read_program(
        'c1 = get()\nif "k" in c1:\n    if c1.k.s in (None,):\n'
        "        c2 = use(t=c1.k.t)\n        return c2.ok\n    stop(c1)\nstop(c1)\n"
    )
    found = verify(program, tools, read_task("use it", {}, {"const": True}))
    assert found.links == (
        Link("then.then", "c1.k.t <= use.t", "refuted", ("7",)),
        Link("then.then", "return c2.ok <= goal", "proven"),
    )


@pytest.mark.left_open
def test_no_counterexample_is_built_past_a_test_no_known_member_meets() -> None:
    """`get` returns an amount and may add `k`, whose `s` is null or "y" and whose `x` is 1,
    and an amount beside a `k` holding `x` starts with 0. The program tests that `k` is there,
    that it is `{"s": null, "x": 1}`, which no known member of `k` is, and that `c1.k.s` is
    null, and passes the amount to `use`, which takes amounts starting with 0: every value the
    program holds there starts with 0, so the argument is proven, and a record whose `k` the
    test on `c1.k.s` alone placed is no counterexample."""
    k = {
        "type": "object",
        "properties": {"s": {"enum": [None, "y"]}, "x": {"const": 1}},
        "required": ["s"],
    }
    tools = {
        "get": read_contract(
            {
                "name": "get",
                "inputSchema": {"type": "object", "properties": {}},
                "outputSchema": {
                    "type": "object",
                    "properties": {
                        "amt": {"type": "string", "pattern": "^[0-9]+$"},
                        "k": k,
                        "w": SPARSE,
                    },
                    "required": ["amt", "w"],
                    "if": {"properties": {"k": {"required": ["x"]}}, "required": ["k"]},
                    "then": {"properties": {"amt": {"pattern": "^0"}}},
                },
                "annotations": {"readOnlyHint": True},
            }
        ),
        "use": read_contract(
            {
                "name": "use",
                "inputSchema": {
                    "type": "object",
                    "properties": {"amt": {"type": "string", "pattern": "^0"}},
                    "required": ["amt"],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": {"ok": {"const": True}},
                    "required": ["ok"],
                },
            }
        ),
    }
    program = read_program(
        'c1 = get()\nif "k" in c1:\n    if c1.k in ({"s": None, "x": 1},):\n'
        "        if c1.k.s in (None,):\n            c2 = use(amt=c1.amt)\n"
        "            return c2.ok\n        stop(c1)\n    stop(c1)\nstop(c1)\n"
    )
    found = verify(program, tools, read_task("use it", {}, {"const": True}))
    assert found.links == (
        Link("then.then.then", "c1.amt <= use.amt", "proven"),
        Link("then.then.then", "return c2.ok <= goal", "proven"),
    )


def test_a_case_valgebra_proves_empty_is_walked_on_no_path() -> None:
    """`get`'s `v` is "a", "ab", "b", 1 or null, and a policy reads two guards on it: a string of
    at most two characters, and a string. Every string `v` holds meets both and the others
    neither, so the result splits into two cases; the values outside the first guard that meet
    the second, which valgebra proves none while leaving open the inclusion that is, are walked
    as no third case."""
    get = read_contract(
        {
            "name": "get",
            "inputSchema": {"type": "object", "properties": {}},
            "outputSchema": {
                "type": "object",
                "properties": {"v": {"enum": ["a", "ab", "b", 1, None]}},
                "required": ["v"],
            },
            "annotations": {"readOnlyHint": True},
        }
    )
    read = read_policy(
        {
            "name": "a value is read",
            "initial": "s0",
            "bad": [],
            "transitions": [
                {
                    "from": "s0",
                    "tool": "get",
                    "result": {"properties": {"v": {"type": "string", "maxLength": 2}}},
                    "to": "short",
                },
                {
                    "from": "s0",
                    "tool": "get",
                    "result": {"properties": {"v": {"type": "string"}}},
                    "to": "text",
                },
            ],
        }
    )
    program = read_program("c1 = get()\nreturn c1.v\n")
    found = verify(program, {"get": get}, read_task("a value", {}, True), policies=[read])
    assert [(link.where, link.claim, link.verdict) for link in found.links] == [
        ("case:c1:0", "return c1.v <= goal", "proven"),
        ("case:c1:0", "policy a value is read holds", "proven"),
        ("case:c1:1", "return c1.v <= goal", "proven"),
        ("case:c1:1", "policy a value is read holds", "proven"),
    ]


def test_a_field_is_met_by_the_first_member_or_seeded_draw_inside_its_narrowed_set() -> None:
    """`s` lists `r82` alone, outside the test's set of three digits or more: with a seed the
    field takes the first value that seed's stream draws inside it, and with none, no value."""

    def results(field: dict[str, Any]) -> Slot:
        output = {"type": "object", "properties": {"s": field}, "required": ["s"]}
        spec = {"name": "f", "inputSchema": {"type": "object"}, "outputSchema": output}
        return read_contract(spec).results[-1]

    origin = results({"type": "string", "pattern": "^r[0-9]+$"})
    narrowed = results({"type": "string", "pattern": "^r[0-9]{3,}$"}).values
    assert origin.members() == ("r82",)
    assert _meeting({}, ("s",), origin, [((), narrowed)]) is _NONE
    drawn = next(filter(narrowed.is_valid, origin.stream(0, DRAWS)[0]))
    assert _meeting({}, ("s",), origin, [((), narrowed)], 0) == {"s": drawn}


def _holding(**fields: Any) -> dict[str, Any]:
    return {"type": "object", "properties": fields, "required": [*fields]}


M_OR_N = {"enum": ["m", "n"]}
ALIKE = _holding(x=M_OR_N, y=M_OR_N) | {
    "anyOf": [{"properties": {"x": {"const": one}, "y": {"const": one}}} for one in ("m", "n")]
}


@pytest.mark.parametrize(("other", "verdict"), [("n", "proven"), ("m", "refuted")])
@pytest.mark.parametrize("again", [False, True], ids=["held", "bound-again"])
def test_a_call_no_pair_of_tests_lets_run_is_proven_past_any_value_held_beside(
    other: str, verdict: str, *, again: bool
) -> None:
    """No pair holds "m" and "n", so no run makes the call, whatever else a test left a member."""
    text = {"type": "string"}
    tools = {
        name: read_contract({"name": name, "inputSchema": given, "outputSchema": returned})
        for name, given, returned in (
            ("look", _holding(), _holding(id={"enum": ["a", "b"]})),
            ("pair", _holding(), ALIKE),
            ("pay", _holding(id={"const": "p"}), _holding(ok=text)),
        )
    }
    lines = ["a = look()", "b = pair()", "if a.id == 'a':", "    if b.x == 'm':"]
    lines += [f"        if b.y == '{other}':"]
    lines += ["            b = pair()", "            if b.x == 'm':"] if again else []
    lines += [f"{'    ' * (4 if again else 3)}c = pay(id=q)", "return q", ""]
    task = read_task("t", {"q": {"const": "q"}}, text)
    links = verify(read_program("\n".join(lines)), tools, task).links
    assert [link.verdict for link in links if "pay" in link.claim] == [verdict]
