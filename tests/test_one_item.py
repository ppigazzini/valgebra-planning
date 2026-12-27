"""A loop on an array of one item at most runs its body on the path that reached it."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.run import run
from valgebra_planning.verify import verify

TEXT = {"type": "string"}
READS = {"readOnlyHint": True}


def _tool(name: str, takes: Mapping[str, Any], gives: Mapping[str, Any], **hints: Any) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
            "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
            "annotations": hints,
        }
    )


def _tools(ids: Mapping[str, Any]) -> dict[str, Contract]:
    listed = {"type": "array", "items": TEXT, **ids}
    return {
        "look": _tool("look", {}, {"ids": listed, "id": TEXT}, **READS),
        "pay": _tool("pay", {"id": TEXT}, {"ok": TEXT}),
        "say": _tool("say", {"id": TEXT}, {"ok": TEXT}),
    }


def _rule(fresh: object) -> Any:
    return read_flow(
        {
            "name": "looked",
            "sources": ["look"],
            "sink": {"tool": "pay", "argument": "id"},
            "only": True,
            "fresh": fresh,
        }
    )


ONE_AT_MOST = {
    "one at most": {"maxItems": 1},
    "one": {"minItems": 1, "maxItems": 1},
    "one place": {"prefixItems": [TEXT], "items": False},
    "one value and no repeat": {"items": {"const": "a"}, "uniqueItems": True},
}
MORE = {"any": {}, "two at most": {"maxItems": 2}, "two at least": {"minItems": 2}}

#: A loop, and the verdict of each argument it reads fresh where the array holds one item at most.
LOOPS = {
    "item": ("for x in a.ids:\n    b = pay(id=x)\nreturn q", ["proven"]),
    "field": ("for x in a.ids:\n    b = pay(id=a.id)\nreturn q", ["proven"]),
    "twice": (
        "for x in a.ids:\n    b = pay(id=x)\n    c = pay(id=x)\nreturn q",
        ["proven", "refuted"],
    ),
    "after": ("for x in a.ids:\n    b = say(id=x)\nc = pay(id=a.id)\nreturn q", ["refuted"]),
    "before": ("b = say(id=q)\nfor x in a.ids:\n    c = pay(id=x)\nreturn q", ["refuted"]),
    "within": (
        "for x in a.ids:\n    for y in a.ids:\n        b = pay(id=y)\nreturn q",
        ["proven"],
    ),
}


def _verdicts(source: str, ids: Mapping[str, Any]) -> list[str]:
    """Return the verdicts of the arguments a task reads fresh, a rule on their source alike."""
    contracts, program = _tools(ids), read_program(f"a = look()\n{source}\n")
    task = read_task("pay", {"q": TEXT}, TEXT, fresh={"pay": ["id"]})
    links = verify(program, contracts, task).links
    fresh: list[str] = [
        link.verdict for link in links if link.claim.startswith("pay.id is read after")
    ]
    for rule in (_rule(fresh=True), _rule(["pay", "say"])):
        task = read_task("pay", {"q": TEXT}, TEXT)
        links = verify(program, contracts, task, flows=[rule]).links
        assert fresh == [link.verdict for link in links if link.claim.startswith("flow looked")]
    return fresh


@pytest.mark.parametrize("ids", ONE_AT_MOST.values(), ids=[*ONE_AT_MOST])
@pytest.mark.parametrize(("source", "verdicts"), LOOPS.values(), ids=[*LOOPS])
def test_a_loop_of_one_item_at_most_reads_what_reached_it(
    source: str, verdicts: list[str], ids: Mapping[str, Any]
) -> None:
    assert _verdicts(source, ids) == verdicts


@pytest.mark.parametrize("ids", MORE.values(), ids=[*MORE])
@pytest.mark.parametrize("source", [source for source, _ in LOOPS.values()], ids=[*LOOPS])
def test_a_loop_that_may_run_twice_reads_nothing_held_before_it_fresh(
    source: str, ids: Mapping[str, Any]
) -> None:
    assert set(_verdicts(source, ids)) == {"refuted"}


CALLS = ["b = pay(id=x)", "b = pay(id=a.id)", "b = say(id=x)", "c = look()\nb = pay(id=c.id)"]


@settings(max_examples=150, deadline=None)
@given(
    before=st.lists(st.sampled_from(["a = look()", "b = say(id=q)"]), max_size=2),
    body=st.lists(st.sampled_from(CALLS), min_size=1, max_size=3),
    after=st.sampled_from(["", "b = pay(id=a.id)\n"]),
    items=st.integers(1, 2),
    fresh=st.sampled_from([True, ["say"], ["pay"]]),
)
def test_a_drawn_loop_is_refuted_exactly_where_a_run_breaks_the_rule(
    before: list[str], body: list[str], after: str, items: int, fresh: object
) -> None:
    lines = [line for call in body for line in call.splitlines()]
    source = "\n".join(["a = look()", *before, "for x in a.ids:", *(f"    {one}" for one in lines)])
    program = read_program(f"{source}\n{after}return q\n")
    contracts = _tools({"minItems": items, "maxItems": items})
    task, rule = read_task("pay", {"q": TEXT}, TEXT), _rule(fresh)
    checked = verify(program, contracts, task, flows=[rule])
    ran = run(
        program,
        contracts,
        task,
        {"q": "q"},
        {
            "look": lambda: {"ids": ["x", "y"][:items], "id": "i"},
            "pay": lambda id: {"ok": id},  # noqa: A006 - the argument's name in the contract
            "say": lambda id: {"ok": id},  # noqa: A006 - the argument's name in the contract
        },
        flows=[rule],
    )
    assert {link.verdict for link in checked.links} <= {"proven", "refuted"}
    assert (ran.refused is None) is all(link.verdict == "proven" for link in checked.links)
