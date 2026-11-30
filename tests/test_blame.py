from __future__ import annotations

import json
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from valgebra_planning._valgebra import Sampler
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.planner import plan
from valgebra_planning.run import ToolError, UnansweredError, blame, run

EXAMPLE = Path(__file__).parent.parent / "examples" / "parcels"
TOOLS = {
    contract.name: contract
    for contract in map(
        read_contract, json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))["tools"]
    )
}
TASKS = {
    spec["name"]: read_task(spec["name"], spec["inputs"], spec["goal"])
    for spec in json.loads((EXAMPLE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
}
INPUTS = {"tracking": "AB123456789IT"}


def _raising(**_: Any) -> Any:
    raise ToolError


def test_a_result_outside_the_declared_schema_is_the_server_s() -> None:
    program = plan(TOOLS, TASKS["settle a parcel"]).program
    assert program is not None
    ran = run(
        program, TOOLS, TASKS["settle a parcel"], INPUTS, {"find_parcel": lambda **_: {"x": 1}}
    )
    assert (
        blame(ran, TOOLS, proven=True) == "find_parcel broke the output schema its server declares"
    )


def test_a_result_outside_an_inferred_schema_is_that_assumption_s() -> None:
    program = plan(TOOLS, TASKS["settle a parcel"]).program
    assert program is not None
    shaped = TOOLS | {"find_parcel": replace(TOOLS["find_parcel"], inferred=True)}
    ran = run(
        program, shaped, TASKS["settle a parcel"], INPUTS, {"find_parcel": lambda **_: {"x": 1}}
    )
    cause = blame(ran, shaped, proven=True)
    assert cause == "the output schema of find_parcel inferred from observed calls does not hold"


def test_an_error_a_retry_cannot_outlast_is_the_fairness_it_assumes() -> None:
    task = TASKS["settle a parcel, tools may fail"]
    program = plan(TOOLS, task, errors=True).program
    assert program is not None
    # The waits between attempts are the runner's, and no check reads them.
    ran = run(program, TOOLS, task, INPUTS, {"find_parcel": _raising}, pause=lambda _: 0.0)
    assert blame(ran, TOOLS, proven=True) == (
        "an error of find_parcel outlasted 8 attempts: the fairness a retry assumes"
    )


def test_an_error_no_block_handles_is_the_program_s() -> None:
    program = plan(TOOLS, TASKS["settle a parcel"]).program
    assert program is not None
    ran = run(program, TOOLS, TASKS["settle a parcel"], INPUTS, {"find_parcel": _raising})
    assert blame(ran, TOOLS, proven=True) == "an error of find_parcel the program does not handle"


def test_an_argument_check_breaking_is_a_defect_if_proven_and_the_program_s_if_not() -> None:
    naive = read_program(
        "c1 = find_parcel(tracking=tracking)\n"
        "c2 = book_return(parcel_id=c1.parcel.parcel_id, state=c1.parcel.state, "
        "weight_g=c1.parcel.weight_g)\nreturn c2.label_id\n"
    )
    parcel = {
        "parcel_id": "pcl_1",
        "state": "lost",
        "weight_g": 9,
        "country": "IT",
        "contact": "a@b.c",
    }
    ran = run(
        naive,
        TOOLS,
        TASKS["return a parcel"],
        INPUTS,
        {"find_parcel": lambda **_: {"parcel": parcel}},
    )
    assert (
        blame(ran, TOOLS, proven=False) == "an argument record no link of the program proves broke"
    )
    assert (
        blame(ran, TOOLS, proven=True)
        == "an argument record the verification proved broke: a defect to report"
    )


PARCEL = {
    "parcel_id": "pcl_1",
    "state": "delivered",
    "weight_g": 25000,
    "country": "IT",
    "contact": "ann@shop.example",
}


def test_a_result_with_a_key_its_schema_does_not_declare_is_the_closed_reading_s() -> None:
    listing = json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))["tools"]
    shut = {c.name: c for c in (read_contract(t, closed_results=True) for t in listing)}
    task = TASKS["settle a parcel"]
    program = plan(shut, task).program
    assert program is not None
    extra = {"find_parcel": lambda **_: {"parcel": PARCEL, "note": "x"}}
    ran = run(program, shut, task, INPUTS, extra)
    assert ran.why is not None
    assert (ran.why.check, ran.why.tool) == ("closed", "find_parcel")
    cause = blame(ran, shut, proven=True)
    assert (
        cause == "find_parcel returned a key its output schema does not declare: the closed reading"
    )
    # The same result outside the declared set is still the server's.
    broken = run(program, shut, task, INPUTS, {"find_parcel": lambda **_: {"note": "x"}})
    assert blame(broken, shut, proven=True) == (
        "find_parcel broke the output schema its server declares"
    )


#: A lookup made again, whose answer the task returns whole.
LOOKUP = read_program("c1 = retry(find_parcel(tracking=tracking))\nreturn c1\n")
FOUND = read_task(
    "a parcel", {"tracking": {"type": "string"}}, TOOLS["find_parcel"].result().schema
)
REFUSING = TOOLS | {"find_parcel": replace(TOOLS["find_parcel"], refuses=True)}
NO_PARCEL = {"find_parcel": {"const": "no parcel has this tracking number"}}


def _answering(*errors: str) -> tuple[list[int], Any]:
    """Return a lookup raising each of ``errors`` in turn, then a parcel, and its call count."""
    whole = TOOLS["find_parcel"].result()
    parcel = Sampler(whole.root, random.Random(0)).draw(whole.schema, 1)[0]
    made = [0]

    def call(**_: Any) -> Any:
        made[0] += 1
        if made[0] <= len(errors):
            raise ToolError(errors[made[0] - 1])
        return parcel

    return made, call


def test_a_refusal_ends_a_retry_at_its_first_answer_and_is_named() -> None:
    # The same tracking number is refused again: the attempts end at the refusal, the first call.
    made, call = _answering(*["no parcel has this tracking number"] * 8)
    ran = run(
        LOOKUP,
        REFUSING,
        FOUND,
        INPUTS,
        {"find_parcel": call},
        refusal_texts=NO_PARCEL,
        pause=lambda _: 0.0,
    )
    assert made == [1]
    assert ran.why is not None
    assert ran.why.refused
    assert blame(ran, REFUSING, proven=False) == (
        "find_parcel refused its arguments, which no retry outlasts, and no block handles it: "
        "the program's"
    )


def test_an_error_outside_the_refusal_texts_is_retried_as_transient() -> None:
    # Busy twice, then a parcel: no text of a refusal, so the retry outlasts them and returns.
    made, call = _answering("busy, try again", "busy, try again")
    ran = run(
        LOOKUP,
        REFUSING,
        FOUND,
        INPUTS,
        {"find_parcel": call},
        refusal_texts=NO_PARCEL,
        pause=lambda _: 0.0,
    )
    assert made == [3]
    assert ran.ok


def test_a_refusal_text_is_named_only_for_a_tool_whose_contract_refuses() -> None:
    # The walk proves a bare retry of a tool refusing nothing, so a refusal there would break it.
    with pytest.raises(ValueError, match="does not refuse: \\['find_parcel'\\]"):
        run(LOOKUP, TOOLS, FOUND, INPUTS, {"find_parcel": _raising}, refusal_texts=NO_PARCEL)


def test_a_call_no_result_answered_is_no_refusal_whatever_its_message() -> None:
    """The client's message for a lost answer is no text of the tool's, though it reads as a
    refusal: the retry outlasts it and returns."""
    whole = TOOLS["find_parcel"].result()
    parcel = Sampler(whole.root, random.Random(0)).draw(whole.schema, 1)[0]
    made = [0]

    def call(**_: Any) -> Any:
        made[0] += 1
        if made[0] == 1:
            message = "no parcel has this tracking number"
            raise UnansweredError(message)
        return parcel

    tools = {"find_parcel": call}
    ran = run(LOOKUP, REFUSING, FOUND, INPUTS, tools, refusal_texts=NO_PARCEL, pause=lambda _: 0.0)
    assert (made, ran.ok) == ([2], True)
