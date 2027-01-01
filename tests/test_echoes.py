"""A field a library says repeats an argument holds the call's own, or the result is refused."""

from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path
from typing import Any

import pytest
from hypothesis import example, given
from hypothesis import strategies as st
from mcp import Client, types
from mcp.server.lowlevel import Server

from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.library import read_library
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import Gate, _gate
from valgebra_planning.run import Run, blame, run
from valgebra_planning.servers import read_server

TEXT = {"type": "string"}
VAN = {"enum": ["van_1", "van_2"]}
COUNT = {"type": "integer"}


def _record(*asked: str, **fields: Any) -> dict[str, Any]:
    return {"type": "object", "properties": fields, "required": list(asked or fields)}


#: The days of a van in a month, a month left out being this one.
DAYS = {
    "name": "days",
    "inputSchema": _record("van", van=VAN, month=TEXT),
    "outputSchema": _record("trip", "month", trip=_record(van=TEXT), month=TEXT, note=TEXT),
}
ECHOES = {"trip.van": "van", "month": "month"}
TOLD = read_contract(DAYS, echoes=ECHOES)
SENT = read_contract(
    {
        "name": "send",
        "inputSchema": _record(to=TEXT),
        "outputSchema": _record(sent={"type": "boolean"}),
    }
)


def _about(van: object, month: object = "2026-12", **more: Any) -> dict[str, Any]:
    return {"trip": {"van": van}, "month": month} | more


OTHER = "days answered about another van: days.trip.van is not the one it was called with"


def test_each_field_a_library_names_is_kept_with_the_argument_it_repeats() -> None:
    assert TOLD.echoes == ((("trip", "van"), "van"), (("month",), "month"))
    assert read_contract(DAYS).echoes == ()


@pytest.mark.parametrize(
    ("echoes", "says"),
    [
        ({"van": "van"}, "no result of days is shown to hold 'van'"),
        ({"note": "month"}, "no result of days is shown to hold 'note'"),
        ({"month": "day"}, "days takes no argument 'day'"),
        ({"month": "van", "trip.van": "vans"}, "days takes no argument 'vans'"),
    ],
    ids=["no-field", "a-field-some-result-lacks", "no-argument", "no-argument-of-the-second"],
)
def test_a_claim_no_result_can_be_held_to_is_refused(echoes: dict[str, str], says: str) -> None:
    with pytest.raises(ValueError, match=f"^{says}$"):
        read_contract(DAYS, echoes=echoes)


def test_a_field_no_value_of_which_is_the_argument_is_refused() -> None:
    """Every result would be refused; two sets that meet leave the claim to each call."""
    numbered = DAYS | {"outputSchema": _record(van=COUNT)}
    said = "^no value is both 'van' of a result of days and its 'van'$"
    with pytest.raises(ValueError, match=said):
        read_contract(numbered, echoes={"van": "van"})
    assert read_contract(DAYS, echoes={"month": "van"}).echoes == ((("month",), "van"),)


def _library(tmp_path: Path, **keys: Any) -> Path:
    listed = {"tools": [DAYS]} | keys
    (tmp_path / "tools.json").write_text(json.dumps(listed), encoding="utf-8")
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": []}), encoding="utf-8")
    return tmp_path


def test_a_library_names_the_arguments_its_tools_answer_about(tmp_path: Path) -> None:
    held = read_library(_library(tmp_path, echoes={"days": ECHOES})).tools["days"]
    assert held.echoes == TOLD.echoes


@pytest.mark.parametrize(
    ("echoes", "says"),
    [
        ({"day": ECHOES}, "'echoes' names no tool: 'day'$"),
        ({"days": {"van": "van"}}, "'echoes': no result of days is shown to hold 'van'$"),
        ({"days": ["van"]}, "echoes"),
        ({"days": {"month": 3}}, "echoes"),
    ],
    ids=["no-tool", "no-field", "a-list", "a-number"],
)
def test_a_library_is_refused_a_claim_it_misspells(tmp_path: Path, echoes: Any, says: str) -> None:
    with pytest.raises((TypeError, ValueError), match=says):
        read_library(_library(tmp_path, echoes=echoes))


def test_a_server_s_listing_is_read_with_what_the_caller_says_it_repeats() -> None:
    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(DAYS)])

    async def called(_: Any, __: Any) -> types.CallToolResult:
        return types.CallToolResult(content=[])

    async def read(echoes: dict[str, dict[str, str]]) -> dict[str, Contract] | str:
        async with Client(Server("fleet", on_list_tools=listed, on_call_tool=called)) as client:
            try:
                return await read_server(client, echoes=echoes)
            except ValueError as error:
                return str(error)

    live = asyncio.run(read({"days": ECHOES}))
    assert isinstance(live, dict)
    assert live["days"].echoes == TOLD.echoes
    assert asyncio.run(read({"day": ECHOES})) == "echoes names no tool the server lists: 'day'"


def _answered(gate: Gate, arguments: dict[str, Any], value: Any) -> str | None:
    assert gate.before("days", arguments) is None
    return gate.after("days", value, arguments, gate.made("days"))


def test_a_gate_refuses_a_reply_about_another_van_and_names_neither() -> None:
    gate = _gate({"days": TOLD})
    asked = {"van": "van_1", "month": "2026-12"}
    assert _answered(gate, asked, _about("van_1")) is None
    assert _answered(gate, asked, _about("van_2")) == OTHER
    assert _answered(gate, asked, _about("van_1", "2026-01")) == (
        "days answered about another month: days.month is not the one it was called with"
    )
    # A month left out is the server's to choose, and the van is still the one asked for.
    assert _answered(gate, {"van": "van_1"}, _about("van_1", "2026-01")) is None
    assert _answered(gate, {"van": "van_1"}, _about("van_2", "2026-01")) == OTHER
    left = TOLD.about_another(_about("van_2", "2026-01"), {"month": "2026-12"})
    assert left == "days answered about another month: days.month is not the one it was called with"


def test_a_reply_refused_for_its_van_is_an_outcome_no_policy_read() -> None:
    """The call was made, so a policy holds what any answer of it may have led to."""
    policy = read_policy(
        {
            "name": "nothing is sent past a warning",
            "initial": "clear",
            "bad": ["sent"],
            "transitions": [
                {
                    "from": "clear",
                    "tool": "days",
                    "result": {"properties": {"note": {"const": "warned"}}, "required": ["note"]},
                    "to": "warned",
                },
                {"from": "warned", "tool": "send", "to": "sent"},
            ],
        }
    )
    for van, refused in (("van_1", False), ("van_2", True)):
        gate = _gate({"days": TOLD, "send": SENT}, policies=[policy])
        _answered(gate, {"van": "van_1"}, _about(van))
        assert (gate.before("send", {"to": "a"}) is not None) is refused


TASK = read_task("the days", {"month": TEXT}, _record(month=TEXT))
PROGRAM = read_program('c1 = days(van="van_1", month=month)\nreturn c1\n')


def _ran(value: Any, **rules: Any) -> Run:
    return run(
        PROGRAM, {"days": TOLD}, TASK, {"month": "2026-12"}, {"days": lambda **_: value}, **rules
    )


def test_a_run_refuses_a_result_about_another_van_and_lays_it_on_the_tool_or_the_claim() -> None:
    assert _ran(_about("van_1")).ok
    ran = _ran(_about("van_2"))
    assert (ran.outcome, ran.refused, ran.broken) == ("refused", OTHER, (OTHER,))
    assert ran.why is not None
    assert (ran.why.check, ran.why.tool) == ("echoed", "days")
    assert blame(ran, {"days": TOLD}, proven=True) == (
        "days answered about another argument than its call's: its server's, or the declaration"
    )


def test_a_run_not_enforced_records_the_break_and_goes_on() -> None:
    assert (_ran(_about("van_2"), enforce=False)).broken == (OTHER,)
    # A result that lacks the field is outside its contract, which the run has named.
    (said,) = _ran({"month": "2026-12", "trip": 3}, enforce=False).broken
    assert said.startswith("days returned a value outside its contract")


def test_a_run_not_enforced_reads_every_claim_of_a_tool() -> None:
    slips = DAYS | {"outputSchema": _record(van=TEXT, slip=TEXT)}
    tools = {"days": read_contract(slips, echoes={"van": "van"}, mints=["slip"])}
    program = read_program('c1 = days(van="van_1")\nc2 = days(van="van_1")\nreturn c2\n')
    answers = {"days": lambda **_: {"van": "van_2", "slip": "s1"}}
    task = read_task("the slip", {}, _record(slip=TEXT))
    ran = run(program, tools, task, {}, answers, enforce=False)
    about = "days answered about another van: days.van is not the one it was called with"
    assert ran.broken == (
        about,
        about,
        "days returned again a value it returned at days.slip",
    )


def test_a_value_is_read_before_the_field_it_is_minted_at_is_kept() -> None:
    """A result refused for its van returned nothing, so its slip may come again."""
    slips = DAYS | {"outputSchema": _record(van=TEXT, slip=TEXT)}
    held = read_contract(slips, echoes={"van": "van"}, mints=["slip"])
    gate, asked = _gate({"days": held}), {"van": "van_1"}
    assert _answered(gate, asked, {"van": "van_2", "slip": "s1"}) is not None
    assert _answered(gate, asked, {"van": "van_1", "slip": "s1"}) is None
    again = "days returned again a value it returned at days.slip"
    assert _answered(gate, asked, {"van": "van_1", "slip": "s1"}) == again


_JSON = st.recursive(
    st.none() | st.booleans() | st.integers(-2, 2) | st.sampled_from([0.0, 1.0, 1.5, "", "1"]),
    lambda held: st.lists(held, max_size=2) | st.dictionaries(st.sampled_from("ab"), held),
    max_leaves=4,
)


def _same(one: Any, other: Any) -> bool:
    """Return whether two JSON values are one, `true` no number and 1.0 the number 1."""
    if isinstance(one, bool) or isinstance(other, bool):
        return one is other
    if isinstance(one, list) and isinstance(other, list):
        return len(one) == len(other) and all(map(_same, one, other))
    if isinstance(one, dict) and isinstance(other, dict):
        return one.keys() == other.keys() and all(_same(one[key], other[key]) for key in one)
    return (type(one) in (int, float) and type(other) in (int, float) and one == other) or (
        type(one) is type(other) and one == other
    )


@example(asked=1, told=True)
@example(asked=[1], told=[1.0])
@given(asked=_JSON, told=_JSON)
def test_a_reply_passes_where_its_field_is_the_argument_as_one_json_value(
    asked: Any, told: Any
) -> None:
    held = read_contract(
        {"name": "days", "inputSchema": _record(at={}), "outputSchema": _record(at={})},
        echoes={"at": "at"},
    )
    assert (held.about_another({"at": told}, {"at": asked}) is None) is _same(asked, told)


#: The trips of the vans a call lists, or of one van, and the vans it read.
TRIPS = {
    "name": "trips",
    "inputSchema": _record(
        "month", vans={"type": "array", "items": TEXT}, van={"enum": ["v1", None]}, month=COUNT
    ),
    "outputSchema": _record(
        trips={"type": "array", "items": _record("van", van=TEXT, note=TEXT)},
        read={"type": "array", "items": TEXT},
    ),
}


def _trips(*vans: object) -> dict[str, Any]:
    return {"trips": [{"van": van} for van in vans], "read": list(vans)}


def test_a_gate_refuses_a_list_about_other_vans_and_one_that_leaves_a_van_out() -> None:
    held = read_contract(TRIPS, echoes={"trips[].van": "vans"})
    other = "trips answered about other vans: trips.trips[].van are not the ones it was called with"
    asked = {"vans": ["v1", "v2"], "month": 1}

    def said(asked: dict[str, Any], value: Any) -> str | None:
        gate = _gate({"trips": held})
        assert gate.before("trips", asked) is None
        return gate.after("trips", value, asked, gate.made("trips"))

    assert said(asked, _trips("v2", "v1", "v1")) is None
    assert said(asked, _trips("v1", "v2", "v9")) == other
    assert said(asked, _trips("v1")) == other
    assert said(asked, _trips()) == other
    assert said({"vans": [], "month": 1}, _trips()) is None
    # A list the call leaves out is the server's to choose.
    assert said({"month": 1}, _trips("v9")) is None


def test_each_item_repeats_an_argument_that_is_no_list() -> None:
    held = read_contract(TRIPS, echoes={"trips[].van": "van", "read[]": "van"})
    assert held.echoes == ((("trips", "[]", "van"), "van"), (("read", "[]"), "van"))
    asked = {"van": "v1", "month": 1}
    assert held.about_another(_trips("v1", "v1"), asked) is None
    assert held.about_another(_trips(), asked) is None
    said = "trips answered about another van: trips.{} is not the one it was called with"
    assert held.about_another(_trips("v1", "v2"), asked) == said.format("trips[].van")
    assert held.about_another({**_trips("v1"), "read": ["v2"]}, asked) == said.format("read[]")


def test_a_field_is_compared_past_a_number_that_is_repeated() -> None:
    days = {"name": "days", "inputSchema": _record(at=COUNT, van=TEXT)}
    held = read_contract(
        days | {"outputSchema": _record(at=COUNT, van=TEXT)}, echoes={"at": "at", "van": "van"}
    )
    said = "days answered about another van: days.van is not the one it was called with"
    assert held.about_another({"at": 1, "van": "v2"}, {"at": 1, "van": "v1"}) == said


def test_a_result_that_is_a_list_repeats_an_argument_in_its_items() -> None:
    rows = TRIPS | {"outputSchema": {"type": "array", "items": _record(**{"van-id": TEXT})}}
    held = read_contract(rows, echoes={'[]["van-id"]': "vans"})
    assert held.about_another([{"van-id": "v1"}], {"vans": ["v1"]}) is None
    assert held.about_another([{"van-id": "v2"}], {"vans": ["v1"]}) == (
        'trips answered about other vans: trips[]["van-id"] are not the ones it was called with'
    )


@pytest.mark.parametrize(
    "value",
    [{}, {"trips": 3}, {"trips": [3]}, {"trips": [{"van": "v9"}, {}]}],
    ids=["no-list", "no-array", "no-object", "an-item-that-lacks-it"],
)
def test_a_list_outside_its_contract_is_compared_with_nothing(value: Any) -> None:
    held = read_contract(TRIPS, echoes={"trips[].van": "vans", "read[]": "vans"})
    assert held.about_another(value, {"vans": ["v1"]}) is None
    other = "trips answered about other vans: trips.read[] are not the ones it was called with"
    assert held.about_another(value | {"read": ["v2"]}, {"vans": ["v1"]}) == other


@pytest.mark.parametrize(
    ("echoes", "says"),
    [
        ({"trips.van": "vans"}, "no result of trips is shown to hold 'trips.van'"),
        ({"trips[]van": "vans"}, "no result of trips is shown to hold 'trips[]van'"),
        ({"trips[].note": "vans"}, "no result of trips is shown to hold 'trips[].note'"),
        ({"trips[][]": "vans"}, "no result of trips is shown to hold 'trips[][]'"),
        ({"[].van": "vans"}, "no result of trips is shown to hold '[].van'"),
        ({"trips[].van": "day"}, "trips takes no argument 'day'"),
        ({"trips[]": "vans"}, "no value is both 'trips[]' of a result of trips and its 'vans'"),
        ({"read[]": "month"}, "no value is both 'read[]' of a result of trips and its 'month'"),
    ],
    ids=["no-item", "no-dot", "some-lack-it", "no-array", "no-list", "no-argument", "item", "set"],
)
def test_a_claim_no_list_can_be_held_to_is_refused(echoes: dict[str, str], says: str) -> None:
    with pytest.raises(ValueError, match=f"^{re.escape(says)}$"):
        read_contract(TRIPS, echoes=echoes)


@pytest.mark.parametrize(
    ("asked", "field", "read"),
    [
        ({"type": "array", "items": TEXT}, {"type": "array", "items": TEXT}, False),
        ({"type": "array"}, COUNT, True),
        ({"type": ["string", "array"], "items": COUNT}, TEXT, True),
        ({"type": ["string", "array"], "items": COUNT}, COUNT, True),
        ({"type": ["string", "array"], "items": COUNT}, {"type": "null"}, False),
        ({"type": "array", "items": _record("id", id=TEXT)}, TEXT, False),
    ],
    ids=["a-list-in-each", "items-unsaid", "the-text", "a-member", "neither", "a-member-s-field"],
)
def test_a_field_of_an_item_is_the_argument_or_a_member_of_it(
    asked: Any, field: Any, *, read: bool
) -> None:
    """An item holds a member of a list asked, so one that holds a list itself repeats none."""
    shown = {
        "name": "rows",
        "inputSchema": _record(of=asked),
        "outputSchema": _record(rows={"type": "array", "items": field}),
    }
    if read:
        assert read_contract(shown, echoes={"rows[]": "of"}).echoes == ((("rows", "[]"), "of"),)
    else:
        with pytest.raises(ValueError, match="no value is both"):
            read_contract(shown, echoes={"rows[]": "of"})


def test_a_key_written_as_an_item_is_a_field() -> None:
    odd = {"name": "odd", "inputSchema": _record(at=TEXT), "outputSchema": _record(**{"[]": TEXT})}
    held = read_contract(odd, echoes={'["[]"]': "at"})
    assert held.about_another({"[]": "a"}, {"at": "a"}) is None
    assert held.about_another({"[]": "b"}, {"at": "a"}) is not None


@example(asked=[1, 1], told=[1.0])
@example(asked=[True], told=[1])
@example(asked=[[1]], told=[1])
@given(asked=_JSON, told=st.lists(_JSON, max_size=3))
def test_a_list_repeats_the_members_of_a_list_asked_as_one_set_and_any_other_argument_in_each_item(
    asked: Any, told: list[Any]
) -> None:
    held = read_contract(
        {
            "name": "rows",
            "inputSchema": _record(at={}),
            "outputSchema": _record(rows={"type": "array", "items": _record(at={})}),
        },
        echoes={"rows[].at": "at"},
    )
    if isinstance(asked, list):
        passes = all(any(_same(one, other) for other in told) for one in asked) and all(
            any(_same(one, other) for other in asked) for one in told
        )
    else:
        passes = all(_same(asked, one) for one in told)
    rows = {"rows": [{"at": one} for one in told]}
    assert (held.about_another(rows, {"at": asked}) is None) is passes
