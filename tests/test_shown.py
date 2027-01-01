"""A gate holds a read to what the call before it left, where that call was surely the last."""

from __future__ import annotations

import asyncio
import itertools
import math
import warnings
from collections.abc import Iterator, Sequence
from typing import Any

from mcp import Client, types
from mcp.server.lowlevel import Server

from valgebra_planning.contracts import read_contract, read_postcondition, unshown
from valgebra_planning.policy import agreeing
from valgebra_planning.proxy import Gate, read_proxy

ARRIVED = {"properties": {"arrived": {"const": True}}, "required": ["arrived"]}


def _tool(name: str, result: dict[str, Any], **hints: bool) -> dict[str, Any]:
    at = {"type": "object", "properties": {"at": {"type": "string"}}, "required": ["at"]}
    output = {"type": "object", "properties": result, "required": [*result]}
    return {"name": name, "inputSchema": at, "outputSchema": output, "annotations": hints}


SPECS = [
    _tool("walk", {"arrived": {"type": "boolean"}}),
    _tool("turn", {"turned": {"type": "boolean"}}),
    _tool("stop", {"stopped": {"type": "boolean"}}),
    _tool("look", {"distance": {"type": "number"}}, readOnlyHint=True),
    # A read that may act: it moves the head it looks with.
    _tool("scan", {"distance": {"type": "number"}}),
]
TOOLS = {spec["name"]: read_contract(spec) for spec in SPECS}
NEAR = {"properties": {"distance": {"maximum": 1}}}
CLAIMS = tuple(
    read_postcondition(
        {"after": "walk", "when": ARRIVED, "read": read, "with": {"at": "at"}, "shows": NEAR}, TOOLS
    )
    for read in ("look", "scan")
)
ANSWERS: dict[str, dict[str, Any]] = {
    "walk": {"arrived": True},
    "turn": {"turned": True},
    "stop": {"stopped": True},
    "look": {"distance": 5},
    "scan": {"distance": 5},
}
FAR = "returned a value outside the postcondition of walk on {} (distance: maximum 1)"


def _gate(**rules: Any) -> Gate:
    return Gate(TOOLS, [], [], postconditions=CLAIMS, **rules)


def _made(gate: Gate, tool: str, at: str = "box") -> Any:
    assert gate.before(tool, {"at": at}) is None
    return gate.made(tool)


def _answered(gate: Gate, call: Any, value: Any = None) -> str | None:
    given_back = ANSWERS[call.tool] if value is None else value
    return gate.after(call.tool, given_back, call.arguments, call)


class _Interval:
    """One call of a session: when it is sent, known lost, and over, and what it answers."""

    def __init__(self, tool: str, outcome: str, at: str = "box") -> None:
        self.tool, self.outcome, self.at = tool, outcome, at
        self.sent = self.gone = self.over = math.inf
        self.call: Any = None


def _held(read: _Interval, calls: Sequence[_Interval]) -> bool:
    """Return whether ``read`` surely follows a walk to its place with nothing between that acts.

    A call acts at some time from its send until it is over. The walk returned before the read
    was sent, and each other call that may act was over before the walk was sent: any other may
    act between the two in some order.
    """
    acting = [call for call in calls if call.tool != "look" and call is not read]
    sent = [call for call in acting if call.sent < read.over]
    return any(
        (walk.tool, walk.outcome, walk.at) == ("walk", "result", read.at)
        and walk.over < read.sent
        and all(other is walk or other.over < walk.sent for other in sent)
        for walk in sent
    )


def _orders(calls: int) -> Iterator[tuple[int, ...]]:
    """Yield each order ``calls`` calls are sent and end in, a call's number at both."""
    yield from set(itertools.permutations([*range(calls)] * 2))


def _session(order: tuple[int, ...], calls: Sequence[_Interval]) -> Iterator[tuple[Any, Any]]:
    """Make ``calls`` in ``order``; yield what the gate says of each read and what it should."""
    gate = _gate(settles=agreeing({"stop": ["walk", "turn"]}))
    for now, which in enumerate(order):
        one = calls[which]
        if one.sent == math.inf:
            one.sent, one.call = now, _made(gate, one.tool, one.at)
            continue
        if one.outcome == "lost":
            gate.lost(one.call)
            one.gone = now
            continue
        # A walk that did not arrive answers so, and an answer no schema holds is read by none.
        value = {"short": {"arrived": False}, "unread": {"arrived": "yes"}}.get(one.outcome)
        one.over = now
        if one.outcome == "error":
            gate.errored(one.tool, one.call)
        elif one.tool in {"look", "scan"}:
            said = f"{one.tool} {FAR.format(one.tool)}" if _held(one, calls) else None
            yield _answered(gate, one.call), said
        else:
            assert (_answered(gate, one.call, value) is None) == (one.outcome != "unread")
        # A stop ends each call it settles that was known lost as it was sent.
        for other in calls if one.tool == "stop" and one.outcome == "result" else ():
            if other.tool in {"walk", "turn"} and other.gone < one.sent:
                other.over = min(other.over, now)


OUTCOMES = ("result", "error", "lost")


def test_a_read_is_held_where_every_order_the_calls_may_act_in_puts_it_after_the_walk() -> None:
    """Three calls in each of their 90 orders: a walk, any other call, and a read."""
    held = 0
    others = [(tool, outcome) for tool in TOOLS for outcome in OUTCOMES]
    for first, other, read, order in itertools.product(
        ("result", "short", "unread", "error"), others, ("look", "scan"), [*_orders(3)]
    ):
        calls = [_Interval("walk", first), _Interval(*other), _Interval(read, "result")]
        for said, expected in _session(order, calls):
            assert said == expected, (first, other, read, order)
            held += said is not None
    assert held > 100


def test_a_call_no_answer_came_for_holds_no_read_until_a_stop_ends_it() -> None:
    """Four calls in each of their 2,520 orders: one lost, a stop that ends it, a walk, a look."""
    held = 0
    for (tool, outcome), order in itertools.product(
        [("turn", "lost"), ("look", "lost"), ("walk", "lost")], [*_orders(4)]
    ):
        calls = [
            _Interval(tool, outcome),
            _Interval("stop", "result"),
            _Interval("walk", "result"),
            _Interval("look", "result"),
        ]
        for said, expected in _session(order, calls):
            assert said == expected, (tool, order)
            held += said is not None
    assert held > 50


def test_a_read_after_the_walk_is_refused_at_each_value_outside_and_passes_inside() -> None:
    gate = _gate()
    assert _answered(gate, _made(gate, "walk")) is None
    for _ in range(2):
        assert _answered(gate, _made(gate, "look")) == "look " + FAR.format("look")
        assert _answered(gate, _made(gate, "look"), {"distance": 1}) is None
    # The claim is about the place walked to.
    assert _answered(gate, _made(gate, "look", "door")) is None


def test_calls_a_gate_is_told_no_send_of_are_read_one_after_the_other() -> None:
    gate = _gate()
    box = {"at": "box"}
    for tool in ("walk", "look"):
        assert gate.before(tool, box) is None
    assert gate.after("walk", ANSWERS["walk"], box) is None
    assert gate.after("look", ANSWERS["look"], box) == "look " + FAR.format("look")
    assert gate.after("turn", ANSWERS["turn"], box) is None
    assert gate.after("look", ANSWERS["look"], box) is None
    assert gate.after("walk", ANSWERS["walk"], box) is None
    gate.errored("turn")
    assert gate.after("look", ANSWERS["look"], box) is None


def test_a_walk_whose_result_is_refused_leaves_no_read_held() -> None:
    gate = _gate()
    assert _answered(gate, _made(gate, "walk"), {"arrived": "yes"}) is not None
    assert _answered(gate, _made(gate, "look")) is None


def test_a_gate_rests_but_where_a_read_is_yet_held_to_a_walk() -> None:
    gate = _gate()
    assert _answered(gate, _made(gate, "walk"), {"arrived": False}) is None
    assert gate.resting()
    assert _answered(gate, _made(gate, "walk")) is None
    assert not gate.resting()
    assert _answered(gate, _made(gate, "turn")) is None
    assert gate.resting()


def test_a_walk_followed_by_a_claim_of_another_call_holds_no_read() -> None:
    claim = {"after": "turn", "read": "look", "with": {"at": "at"}, "shows": NEAR}
    gate = Gate(TOOLS, [], [], postconditions=(read_postcondition(claim, TOOLS),))
    assert _answered(gate, _made(gate, "walk")) is None
    assert _answered(gate, _made(gate, "look")) is None
    assert _answered(gate, _made(gate, "turn")) is None
    assert _answered(gate, _made(gate, "look")) is not None
    # A claim of every result is of none a call that answered with an error left.
    gate.errored("turn", _made(gate, "turn"))
    assert _answered(gate, _made(gate, "look")) is None


def test_a_claim_reads_only_the_calls_that_give_each_argument_it_fixes() -> None:
    box, far = {"at": "box"}, ANSWERS["look"]
    for given, asked, held in ((box, box, True), (box, {}, False), ({}, box, False)):
        said = [*unshown(CLAIMS, ("walk", given, ANSWERS["walk"]), "look", asked, far)]
        named = "the postcondition of walk on look"
        assert said == [(named, "look " + FAR.format("look"))] * held


def test_a_claim_of_a_call_that_acted_holds_no_read() -> None:
    """Whether a call that returned acted is never seen, so its trace is the verifier's alone."""
    claim = {"after": "walk", "when": "acted", "read": "look", "with": {"at": "at"}, "shows": NEAR}
    gate = Gate(TOOLS, [], [], postconditions=(read_postcondition(claim, TOOLS),))
    assert _answered(gate, _made(gate, "walk")) is None
    assert gate.resting()
    assert _answered(gate, _made(gate, "look")) is None


def test_a_proxy_answers_no_reading_its_library_says_the_walk_leaves_impossible() -> None:
    listing = [types.Tool.model_validate(TOOLS[name].listing) for name in ("walk", "look")]

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=listing)

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        return types.CallToolResult(content=[], structured_content=ANSWERS[params.name])

    async def session(**rules: Any) -> list[str]:
        server = Server("robot", on_list_tools=listed, on_call_tool=called)
        async with (
            Client(server) as robot,
            Client(await read_proxy(robot, library=TOOLS, **rules)) as client,
        ):
            answers = [await client.call_tool(tool, {"at": "box"}) for tool in ("walk", "look")]
            return ["".join(getattr(b, "text", "") for b in one.content) for one in answers]

    with warnings.catch_warnings():
        # The server lists two of the library's tools, and the rest are named as the proxy starts.
        warnings.simplefilter("ignore")
        without, held = asyncio.run(session()), asyncio.run(session(postconditions=CLAIMS))
    assert without == ['{"arrived": true}', '{"distance": 5}']
    assert held == ['{"arrived": true}', "refused: look " + FAR.format("look")]
