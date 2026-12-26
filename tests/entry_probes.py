"""What each Fixed and Security entry of the changelog says, asked of the package's public names.

`tools/entries.py` asks these questions of a release in an environment of its own and
`tests/test_entries.py` asks them of the tree, so this module imports what both releases hold: a
name one of them lacks is imported inside the question. A fix adds its entry's probe here, and the
first fix after a release takes the place of that release's probes.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp import Client, MCPError, types
from mcp.server.lowlevel import Server

from valgebra_planning import servers
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import ProgramError, read_program
from valgebra_planning.library import Library, read_library
from valgebra_planning.meaning import findings
from valgebra_planning.planner import plan
from valgebra_planning.policy import Monitor, read_policy
from valgebra_planning.program import Branch, render
from valgebra_planning.proxy import proxy
from valgebra_planning.run import run


@dataclass(frozen=True)
class Probe:
    """One question asked of two cases: one the two releases answer apart, and a control.

    Both releases answer the control alike, so a question that stops short of the code the entry
    is about, in one release or in both, shows there. An answer is a JSON value, and one that ends
    in an error is ``raises`` and the error's name.
    """

    #: The words the entry opens with.
    entry: str
    question: Callable[[Any], Any]
    case: Any
    #: What the entry says the last release answers, and what it says this one does.
    then: Any
    now: Any
    control: Any
    alike: Any


def _tested(argument: str) -> str:
    """Return how a test of ``argument``, a field of a name the program binds, is read."""
    try:
        read = read_program(
            f"send = look(x=x)\nif x in {argument}:\n    return x\nstop(x)\n", ["x"]
        )
    except ProgramError:
        return "refused"
    return f"read as {read.end.against}" if isinstance(read.end, Branch) else "read"


def _planned(after: str) -> str:
    """Return the plan of a call a policy has ``after`` an answer its guard lists or describes."""
    refusing = after == "refused"
    answers, ended = {"enum": ["yes", "no"]}, {"type": "boolean"}
    contracts = {
        name: read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object"},
                "outputSchema": {
                    "type": "object",
                    "properties": {field: values},
                    "required": [field],
                },
            }
        )
        for name, field, values in (("ask", "answer", answers), ("act", "done", ended))
    }
    guard = {
        "refused": {"properties": {"answer": {"const": "no"}}},
        "allowed": {"properties": {"answer": {"const": "yes"}}},
        "every answer": {"required": ["answer"]},
        "some answers": {"properties": {"answer": {"pattern": "^y"}}},
    }[after]
    policy = read_policy(
        {
            "name": "asked first",
            "initial": "unasked",
            "bad": ["violated"],
            "transitions": [
                {"from": "unasked", "tool": "act", "to": "violated"},
                {"from": "unasked", "tool": "ask", "to": "asked"},
                {"from": "asked", "tool": "ask", "result": guard, "to": "after"},
                {"from": "after" if refusing else "asked", "tool": "act", "to": "violated"},
            ],
        }
    )
    program = plan(contracts, read_task("t", {}, ended), policies=[policy]).program
    return "none" if program is None else render(program)


def _compared(number: str) -> str:
    """Return the test of a value's equality with ``number`` as it is read."""
    try:
        read = read_program(f"c1 = look()\nif c1.n == {number}:\n    return c1\nstop(c1)\n")
    except ProgramError:
        return "refused"
    return render(read).splitlines()[1]


def _led_out(refused: str) -> list[str]:
    """Return the ways out named where a gesture is ``refused`` while the arm holds a pose."""
    release = {"properties": {"action": {"const": "release"}}}
    leading = {"tool": "arm", "arguments": release} if refused == "arm" else {"tool": "rest"}
    policy = read_policy(
        {
            "name": "one pose at a time",
            "initial": "posed",
            "bad": ["refused"],
            "transitions": [
                {"from": "posed", **leading, "to": "free"},
                {"from": "posed", "tool": refused, "to": "refused"},
            ],
        }
    )
    return Monitor(policy).ways_out(refused, arguments={"action": "bow"})


def _returned(tool: str) -> dict[str, Any]:
    """Return what a run sent and returned where ``tool`` writes in the objects it holds, or not."""
    pose = {"type": "object", "properties": {"x": {"type": "number", "maximum": 0.6}}}
    way = {"enum": ["clear", "blocked"]}
    contracts = {
        name: read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": given, "required": [*given]},
                "outputSchema": {"type": "object", "properties": {"way": way}, "required": ["way"]},
            }
        )
        for name, given in (("look", {}), ("reach", {"pose": pose}))
    }
    writes = tool == "writes"
    state, given, sent = {"way": "clear"}, {"pose": {"x": 0.5}}, []

    def look() -> dict[str, str]:
        return state

    def reach(pose: dict[str, float]) -> dict[str, str]:
        sent.append(pose["x"])
        if writes:
            state["way"] = "blocked"
            pose["x"] *= 11
        return {"way": "blocked"}

    program = read_program(
        "c1 = look()\nc2 = reach(pose=pose)\nc3 = reach(pose=pose)\nreturn c1.way\n"
    )
    task = read_task("t", {"pose": pose}, way)
    ran = run(program, contracts, task, given, {"look": look, "reach": reach}, enforce=False)
    return {"sent": sent, "returned": ran.value, "the caller's": given["pose"]["x"]}


def _asked_through_a_proxy(robot: str) -> object:
    """Return what a proxy's client is answered by a tool whose server asks it, or asks no one."""
    yes = {"type": "object", "properties": {"yes": {"type": "boolean"}}, "required": ["yes"]}
    spec = {"name": "confirm", "inputSchema": {"type": "object"}, "outputSchema": yes}

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[types.Tool.model_validate(spec)])

    async def called(context: Any, params: types.CallToolRequestParams) -> Any:
        if robot == "asks no one" or params.input_responses is not None:
            return types.CallToolResult(content=[], structured_content={"yes": True})
        if context.session.client_capabilities.elicitation is None:
            raise MCPError(-32021, "no one to ask")
        form = types.ElicitRequestFormParams(message="Yes?", requested_schema=yes)
        return types.InputRequiredResult(input_requests={"q": types.ElicitRequest(params=form)})

    async def answering(context: Any, params: Any) -> types.ElicitResult:
        assert (context, params) != (None, None)
        return types.ElicitResult(action="accept", content={"yes": True})

    async def session() -> object:
        declaring = getattr(servers, "declaring", None)
        server = Server("robot", on_list_tools=listed, on_call_tool=called)
        layers = None if declaring is None else [declaring]
        async with Client(server, middleware=layers) as upstream:
            listing = (await upstream.list_tools()).tools
            rule = {"confirm": {"form": yes}}
            front = proxy(
                upstream, listing, {"confirm": read_contract(spec)}, forwards_elicitation=rule
            )
            async with Client(front, elicitation_callback=answering) as client:
                answer = await client.call_tool("confirm", {})
                return answer.structured_content or getattr(answer.content[0], "text", None)

    return asyncio.run(session())


def _answers_with_its_label(label: str) -> object:
    """Return whether the program planned to grasp what a label names returns the label."""
    ids = {name: {"type": "string", "pattern": f"^{name}_[0-9]+$"} for name in ("obj", "g")}
    text = {"type": "string"}
    shapes = {
        "detect": ({"label": text}, {"object_id": ids["obj"]}),
        "grasp": ({"object_id": ids["obj"]}, {"grasp_id": ids["g"]}),
        "release": ({"grasp_id": ids["g"]}, {"left": ids["g"]}),
    }
    tools = {
        name: read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
                "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
            }
        )
        for name, (takes, gives) in shapes.items()
    }
    held = {"label": text if label == "any text" else {"enum": ["cup"]}}
    program = plan(tools, read_task("grasp", held, ids["g"]), errors=True, depth=3).program
    assert program is not None
    return "return label" in render(program)


def _open_sides(speed: str) -> list[str]:
    """Return what `check` notes of a walk whose speed's number is written ``speed``."""
    written = {
        "in place": {"type": "number"},
        "behind a reference": {"$ref": "#/definitions/speed"},
    }
    walk = {
        "name": "walk",
        "inputSchema": {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"speed": written[speed] | {"maximum": 0.5}},
            "definitions": {"speed": {"type": "number"}},
        },
    }
    found = findings(Library({"walk": read_contract(walk)}, ()))
    return [one.finding for one in found if one.finding.endswith("bound")]


def _capped(draft: str) -> list[str]:
    """Return the keywords `check` notes of a speed capped beside a `$ref` in a schema's draft."""
    walk = {
        "name": "walk",
        "inputSchema": {
            "$schema": draft,
            "type": "object",
            "properties": {"speed": {"$ref": "#/definitions/speed", "maximum": 0.5}},
            "definitions": {"speed": {"type": "number"}},
        },
    }
    found = findings(Library({"walk": read_contract(walk)}, ()))
    notes = [one.finding for one in found if "asserts nothing" in one.finding]
    return [note.removeprefix("the input schema's ") for note in notes]


def _guarded(place: str) -> list[str]:
    """Return what `check` notes of an `enum` misspelled in a policy's guard, or in a tool's schema.

    The library is read from its files, whose text the note reads.
    """
    listing = {"enun" if place == "schema" else "enum": ["ready", "off"]}
    asked = {"enun" if place == "guard" else "enum": ["ready"]}
    output = {"type": "object", "properties": {"status": listing}, "required": ["status"]}
    tools = [
        {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": output},
        {"name": "walk", "inputSchema": {"type": "object"}},
    ]
    look = {"from": "start", "tool": "look", "result": {"properties": {"status": asked}}}
    walk = {"from": "start", "tool": "walk", "to": "hit"}
    moves = [look | {"to": "seen"}, walk]
    policy = {"name": "walking", "initial": "start", "bad": ["hit"], "transitions": moves}
    with tempfile.TemporaryDirectory() as folder:
        for name, listed in (("tools", tools), ("policies", [policy])):
            text = json.dumps({name: listed})
            (Path(folder) / f"{name}.json").write_text(text, encoding="utf-8")
        found = findings(read_library(Path(folder)))
    said = (f"{one.where}: {one.finding}" for one in found if "`enun`" in one.finding)
    return [note.partition(" asserts nothing")[0] for note in said]


def _addressed(to: dict[str, Any]) -> list[str]:
    """Return what `check` notes of a tool's argument ``to`` whose type is an address's."""
    address = {"type": "string", "format": "email"}
    root = {"type": "object", "properties": {"to": to}, "$defs": {"Email": address}}
    found = findings(Library({"mail": read_contract({"name": "mail", "inputSchema": root})}, ()))
    return [one.finding for one in found]


def _asked_again(modes: list[str]) -> list[str]:
    """Return where each way out of a refusal leads, a yes to an `a` and to a `b` taken before.

    A later transition takes a yes to each of ``modes`` to the state the refused call is made in.
    """

    def ask(to: str, *asked: str) -> dict[str, Any]:
        guards = ("arguments", "mode", asked), ("result", "ok", (True,))
        held = {
            side: {
                "type": "object",
                "properties": {key: {"enum": list(members)}},
                "required": [key],
            }
            for side, key, members in guards
        }
        return {"from": "start", "tool": "ask", "to": to} | held

    act = [{"from": state, "tool": "act", "to": "refused"} for state in ("start", "asked")]
    moves = [ask("asked", "a"), ask("asked", "b"), ask("done", *modes), *act]
    policy = {"name": "asked", "initial": "start", "bad": ["refused"], "transitions": moves}
    ways = Monitor(read_policy(policy)).ways_out("act")
    return [way.rpartition(" leads to ")[2] for way in ways]


def _planned_for_any_note(typed: str) -> str:
    """Return the plan for a note one of two tools takes, their schemas ``typed`` or not."""
    kind = {"type": "object"} if typed == "typed" else {}
    ended = {"type": "string", "pattern": "^filed_[0-9]+$"}
    contracts = {
        name: read_contract(
            {
                "name": name,
                "inputSchema": {
                    "type": "object",
                    "properties": dict.fromkeys(given, kind | note),
                    "required": given,
                },
                "outputSchema": {"type": "object"} | result,
            }
        )
        for name, given, note, result in (
            ("read", [], {}, {}),
            ("file", ["note"], {"required": ["title"]}, _FILED),
            ("name", ["note"], {"properties": {"title": {"type": "string"}}}, _FILED),
        )
    }
    program = plan(contracts, read_task("t", {}, ended)).program
    return "none" if program is None else render(program)


def _embedded(dialect: str) -> str:
    """Return whether a tool's pose, a resource of its own ``dialect``, takes two numbers."""
    key = "items" if "draft-07" in dialect else "prefixItems"
    pose = {"$id": "https://example.com/pose", "$schema": dialect, "type": "array"}
    root = {
        "type": "object",
        "properties": {"at": {"$ref": "https://example.com/pose"}},
        "$defs": {"pose": pose | {key: [{"type": "number"}, {"type": "number"}]}},
    }
    [at] = read_contract({"name": "walk", "inputSchema": root}).arguments
    return f"[1, 2] {at.values.is_valid([1, 2])}, ['a'] {at.values.is_valid(['a'])}"


def _planned_for(goal: dict[str, Any]) -> str:
    """Return the plan for ``goal`` with one tool, which says whether it spoke."""
    said = {"type": "object", "properties": {"said": {"enum": ["spoken"]}}, "required": ["said"]}
    say = {"name": "say", "inputSchema": {"type": "object"}, "outputSchema": said}
    program = plan({"say": read_contract(say)}, read_task("t", {}, goal)).program
    return "none" if program is None else render(program)


#: What a tool filing a note returns.
_FILED = {
    "properties": {"id": {"type": "string", "pattern": "^filed_[0-9]+$"}},
    "required": ["id"],
}


#: How a plan for a note begins: `file` takes one with a title.
_FILING = "c1 = read()\nif c1 in file.note:\n    c2 = file(note=c1)\n    return c2.id\nelse:\n"


PROBES: tuple[Probe, ...] = (
    Probe(
        "A policy's refusal names a call by the arguments that lead on",
        _led_out,
        case="arm",
        then=[],
        now=["from posed, arm(action='release') leads to free"],
        control="walk",
        alike=["from posed, rest leads to free"],
    ),
    Probe(
        "`critique` and `read_program` read a test of equality with a number below zero",
        _compared,
        case="-1",
        then="refused",
        now="if c1.n in (-1,):",
        control="1",
        alike="if c1.n in (1,):",
    ),
    Probe(
        "`plan` answers with no value a test for a tool's argument alone puts inside the goal",
        _answers_with_its_label,
        case="any text",
        then=True,
        now=False,
        control="a cup",
        alike=False,
    ),
    Probe(
        "A proxy's call declares the elicitation the agent's client can answer",
        _asked_through_a_proxy,
        case="asks",
        then="confirm did not answer: error -32021",
        now={"yes": True},
        control="asks no one",
        alike={"yes": True},
    ),
    Probe(
        "`run` and `arun` hold copies of the values they check",
        _returned,
        case="writes",
        then={"sent": [0.5, 5.5], "returned": "blocked", "the caller's": 60.5},
        now={"sent": [0.5, 0.5], "returned": "clear", "the caller's": 0.5},
        control="reads",
        alike={"sent": [0.5, 0.5], "returned": "clear", "the caller's": 0.5},
    ),
    Probe(
        "`plan` takes a policy's guard every result of the tool meets, and leaves one none meets",
        _planned,
        case="every answer",
        then="none",
        now="c1 = ask()\nc2 = act()\nreturn c2.done",
        control="some answers",
        alike="none",
    ),
    Probe(
        "`plan` goes on from the side a policy's guard on a result fails on",
        _planned,
        case="refused",
        then="none",
        now=(
            "c1 = ask()\nif c1.answer in ('no',):\n    stop(c1.answer)\nelse:\n"
            "    c2 = act()\n    return c2.done"
        ),
        control="allowed",
        alike=(
            "c1 = ask()\nif c1.answer in ('yes',):\n    c2 = act()\n    return c2.done\n"
            "else:\n    stop(c1.answer)"
        ),
    ),
    Probe(
        "`plan` has no stop for a value no tool takes where valgebra decides that there is none",
        _planned_for_any_note,
        case="untyped",
        then=_FILING + "    if c1 in name.note:\n        c2 = name(note=c1)\n        return c2.id\n"
        "    else:\n        stop(c1)",
        now=_FILING + "    c2 = name(note=c1)\n    return c2.id",
        control="typed",
        alike=_FILING + "    c2 = name(note=c1)\n    return c2.id",
    ),
    Probe(
        "`critique` and `read_program` refuse a test of an argument written as a subscript",
        _tested,
        case='send["from"]',
        then='read as send["from"]',
        now="refused",
        control="send.to",
        alike="refused",
    ),
    Probe(
        "`check` notes a number with no bound on a side where the argument names it by a `$ref`",
        _open_sides,
        case="behind a reference",
        then=[],
        now=["walk.speed has no lower bound", "walk.speed has no upper bound"],
        control="in place",
        alike=["walk.speed has no lower bound"],
    ),
    Probe(
        "`check` notes a keyword the schema's draft ignores where it stands",
        _capped,
        case="http://json-schema.org/draft-07/schema#",
        then=[],
        now=["`maximum` at /properties/speed asserts nothing: its draft ignores it there"],
        control="https://json-schema.org/draft/2020-12/schema",
        alike=[],
    ),
    Probe(
        "`check` notes an argument that takes every string though its schema types it by a",
        _addressed,
        case={"anyOf": [{"$ref": "#/$defs/Email"}, {"type": "null"}]},
        then=[],
        now=["mail.to takes every string: its `format` is read as an annotation"],
        control={"type": "string", "format": "email"},
        alike=["mail.to takes every string: its `format` is read as an annotation"],
    ),
    Probe(
        "`check` notes a misspelled keyword in each schema a library writes",
        _guarded,
        case="guard",
        then=[],
        now=["policy walking: its `enun` at /transitions/0/result/properties/status"],
        control="schema",
        alike=["tool look: the output schema's `enun` at /properties/status"],
    ),
    Probe(
        "A tool whose schema holds a resource of an older draft is read",
        _embedded,
        case="http://json-schema.org/draft-07/schema#",
        then="raises Unsupported",
        now="[1, 2] True, ['a'] False",
        control="https://json-schema.org/draft/2020-12/schema",
        alike="[1, 2] True, ['a'] False",
    ),
    Probe(
        "`plan` reads a goal that lists its values in an older draft",
        _planned_for,
        case={"$schema": "http://json-schema.org/draft-07/schema#", "const": "spoken"},
        then="raises Unsupported",
        now="c1 = say()\nreturn c1.said",
        control={"const": "spoken"},
        alike="c1 = say()\nreturn c1.said",
    ),
    Probe(
        "A policy's transition reading a result is not taken by a call the earlier ones take",
        _asked_again,
        case=["a", "b"],
        then=["done"],
        now=[],
        control=["a", "b", "c"],
        alike=["done"],
    ),
)
