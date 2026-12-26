from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from open_sets import SPARSE, UNMET

from valgebra_planning import vacuity
from valgebra_planning._valgebra import compile_schema
from valgebra_planning.contracts import Contract, read_contract, read_postcondition, read_task
from valgebra_planning.flows import read_flow
from valgebra_planning.library import Library, read_library
from valgebra_planning.policy import read_policy
from valgebra_planning.vacuity import Finding, vacuities

PARCELS = Path(__file__).parent.parent / "examples" / "parcels"


def _planted(tmp_path: Path, name: str, change: Any) -> Path:
    """Copy the parcel library and apply ``change`` to the JSON of one of its files."""
    library = tmp_path / "parcels"
    shutil.copytree(PARCELS, library)
    path = library / name
    path.write_text(
        json.dumps(change(json.loads(path.read_text(encoding="utf-8")))), encoding="utf-8"
    )
    return library


def _found(library: Path) -> set[tuple[str, str, str]]:
    return {(f.where, f.finding, f.certainty) for f in vacuities(read_library(library))}


def test_the_parcel_library_holds_no_vacuous_specification() -> None:
    assert _found(PARCELS) == set()


def test_an_empty_goal_and_a_universal_goal_are_found(tmp_path: Path) -> None:
    def goals(tasks: Any) -> Any:
        inputs = tasks["tasks"][0]["inputs"]
        tasks["tasks"] += [
            {"name": "never", "inputs": inputs, "goal": {"not": {}}},
            {"name": "always", "inputs": inputs, "goal": {}},
        ]
        return tasks

    assert _found(_planted(tmp_path, "tasks.json", goals)) == {
        ("task never", "no value meets the goal", "proven"),
        ("task always", "every JSON value meets the goal", "proven"),
    }


def test_a_guard_no_record_meets_leaves_the_policy_unbreakable(tmp_path: Path) -> None:
    def dead(policies: Any) -> Any:
        for transition in policies["policies"][0]["transitions"]:
            if transition["to"] == "violated":
                transition["arguments"] = {
                    "properties": {"state": {"const": "lost"}},
                    "required": ["state"],
                }
        return policies

    found = _found(_planted(tmp_path, "policies.json", dead))
    assert (
        "policy freight approved first",
        "no transition that can fire reaches a bad or pending state",
        "proven",
    ) in found
    assert any(
        "meets its guard" in finding and certainty == "proven" for _, finding, certainty in found
    )


def test_an_unused_rule_is_found_and_one_naming_no_tool_is_refused(tmp_path: Path) -> None:
    # A rule no task is held to is a finding; a rule naming a tool the library lacks reads no
    # call at all, and the library is refused naming it, before any check runs.
    def unused(tool: str) -> Any:
        def extra(policies: Any) -> Any:
            rule = json.loads(json.dumps(policies["policies"][0]))
            rule["name"] = "unused"
            rule["transitions"][0]["tool"] = tool
            policies["policies"].append(rule)
            return policies

        return extra

    policies = json.loads((PARCELS / "policies.json").read_text(encoding="utf-8"))
    listed = policies["policies"][0]["transitions"][0]["tool"]
    found = _found(_planted(tmp_path / "a", "policies.json", unused(listed)))
    assert ("policy unused", "no task is held to it", "proven") in found
    with pytest.raises(ValueError, match="'no_such_tool', and no tool listed is it"):
        _found(_planted(tmp_path / "b", "policies.json", unused("no_such_tool")))


def test_an_endorsed_set_that_admits_nothing_or_everything_is_found(tmp_path: Path) -> None:
    def endorsed(value: Any) -> Any:
        def change(flows: Any) -> Any:
            flows["flows"][0]["endorsed"] = value
            return flows

        return change

    nothing = _found(_planted(tmp_path / "a", "flows.json", endorsed({"const": 42})))
    everything = _found(_planted(tmp_path / "b", "flows.json", endorsed({})))
    sink = "notify.email"
    assert (
        "flow notices go to verified addresses",
        f"the endorsed set meets nothing {sink} takes",
        "proven",
    ) in nothing
    assert (
        "flow notices go to verified addresses",
        f"the endorsed set holds everything {sink} takes",
        "proven",
    ) in everything


def test_a_guard_valgebra_cannot_part_is_undecided_and_the_policy_kept_live(
    tmp_path: Path,
) -> None:
    # Every multiple of 0.9 is one of 0.3, so no weight meets the guard, which valgebra leaves open
    # where a weight is any number.
    def bounded(policies: Any) -> Any:
        for transition in policies["policies"][0]["transitions"]:
            if transition["to"] == "violated":
                transition["arguments"] = {
                    "properties": {"weight_g": UNMET},
                    "required": ["weight_g"],
                }
        return policies

    folder = _planted(tmp_path, "policies.json", bounded)
    listed = json.loads((folder / "tools.json").read_text(encoding="utf-8"))
    for tool in listed["tools"]:
        if tool["name"] == "book_freight_return":
            tool["inputSchema"]["properties"]["weight_g"] = {"type": "number"}
    (folder / "tools.json").write_text(json.dumps(listed), encoding="utf-8")
    assert _found(folder) == {
        (
            "policy freight approved first, transition 1 (start -> violated)",
            "no argument record of book_freight_return meets its guard",
            "undecided",
        )
    }


def test_a_policy_holding_only_pending_states_is_live(tmp_path: Path) -> None:
    def owed(policies: Any) -> Any:
        policies["policies"][0]["pending"] = policies["policies"][0]["bad"]
        policies["policies"][0]["bad"] = []
        policies["policies"][0]["transitions"] += [
            {"from": "violated", "tool": "approve_freight", "to": "approved"}
        ]
        return policies

    assert _found(_planted(tmp_path, "policies.json", owed)) == set()


def test_a_result_the_closed_reading_empties_is_found(tmp_path: Path) -> None:
    unnamed = {
        "name": "lookup",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "outputSchema": {"type": "object", "required": ["id"]},
    }
    (tmp_path / "tools.json").write_text(json.dumps({"tools": [unnamed]}), encoding="utf-8")
    assert _found(tmp_path) == set()
    (tmp_path / "tools.json").write_text(
        json.dumps({"tools": [unnamed], "closedResults": True}), encoding="utf-8"
    )
    said = "no result is returned read closed, though its output schema admits one"
    assert _found(tmp_path) == {("tool lookup", said, "proven")}


def test_the_parcel_library_read_closed_holds_no_vacuous_specification(tmp_path: Path) -> None:
    library = _planted(tmp_path, "tools.json", lambda tools: {**tools, "closedResults": True})
    assert all(c.declared is not None for c in read_library(library).tools.values())
    assert _found(library) == set()


def _first(transition: dict[str, Any]) -> Any:
    """Put ``transition`` first among the parcel policy's transitions."""

    def change(policies: Any) -> Any:
        policies["policies"][0]["transitions"].insert(0, transition)
        return policies

    return change


def test_a_transition_the_ones_before_it_take_every_record_of_never_fires(tmp_path: Path) -> None:
    every = {"from": "start", "tool": "book_freight_return", "to": "booked"}
    found = _found(_planted(tmp_path, "policies.json", _first(every)))
    assert any(
        where.endswith("(start -> violated)")
        and finding == "the transitions before it from start take every argument record it reads"
        and certainty == "proven"
        for where, finding, certainty in found
    )
    heavy = {**every, "arguments": {"properties": {"weight_g": {"minimum": 30000}}}}
    narrower = _found(_planted(tmp_path / "narrower", "policies.json", _first(heavy)))
    assert not any("take every" in finding for _, finding, _ in narrower)


def test_a_flow_source_names_a_tool_or_a_task_input_at_load(tmp_path: Path) -> None:
    # A source is a tool's name or a task input's; one naming neither reads no value.
    def sourced(source: str) -> Any:
        def change(flows: Any) -> Any:
            flows["flows"][0]["sources"] = [source]
            return flows

        return change

    read_library(_planted(tmp_path / "a", "flows.json", sourced("tracking")))
    with pytest.raises(ValueError, match="'trackin' names no tool listed and no task's input"):
        read_library(_planted(tmp_path / "b", "flows.json", sourced("trackin")))


def test_two_policies_of_one_name_are_refused_at_load(tmp_path: Path) -> None:
    # A task names its policies by name, so two of one name held it to the last alone.
    def twice(policies: Any) -> Any:
        policies["policies"].append(json.loads(json.dumps(policies["policies"][0])))
        return policies

    name = json.loads((PARCELS / "policies.json").read_text(encoding="utf-8"))["policies"][0]
    with pytest.raises(ValueError, match=f"two policies are named {name['name']!r}"):
        read_library(_planted(tmp_path, "policies.json", twice))


@pytest.mark.parametrize(("to", "found"), [("violated", False), ("idle", True)])
def test_a_state_a_lapse_reaches_is_reached(tmp_path: Path, to: str, *, found: bool) -> None:
    # Only the lapse reaches the bad state: the policy holds something where it does. Where it
    # does not, a transition no record of its tool meets is the one into it, as the reader reads
    # a policy only where some transition reaches each state it names.
    def lapsing(policies: Any) -> Any:
        policies["policies"].append(
            {
                "name": "answered in time",
                "initial": "start",
                "bad": ["violated"],
                "transitions": [
                    {"from": "start", "tool": "approve_freight", "to": "approved"},
                    {"from": "start", "tool": "approve_freight", "arguments": False}
                    | {"to": "violated"},
                    {"from": "approved", "after_s": 60, "to": to},
                ],
            }
        )
        return policies

    empty = (
        "policy answered in time",
        "no transition that can fire reaches a bad or pending state",
        "proven",
    )
    assert (empty in _found(_planted(tmp_path, "policies.json", lapsing))) == found


def _written(directory: Path, **files: object) -> Path:
    """Write each file of a library, ``tools`` as ``tools.json`` and so on, as its JSON."""
    for name, document in files.items():
        (directory / f"{name}.json").write_text(json.dumps(document), encoding="utf-8")
    return directory


def test_a_tool_with_no_output_schema_is_read_for_its_arguments_alone(tmp_path: Path) -> None:
    # A tool declaring no output returns no set to find empty; its arguments are still read,
    # and so is the tool after it.
    never = {"type": "object", "properties": {"n": {"not": {}}}, "required": ["n"]}
    tools = [
        {"name": "ping", "inputSchema": never},
        {"name": "look", "inputSchema": {"type": "object"}, "outputSchema": {"not": {}}},
    ]
    assert _found(_written(tmp_path, tools={"tools": tools})) == {
        ("tool ping", "no argument record is accepted", "proven"),
        ("tool look", "no result is returned", "proven"),
    }


def test_a_tool_whose_root_no_object_meets_lists_no_argument_and_its_record_is_found(
    tmp_path: Path,
) -> None:
    # Each branch of the `allOf` holds of every record, and no object meets both: the companion
    # lists no key, and the record of no argument a call would send is found refused.
    empty = {
        "type": "object",
        "allOf": [
            {"properties": {"a": {"type": "string"}}, "additionalProperties": False},
            {"properties": {"b": {"type": "integer"}}, "required": ["b"]},
        ],
    }
    assert read_contract({"name": "t", "inputSchema": empty}).arguments == ()
    tools = [{"name": "t", "inputSchema": empty}]
    assert _found(_written(tmp_path, tools={"tools": tools})) == {
        ("tool t", "no argument record is accepted", "proven")
    }


def test_a_goal_in_an_older_draft_no_value_meets_is_found(tmp_path: Path) -> None:
    # A goal is read upgraded, as a tool's schemas are: a tuple of draft 7 is drawn from as one.
    draft = "http://json-schema.org/draft-07/schema#"
    pairs = {"$schema": draft, "type": "array", "items": [{"type": "integer"}]}
    tasks = [
        {"name": "never", "inputs": {}, "goal": {"$schema": draft, "not": {}}},
        {"name": "pairs", "inputs": {}, "goal": pairs},
    ]
    library = _written(tmp_path, tools={"tools": []}, tasks={"tasks": tasks})
    assert _found(library) == {("task never", "no value meets the goal", "proven")}


def test_a_sink_the_sampler_cannot_draw_from_is_asked_of_valgebra_alone() -> None:
    """An argument's schema that one object holds in two resources is read in the document alone.

    Drawn from by itself, its reference has no one base to be resolved against, so no value is
    drawn, and whether the endorsed set meets the sink is valgebra's to say.
    """
    shared = {"$ref": "#/$defs/to"}
    one, two = (
        {
            "$id": f"https://example.com/{name}",
            "$defs": {"to": {"type": kind}},
            "type": "object",
            "properties": {"to": shared},
            "required": ["to"],
        }
        for name, kind in (("one", "string"), ("two", "integer"))
    )
    root = {"$id": "https://example.com/root", "type": "object", "allOf": [one]}
    send = read_contract({"name": "send", "inputSchema": root | {"$defs": {"two": two}}})
    [to] = send.arguments
    assert to.values.is_valid("ada")
    assert vacuity._drawn(to.schema, to.root) == []
    rule = {"name": "f", "sources": ["send"], "sink": {"tool": "send", "argument": "to"}}
    for kind, said in (("string", "holds everything"), ("integer", "meets nothing")):
        flow = read_flow(rule | {"endorsed": {"type": kind}})
        found = vacuities(Library({"send": send}, (), flows={"f": flow}))
        assert Finding("flow f", f"the endorsed set {said} send.to takes", "proven") in found


def test_a_transition_on_a_result_the_ones_before_it_take_never_fires(tmp_path: Path) -> None:
    # Taken when the result arrives, a transition reads the results the earlier ones on the
    # result leave, of those whose guard on the call holds of every record it reads.
    def reading(guard: dict[str, Any]) -> Any:
        def change(policies: Any) -> Any:
            policies["policies"][0]["transitions"][:0] = [
                {
                    "from": "start",
                    "tool": "approve_freight",
                    "arguments": guard,
                    "result": {"type": "object"},
                    "to": "approved",
                },
                {
                    "from": "start",
                    "tool": "approve_freight",
                    "result": {"required": ["approval_id"]},
                    "to": "violated",
                },
            ]
            return policies

        return change

    shadowed = (
        "policy freight approved first, transition 1 (start -> violated)",
        "the transitions before it from start take every result it reads",
        "proven",
    )
    assert shadowed in _found(_planted(tmp_path / "every", "policies.json", reading({})))
    narrower = {"properties": {"parcel_id": {"pattern": "^pcl_1"}}}
    found = _found(_planted(tmp_path / "narrower", "policies.json", reading(narrower)))
    assert not any("take every" in finding for _, finding, _ in found)


def test_a_transition_on_a_hint_no_tool_sets_never_fires(tmp_path: Path) -> None:
    # MCP names `openWorldHint`, so the policy is read, and every tool here sets it false: the
    # transition on it never fires, and the one on a hint a tool sets reaches the bad state.
    world = {"openWorldHint": False}
    tools = [
        {"name": "look", "inputSchema": {"type": "object"}, "annotations": {"readOnlyHint": True}},
        {"name": "move", "inputSchema": {"type": "object"}, "annotations": world},
    ]
    tools[0]["annotations"] |= world
    policy = {
        "name": "motions",
        "initial": "start",
        "bad": ["violated"],
        "transitions": [
            {"from": "start", "hint": "destructiveHint", "to": "violated"},
            {"from": "start", "hint": "openWorldHint", "to": "violated"},
        ],
    }
    task = {"name": "t", "inputs": {}, "goal": {"type": "string"}, "policies": ["motions"]}
    library = _written(
        tmp_path,
        tools={"tools": tools},
        tasks={"tasks": [task]},
        policies={"policies": [policy]},
    )
    assert _found(library) == {
        (
            "policy motions, transition 1 (start -> violated)",
            "reads openWorldHint, which no tool sets",
            "proven",
        )
    }


def test_a_flow_no_task_is_held_to_is_found(tmp_path: Path) -> None:
    def unused(flows: Any) -> Any:
        flows["flows"].append({**flows["flows"][0], "name": "unused"})
        return flows

    assert _found(_planted(tmp_path, "flows.json", unused)) == {
        ("flow unused", "no task is held to it", "proven")
    }


@pytest.mark.parametrize(
    "sink",
    [{"tool": "notify", "argument": "address"}, {"tool": "mail", "argument": "email"}],
    ids=["no-argument", "no-tool"],
)
def test_a_flow_whose_sink_is_no_tool_s_argument_guards_nothing(sink: dict[str, str]) -> None:
    # The loader refuses such a rule; a library built otherwise is read as it stands, and a
    # rule whose sink takes no value lets nothing through.
    flow = read_flow({"name": "unread", "sources": ["find_parcel"], "sink": sink})
    library = replace(read_library(PARCELS), flows={flow.name: flow})
    assert {(f.where, f.finding, f.certainty) for f in vacuities(library)} == {
        ("flow unread", "no task is held to it", "proven"),
        ("flow unread", f"sink {sink['tool']}.{sink['argument']} is no tool's argument", "proven"),
    }


def test_a_rule_naming_what_no_library_holds_is_found_where_no_reader_refused_it() -> None:
    """A library built past `read_library`, which refuses either, holds a flow whose source and
    a policy whose transition name nothing it lists: each is a finding, proven, by its place."""
    library = read_library(PARCELS)
    loose = read_flow(
        {"name": "loose", "sources": ["nope"], "sink": {"tool": "notify", "argument": "email"}}
    )
    naming = read_policy(
        {
            "name": "naming",
            "initial": "s",
            "bad": ["b"],
            "transitions": [{"from": "s", "tool": "nothere", "to": "b"}],
        }
    )
    first = library.problems[0]
    built = replace(
        library,
        problems=(
            replace(first, flows=(*first.flows, loose), policies=(*first.policies, naming)),
            *library.problems[1:],
        ),
        flows={**library.flows, loose.name: loose},
        policies={**library.policies, naming.name: naming},
    )
    found = {(f.where, f.finding, f.certainty) for f in vacuities(built)}
    assert ("policy naming, transition 0 (s -> b)", "names nothere, no tool", "proven") in found
    assert ("flow loose", "source nope names no tool and no task input", "proven") in found


_TENTHS = {"type": "number", "multipleOf": 0.3}
_NINTHS = {"type": "number", "multipleOf": 0.9}


@pytest.mark.parametrize(
    ("subject", "target", "candidates", "certainty"),
    [
        ({"type": "integer"}, {"type": "number"}, [1], "proven"),
        (_NINTHS, _TENTHS, [], "undecided"),
        (_TENTHS, _NINTHS, [0.3], None),
        ({"type": "integer"}, {"type": "string"}, [], None),
    ],
    ids=["proven", "undecided", "parted-by-a-candidate", "parted-by-valgebra"],
)
def test_a_set_lies_in_another_as_surely_as_valgebra_says_unless_a_candidate_parts_them(
    subject: dict[str, Any], target: dict[str, Any], candidates: list[Any], certainty: str | None
) -> None:
    """A candidate in the first set and outside the second parts them, whatever valgebra
    leaves open; otherwise the inclusion is valgebra's answer."""
    found = vacuity._below(compile_schema(subject), compile_schema(target), candidates)
    assert found == certainty


def test_a_tool_s_sets_are_found_empty_only_where_no_draw_lies_in_them() -> None:
    """valgebra leaves the emptiness of both sets open; `a`'s draws show its record and its
    result held, and `b`'s, every multiple of 0.9 being one of 0.3, are none, so `b`'s are
    named undecided and `a`'s not at all."""

    def record(field: dict[str, Any]) -> dict[str, Any]:
        return {"type": "object", "properties": {"n": field}, "required": ["n"]}

    held = record(SPARSE)
    empty = record(UNMET)
    tools = {
        "a": read_contract({"name": "a", "inputSchema": held, "outputSchema": held}),
        "b": read_contract({"name": "b", "inputSchema": empty, "outputSchema": empty}),
    }
    assert [(f.where, f.finding, f.certainty) for f in vacuity._tools(tools)] == [
        ("tool b", "no argument record is accepted", "undecided"),
        ("tool b", "no result is returned", "undecided"),
    ]


def _guarded(name: str, members: list[int], *, closed: bool = True, **hints: bool) -> Contract:
    """Return a tool taking an `x` among ``members``, returning a flag where ``closed``."""
    spec: dict[str, Any] = {
        "name": name,
        "inputSchema": {
            "type": "object",
            "properties": {"x": {"enum": members}},
            "required": ["x"],
        },
    }
    if closed:
        spec["outputSchema"] = {
            "type": "object",
            "properties": {"ok": {"type": "boolean"}},
            "required": ["ok"],
        }
    if hints:
        spec["annotations"] = hints
    return read_contract(spec)


def _ordered(*transitions: dict[str, Any]) -> Any:
    steps = [{"from": "s", "to": "b", **t} for t in transitions]
    return read_policy({"name": "p", "initial": "s", "bad": ["b"], "transitions": steps})


def _on(members: list[int]) -> dict[str, Any]:
    return {"tool": "t", "arguments": {"properties": {"x": {"enum": members}}}}


_YES = {"tool": "t", "result": {"properties": {"ok": {"const": True}}}}


@pytest.mark.parametrize(
    ("policy", "contract"),
    [
        (_ordered(_on([1]), _on([1])), _guarded("t", [1, 2])),
        (_ordered(_on([1]), _on([1, 5])), _guarded("t", [1])),
        (_ordered(_YES, _YES), _guarded("t", [1])),
        (_ordered(_YES, _YES), _guarded("t", [1], closed=False)),
        (
            _ordered({"hint": "destructiveHint"}, {"tool": "t"}),
            _guarded("t", [1], destructiveHint=True),
        ),
    ],
    ids=[
        "the-guard-it-shares",
        "past-what-the-tool-accepts",
        "a-result",
        "an-open-result",
        "a-hint",
    ],
)
def test_a_transition_the_ones_before_it_leave_nothing_of_never_fires(
    policy: Any, contract: Contract
) -> None:
    """Of the records the tool accepts and its guard reads, or the results it reads, the
    transitions before it, by name or by hint, leave none."""
    assert vacuity._shadowed(policy, 1, contract) == "proven"


@pytest.mark.parametrize("declared", [True, False], ids=["declared-results", "no-output-schema"])
def test_a_postcondition_meeting_what_its_calls_return_holds_no_vacuity(*, declared: bool) -> None:
    """Its `when` meets a result the walk may return and its `shows` one the pose may, read in
    the output schemas the tools declare, or among every JSON value where they declare none:
    each takes objects alone, so the null valgebra reads in place of a schema meets neither."""
    place = {"type": "string", "pattern": "^obj_[0-9]+$"}

    def tool(name: str, result: dict[str, Any]) -> Contract:
        spec: dict[str, Any] = {
            "name": name,
            "inputSchema": {
                "type": "object",
                "properties": {"object_id": place},
                "required": ["object_id"],
            },
        }
        if declared:
            spec["outputSchema"] = {"type": "object", "properties": result, "required": [*result]}
        return read_contract(spec)

    tools = {
        "walk_to": tool("walk_to", {"arrived": {"type": "boolean"}}),
        "estimate_pose": tool("estimate_pose", {"distance": {"type": "number"}}),
    }
    post = read_postcondition(
        {
            "after": "walk_to",
            "when": {
                "type": "object",
                "properties": {"arrived": {"const": True}},
                "required": ["arrived"],
            },
            "read": "estimate_pose",
            "with": {"object_id": "object_id"},
            "shows": {
                "type": "object",
                "properties": {"distance": {"minimum": 0}},
                "required": ["distance"],
            },
        },
        tools,
    )
    assert vacuity._postcondition(post, tools) == []


#: A grasp needs a yes, and what is held is let go before a run ends.
_HOLDING = [
    {"from": "start", "tool": "grasp", "to": "bad"},
    {"from": "start", "tool": "confirm", "result": {"const": "yes"}, "to": "asked"},
    {"from": "asked", "tool": "grasp", "to": "held"},
    {"from": "held", "tool": "release", "to": "start"},
]


@pytest.mark.parametrize(
    ("at", "planted", "found"),
    [
        (0, {}, []),
        (
            1,
            {"result": {"const": "yess"}},
            [
                ("transition 1 (start -> asked)", "no result of confirm meets its guard on it"),
                (
                    "transition 2 (asked -> held)",
                    "starts from asked, which no transition that can fire reaches",
                ),
                (
                    "transition 3 (held -> start)",
                    "starts from held, which no transition that can fire reaches",
                ),
                (
                    "lapse (held -> dropped)",
                    "starts from held, which no transition that can fire reaches",
                ),
            ],
        ),
        (
            3,
            {"from": "bad"},
            [
                (
                    "transition 3 (bad -> start)",
                    "starts from bad, a bad state, which is never left",
                ),
                ("", "nothing leads from dropped, pending, to a state a run may end in"),
                ("", "nothing leads from held, pending, to a state a run may end in"),
            ],
        ),
    ],
    ids=["as-written", "a-result-never-returned", "a-state-never-left"],
)
def test_a_state_mistyped_in_a_policy_is_found(
    at: int, planted: dict[str, Any], found: list[tuple[str, str]]
) -> None:
    """One word mistyped leaves a transition that never fires, and with it each past it and each
    state a run could have ended past; the policy as written holds no such one."""
    nothing = {"type": "object", "properties": {}}
    tools = {
        name: read_contract({"name": name, "inputSchema": nothing, "outputSchema": output})
        for name, output in (("confirm", {"enum": ["yes", "no"]}), ("grasp", {}), ("release", {}))
    }
    transitions: list[dict[str, Any]] = [dict(one) for one in _HOLDING]
    transitions[at] |= planted
    dropped = [
        {"from": "held", "after_s": 600, "to": "dropped"},
        {"from": "dropped", "tool": "confirm", "to": "dropped"},
        *([] if planted.get("from") == "bad" else [_HOLDING[3] | {"from": "dropped"}]),
    ]
    policy = read_policy(
        {
            "name": "p",
            "initial": "start",
            "bad": ["bad"],
            "pending": ["held", "dropped"],
            "transitions": transitions + dropped,
        }
    )
    read = [(f.where.partition(", ")[2], f.finding) for f in vacuity._policy(policy, tools)]
    gone = {"transition 4 (dropped -> dropped)", "transition 5 (dropped -> start)"}
    assert [one for one in read if one[0] not in gone] == found
    assert {f.certainty for f in vacuity._policy(policy, tools)} <= {"proven"}


def test_a_state_s_name_mistyped_is_refused_as_the_policy_is_read() -> None:
    """`askd` for `asked` leaves the transition out of it, and `held` past it, reached by no
    path: the reader names both, the first beside the state it likely meant."""
    misspelled = [dict(one) for one in _HOLDING]
    misspelled[2] |= {"from": "askd"}
    with pytest.raises(ValueError, match="policy 'p'") as refused:
        read_policy({"name": "p", "initial": "start", "bad": [], "transitions": misspelled})
    assert str(refused.value) == (
        "policy 'p': no path of its transitions from 'start' reaches 'askd' ('asked'?), 'held'"
    )


def test_a_pending_state_is_read_where_it_is_reached_and_a_guard_once() -> None:
    """`owed` is reached and left by nothing, and `never`, past a state only a transition no
    record meets enters, is not read. A transition whose guard no record meets is named for it
    alone, its result unread."""
    schema = {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"]}
    yes = {"enum": ["yes"]}
    tools = {"t": read_contract({"name": "t", "inputSchema": schema, "outputSchema": yes})}
    text = {"properties": {"x": {"type": "string"}}, "required": ["x"]}

    def read(pending: list[str], *moves: dict[str, Any]) -> list[tuple[str, str]]:
        spec = {"name": "p", "initial": "s", "bad": [], "pending": pending}
        policy = read_policy(spec | {"transitions": [{"tool": "t"} | move for move in moves]})
        return [(f.where, f.finding) for f in vacuity._policy(policy, tools)]

    owed, past = {"from": "s", "to": "owed"}, {"from": "lost", "to": "never"}
    into = {"from": "s", "arguments": text, "to": "lost"}
    stuck = ("policy p", "nothing leads from owed, pending, to a state a run may end in")
    lost = "starts from lost, which no transition that can fire reaches"
    assert read(["owed"], owed) == [stuck]
    assert read(["owed", "never"], owed, into, past) == [
        ("policy p, transition 1 (s -> lost)", "no argument record of t meets its guard"),
        ("policy p, transition 2 (lost -> never)", lost),
        stuck,
    ]
    dead = {"from": "s", "arguments": text, "result": {"const": "no"}, "to": "owed"}
    assert read(["owed"], dead) == [
        ("policy p, transition 0 (s -> owed)", "no argument record of t meets its guard"),
        ("policy p", "no transition that can fire reaches a bad or pending state"),
    ]


def test_a_guard_on_a_result_is_met_as_surely_as_valgebra_says_unless_one_drawn_meets_it() -> None:
    """A result drawn from the output schema meets the guard, or valgebra is asked; a tool that
    declares no output schema returns anything, so a guard some value meets is met."""
    nothing = {"type": "object", "properties": {}}

    def told(output: dict[str, Any] | None, guard: Any) -> vacuity.Certainty | None:
        spec = {"name": "t", "inputSchema": nothing}
        contract = read_contract(spec if output is None else spec | {"outputSchema": output})
        moves = [{"from": "s", "tool": "t", "result": guard, "to": "a"}]
        read = read_policy({"name": "p", "initial": "s", "bad": [], "transitions": moves})
        return vacuity._unmet(read.transitions[0], contract)

    assert told({"enum": ["yes", "no"]}, {"const": "yes"}) is None
    assert told({"enum": ["yes", "no"]}, {"const": "maybe"}) == "proven"
    assert told(SPARSE, {"type": "number"}) is None
    assert told({"type": "number"}, SPARSE) is None
    # The draws read the definitions the schema's root holds.
    assert told({"$ref": "#/$defs/S", "$defs": {"S": SPARSE}}, {"type": "number"}) is None
    assert told(None, {"const": "maybe"}) is None
    assert told(None, SPARSE) == "undecided"
    assert told(None, False) == "proven"


def test_the_states_a_policy_reaches_follow_its_moves_and_never_leave_a_bad_one() -> None:
    """`bad` is reached first and left by no move, `a` and `c` after it, and `y` follows a
    move out of `x`, which only a move that cannot fire enters."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["bad"],
            "transitions": [
                {"from": "s", "tool": "t", "to": "a"},
                {"from": "s", "tool": "u", "to": "bad"},
                {"from": "bad", "tool": "t", "to": "z"},
                {"from": "a", "tool": "t", "to": "c"},
                {"from": "s", "tool": "v", "to": "x"},
                {"from": "x", "tool": "t", "to": "y"},
            ],
        }
    )
    firing = [move for move in policy.transitions if move.tool != "v"]
    assert vacuity._reached(policy, firing, "s") == {"s", "a", "bad", "c"}


def test_a_task_s_sets_are_found_empty_only_where_no_draw_lies_in_them() -> None:
    """valgebra leaves open whether a multiple of 0.3 that is none of 0.6 exists; a draw from
    the schema, read against its own definitions, shows one, so `t`'s goal and its input `h`
    are held, while no integer lies in `e`. valgebra leaves open too whether every value lies
    in `u`'s goal, which takes all but such multiples; the edge 1.5 is one, and parts them."""
    held = {"$defs": {"n": SPARSE}, "$ref": "#/$defs/n"}
    t = read_task("t", {"e": {"type": "integer", "minimum": 2, "maximum": 1}, "h": held}, held)
    u = read_task("u", {}, {"not": SPARSE})
    library = read_library(PARCELS)
    first = library.problems[0]
    built = replace(library, problems=(replace(first, task=t), replace(first, task=u)))
    found = [(f.where, f.finding, f.certainty) for f in vacuities(built)]
    assert [f for f in found if f[0].startswith("task ")] == [
        ("task t", "no value meets the input e", "proven")
    ]


def test_a_tool_s_findings_add_up_and_its_result_is_drawn_against_its_own_definitions() -> None:
    """`c` accepts no record and, read closed, returns none, and both are named; `d` returns a
    multiple of 0.3 that is none of 0.6, which valgebra leaves open and a draw from the schema,
    read against its own definitions, shows held."""
    none = {"type": "integer", "minimum": 2, "maximum": 1}
    c = read_contract(
        {
            "name": "c",
            "inputSchema": {"type": "object", "properties": {"x": none}, "required": ["x"]},
            "outputSchema": {"type": "object", "required": ["id"]},
        },
        closed_results=True,
    )
    d = read_contract(
        {
            "name": "d",
            "inputSchema": {"type": "object", "properties": {}, "required": []},
            "outputSchema": {
                "$defs": {"n": SPARSE},
                "type": "object",
                "properties": {"a": {"$ref": "#/$defs/n"}},
                "required": ["a"],
            },
        }
    )
    closed = "no result is returned read closed, though its output schema admits one"
    assert [(f.where, f.finding, f.certainty) for f in vacuity._tools({"c": c, "d": d})] == [
        ("tool c", "no argument record is accepted", "proven"),
        ("tool c", closed, "proven"),
    ]


def test_a_draw_the_asserted_closing_refuses_shows_the_output_schema_held() -> None:
    """Formats asserted, `e` is evaluated only by a branch no email of two characters meets, so
    read closed no result is returned; the draws, which read formats as annotations, carry an
    `e` the open schema admits beside a `k` valgebra cannot show held, and name the closing."""
    short = {"type": "string", "format": "email", "maxLength": 2}
    output = {
        "type": "object",
        "properties": {"k": SPARSE},
        "anyOf": [{"properties": {"e": short}}, {"required": ["k"]}],
        "required": ["e", "k"],
    }
    spec = {
        "name": "c",
        "inputSchema": {"type": "object", "properties": {}, "required": []},
        "outputSchema": output,
    }
    c = read_contract(spec, closed_results=True, assert_format=True)
    closed = "no result is returned read closed, though its output schema admits one"
    found = [(f.where, f.finding, f.certainty) for f in vacuity._tools({"c": c})]
    assert found == [("tool c", closed, "undecided")]


def test_each_transition_of_a_policy_is_read_past_those_it_cannot_read() -> None:
    """A hint no tool sets and a tool the library lacks are named, and the walk goes on: a guard
    no record of `t` meets is named dead alone, being no transition another takes every record
    of, and one valgebra leaves open is held by a record drawn from `v`'s input schema, and
    named as one every record of `v` meets, a number for a field that holds only numbers."""

    def taking(name: str, x: dict[str, Any]) -> Contract:
        schema = {"type": "object", "properties": {"x": x}, "required": ["x"]}
        return read_contract({"name": name, "inputSchema": schema})

    def on(x: dict[str, Any]) -> dict[str, Any]:
        return {"properties": {"x": x}, "required": ["x"]}

    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["b"],
            "transitions": [
                {"from": "s", "hint": "readOnlyHint", "to": "a"},
                {"from": "s", "tool": "nope", "to": "a"},
                {"from": "s", "tool": "t", "arguments": on({"maximum": 5}), "to": "a"},
                {"from": "s", "tool": "t", "arguments": on({"type": "string"}), "to": "b"},
                {"from": "a", "tool": "v", "arguments": on({"type": "number"}), "to": "b"},
            ],
        }
    )
    tools = {"t": taking("t", {"type": "integer"}), "v": taking("v", SPARSE)}
    assert [(f.where, f.finding, f.certainty) for f in vacuity._policy(policy, tools)] == [
        ("policy p, transition 0 (s -> a)", "reads readOnlyHint, which no tool sets", "proven"),
        ("policy p, transition 1 (s -> a)", "names nope, no tool", "proven"),
        ("policy p, transition 3 (s -> b)", "no argument record of t meets its guard", "proven"),
        ("policy p, transition 4 (a -> b)", "every argument record of v meets its guard", "proven"),
    ]


def test_an_endorsed_set_is_parted_from_a_sink_by_draws_against_its_root() -> None:
    """valgebra leaves open whether a multiple of 0.3 that is none of 0.6 lies at or below
    -600, and whether every one does; draws from the sink, read against the input schema's
    definitions, show both parted, so the source no tool names is the flow's one finding."""
    inputs = {
        "type": "object",
        "$defs": {"n": SPARSE},
        "properties": {"to": {"$ref": "#/$defs/n"}},
        "required": ["to"],
    }
    send = read_contract({"name": "send", "inputSchema": inputs})
    flow = read_flow(
        {
            "name": "f",
            "sources": ["ghost"],
            "sink": {"tool": "send", "argument": "to"},
            "endorsed": {"type": "number", "maximum": -600},
        }
    )
    assert [
        (f.where, f.finding, f.certainty) for f in vacuity._flow(flow, {"send": send}, set())
    ] == [("flow f", "source ghost names no tool and no task input", "proven")]


def test_a_transition_is_shadowed_only_by_what_those_before_it_take_of_what_it_reads() -> None:
    """From `s`, a call with `x` at most 3 is one at most 5, whose every object result the first
    transition takes, though `t`'s records are not all such calls. From `c` and `d` a result
    with no `k` is left, of a tool returning flags or of one returning anything. From `e`, a
    multiple of 0.3 and none of 0.6 above -600 exists, which a draw from `v` shows. A guard of
    any object on `t`'s results, objects all, and of any number on `v`'s, is one every value
    meets; `u`, declaring no result, has none every result meets."""

    def taking(name: str, x: dict[str, Any], output: dict[str, Any] | None = None) -> Contract:
        spec: dict[str, Any] = {
            "name": name,
            "inputSchema": {"type": "object", "properties": {"x": x}, "required": ["x"]},
        }
        if output is not None:
            spec["outputSchema"] = output
        return read_contract(spec)

    flag = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}
    tools = {
        "t": taking("t", {"type": "integer"}, flag),
        "u": taking("u", {"type": "integer"}),
        "v": taking("v", SPARSE),
    }
    keyed, record = {"type": "object", "required": ["k"]}, {"type": "object"}
    at_most = {"properties": {"x": {"maximum": 5}}, "required": ["x"]}
    granted = {"type": "object", "properties": {"ok": {"const": True}}}
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["b"],
            "transitions": [
                {"from": "s", "tool": "t", "arguments": at_most, "result": record, "to": "a"},
                {
                    "from": "s",
                    "tool": "t",
                    "arguments": {"properties": {"x": {"maximum": 3}}},
                    "result": granted,
                    "to": "b",
                },
                {"from": "c", "tool": "t", "result": keyed, "to": "a"},
                {"from": "c", "tool": "t", "result": record, "to": "b"},
                {"from": "d", "tool": "u", "result": keyed, "to": "a"},
                {"from": "d", "tool": "u", "result": record, "to": "b"},
                {
                    "from": "e",
                    "tool": "v",
                    "arguments": {"properties": {"x": {"maximum": -600}}, "required": ["x"]},
                    "to": "a",
                },
                {"from": "a", "tool": "t", "to": "c"},
                {"from": "a", "tool": "u", "to": "d"},
                {"from": "a", "tool": "v", "to": "e"},
                {
                    "from": "e",
                    "tool": "v",
                    "arguments": {"properties": {"x": {"type": "number"}}, "required": ["x"]},
                    "to": "b",
                },
            ],
        }
    )
    assert [(f.where, f.finding, f.certainty) for f in vacuity._policy(policy, tools)] == [
        ("policy p, transition 0 (s -> a)", "every result of t meets its guard on it", "proven"),
        (
            "policy p, transition 1 (s -> b)",
            "the transitions before it from s take every result it reads",
            "proven",
        ),
        ("policy p, transition 3 (c -> b)", "every result of t meets its guard on it", "proven"),
        (
            "policy p, transition 10 (e -> b)",
            "every argument record of v meets its guard",
            "proven",
        ),
    ]


def test_a_set_holding_null_alone_is_no_empty_one() -> None:
    """Neither call lists an output schema, so the walk may return null, the one value `when`
    takes: the postcondition covers that read, and is no vacuity."""
    taking = {
        "type": "object",
        "properties": {"object_id": {"type": "string"}},
        "required": ["object_id"],
    }
    tools = {n: read_contract({"name": n, "inputSchema": taking}) for n in ("walk_to", "pose")}
    post = read_postcondition(
        {
            "after": "walk_to",
            "when": {"type": "null"},
            "read": "pose",
            "with": {"object_id": "object_id"},
            "shows": {"type": "object"},
        },
        tools,
    )
    assert vacuity._postcondition(post, tools) == []


def test_a_guard_is_held_live_by_a_record_drawn_against_its_input_schema_s_definitions() -> None:
    """`x` is a multiple of 0.3 and none of 0.6, written as a definition the input schema holds,
    which valgebra leaves open: a record drawn from the schema shows the guard met, and
    valgebra proves every record meets it, a number for a field holding only numbers."""
    inputs = {
        "type": "object",
        "$defs": {"n": SPARSE},
        "properties": {"x": {"$ref": "#/$defs/n"}},
        "required": ["x"],
    }
    tools = {"v": read_contract({"name": "v", "inputSchema": inputs})}
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": ["b"],
            "transitions": [
                {
                    "from": "s",
                    "tool": "v",
                    "arguments": {"properties": {"x": {"type": "number"}}, "required": ["x"]},
                    "to": "b",
                }
            ],
        }
    )
    assert vacuity._policy(policy, tools) == [
        Finding(
            "policy p, transition 0 (s -> b)",
            "every argument record of v meets its guard",
            "proven",
        )
    ]


def test_a_sink_s_draws_follow_seed_zero_where_they_part_an_endorsed_set() -> None:
    """valgebra leaves open whether a multiple of 0.3 and none of 0.6 lies between -500 and
    -200; seed zero's draws from the sink hold -469.5, which shows the endorsed set met, and
    -805.5, which shows it does not hold every value."""
    inputs = {"type": "object", "properties": {"to": SPARSE}, "required": ["to"]}
    send = read_contract({"name": "send", "inputSchema": inputs})
    flow = read_flow(
        {
            "name": "f",
            "sources": ["send"],
            "sink": {"tool": "send", "argument": "to"},
            "endorsed": {"type": "number", "minimum": -500, "maximum": -200},
        }
    )
    assert vacuity._flow(flow, {"send": send}, set()) == []


def test_a_schema_s_draws_are_the_same_on_every_reading() -> None:
    """The values a finding rests on are drawn with a fixed seed: read three times, the draws
    from a schema of integer arrays are the same, so a finding is the same on every run."""
    schema = {"type": "array", "items": {"type": "integer"}}
    first = vacuity._drawn(schema, schema)
    assert first
    assert vacuity._drawn(schema, schema) == first
    assert vacuity._drawn(schema, schema) == first


_ASKED = {
    "type": "object",
    "properties": {"question": {"type": "string"}, "posture": {"enum": ["sit", "stand"]}},
    "required": ["question"],
}
_ANSWER = {
    "type": "object",
    "properties": {"status": {"enum": ["yes", "no"]}},
    "required": ["status"],
}
_STATU = {"properties": {"statu": {"const": "yes"}}}
_POSTUR = {"properties": {"postur": {"const": "sit"}}}


def _confirm(*, closed: bool = True, output: bool = True) -> Contract:
    """Return `confirm`, asked a question and a posture and answering yes or no."""
    shut = {"additionalProperties": False} if closed else {}
    spec: dict[str, Any] = {"name": "confirm", "inputSchema": {**_ASKED, **shut}}
    if output:
        spec["outputSchema"] = {**_ANSWER, **shut}
    return read_contract(spec)


def _on_confirm(transition: dict[str, Any], contract: Contract) -> list[str]:
    """Return what is found of the one transition of a policy, on a call to `confirm`."""
    policy = read_policy(
        {
            "name": "p",
            "initial": "s",
            "bad": [],
            "transitions": [{"from": "s", "tool": "confirm", "to": "a", **transition}],
        }
    )
    found = vacuity._policy(policy, {"confirm": contract})
    return [f.finding for f in found if f.where == "policy p, transition 0 (s -> a)"]


_NAMED_NOWHERE = "statu (status?) is in no `properties` of confirm's output schema"
_SPARSE_X = {
    "type": "object",
    "properties": {"x": SPARSE},
    "required": ["x"],
    "additionalProperties": False,
}
_ABOVE = {"properties": {"x": {"minimum": -600}}}
SPARSE_REFERENCED = {
    **_SPARSE_X,
    "$defs": {"X": SPARSE},
    "properties": {"x": {"$ref": "#/$defs/X"}},
}


@pytest.mark.parametrize(
    ("transition", "contract", "found"),
    [
        (
            {"result": _STATU},
            _confirm(),
            f"every result of confirm meets its guard on it; {_NAMED_NOWHERE}",
        ),
        (
            {"result": {"properties": {"status": {"enum": ["yes", "no"]}}}},
            _confirm(),
            "every result of confirm meets its guard on it",
        ),
        (
            {"result": {"properties": {"status": {"type": "string"}}}},
            _confirm(),
            "every result of confirm meets its guard on it",
        ),
        (
            {"arguments": _POSTUR},
            _confirm(),
            (
                "every argument record of confirm meets its guard; postur (posture?) is in no"
                " `properties` of confirm's input schema"
            ),
        ),
        (
            {"result": {**_STATU, "required": ["statu"]}},
            _confirm(),
            f"no result of confirm meets its guard on it; {_NAMED_NOWHERE}",
        ),
        (
            {"arguments": {"required": ["postur"]}},
            _confirm(),
            (
                "no argument record of confirm meets its guard; postur (posture?) is in no"
                " `properties` of confirm's input schema"
            ),
        ),
        (
            {"result": {"properties": {"statu": {"const": "yes"}, "zq": {"const": 1}}}},
            _confirm(),
            (
                "every result of confirm meets its guard on it; statu (status?), zq are in no"
                " `properties` of confirm's output schema"
            ),
        ),
        (
            {"result": _STATU},
            read_contract(
                {
                    "name": "confirm",
                    "inputSchema": {"type": "object"},
                    "outputSchema": {
                        "type": "object",
                        "properties": {"status": {"const": "yes"}, "stature": {"type": "integer"}},
                        "additionalProperties": False,
                    },
                }
            ),
            (
                "every result of confirm meets its guard on it; statu (status?) is in no"
                " `properties` of confirm's output schema"
            ),
        ),
        ({"arguments": False}, _confirm(), "no argument record of confirm meets its guard"),
        (
            {"arguments": {"not": SPARSE}},
            _confirm(),
            "every argument record of confirm meets its guard",
        ),
        (
            {"result": {"type": "object", "properties": {"statu": False}, "required": ["statu"]}},
            _confirm(output=False),
            "no result of confirm meets its guard on it",
        ),
    ],
    ids=[
        "a-misspelled-key",
        "both-answers",
        "any-string",
        "a-misspelled-argument",
        "a-misspelled-key-required",
        "a-misspelled-argument-required",
        "two-keys-one-near-none",
        "the-nearest-of-two-near-keys",
        "a-guard-of-false",
        "a-guard-on-numbers-alone",
        "no-output-schema-to-name-it-in",
    ],
)
def test_a_guard_every_value_of_its_tool_meets_or_none_names_the_keys_no_properties_lists(
    transition: dict[str, Any], contract: Contract, found: str
) -> None:
    """A guard on a closed record naming a key it does not, as `statu` for `status`, is met by
    every value or, required, by none; a guard listing every answer, or any string, restricts
    nothing. Each names the keys its schema's `properties` do not list, beside the nearest one
    they do, `status` before `stature`, and a tool declaring no result names none of a guard on
    it. A guard on numbers alone, which valgebra leaves open beside true and the edge value 1.5
    parts from it, is met by every record."""
    assert _on_confirm(transition, contract) == [found]


@pytest.mark.parametrize(
    ("transition", "contract"),
    [
        ({"result": {"properties": {"status": {"const": "yes"}}}}, _confirm()),
        ({"arguments": {"properties": {"posture": {"const": "sit"}}}}, _confirm()),
        ({"result": True}, _confirm()),
        ({"result": {}}, _confirm()),
        ({"result": _STATU}, _confirm(closed=False)),
        ({"arguments": _POSTUR}, _confirm(closed=False)),
        ({"result": _STATU}, _confirm(output=False)),
        (
            {"arguments": _ABOVE, "result": _ABOVE},
            read_contract({"name": "confirm", "inputSchema": _SPARSE_X, "outputSchema": _SPARSE_X}),
        ),
        (
            {"result": _ABOVE},
            read_contract(
                {"name": "confirm", "inputSchema": _SPARSE_X, "outputSchema": SPARSE_REFERENCED}
            ),
        ),
    ],
    ids=[
        "the-key-meant",
        "the-argument-meant",
        "a-result-guard-of-true",
        "a-result-guard-of-no-keyword",
        "an-open-result",
        "an-open-record",
        "no-output-schema",
        "a-guard-a-draw-parts",
        "a-guard-a-draw-through-a-reference-parts",
    ],
)
def test_a_guard_some_value_of_its_tool_fails_and_another_meets_is_not_found(
    transition: dict[str, Any], contract: Contract
) -> None:
    """A guard on `status` or `posture` parts the answers; one every JSON value meets is written
    to restrict nothing, as `"result": true` takes the transition when the result arrives; and
    an open record, or a result no schema declares, holds values with `statu` or `postur`. A
    multiple of 0.3 and none of 0.6 at or above -600, which valgebra leaves open, is held by a
    draw, and so is one below it, the draw resolving a reference under the schema's root."""
    assert _on_confirm(transition, contract) == []
