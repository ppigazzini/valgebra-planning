"""Each drawn task a program of at most two calls solves is planned, as an enumeration finds it.

A library holds one to three tools drawn over eight sets of leaves, their results records to three
levels or, in half the draws, a union of records: an `anyOf` of closed records, or `anyOf` or
`oneOf` of `required` lists beside the keys the root declares. The enumerator below reads the raw
schemas with a model of its own, writes every program of at most two calls toward the goal with
the key tests and member tests it needs, and keeps the first the critic proves link by link and
returns on some path. It shares no code with the search: what it shares with the planner is the
contracts' reading and the critic that judges, so a defect in those two answers both alike.

It draws no policy, flow rule, mined type, loop, array, nullable record or optional argument, and
writes no program the method's limits leave out: a key every branch of a union requires, and a
field below a key a branch alone names or a test of its members.
"""

from __future__ import annotations

import random
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, NamedTuple

import pytest

from valgebra_planning.contracts import Contract, Task, read_contract, read_task
from valgebra_planning.critic import critique
from valgebra_planning.planner import DEPTH, Plan, plan
from valgebra_planning.program import render

#: The leaves a value is drawn from.
LEAVES: tuple[dict[str, Any], ...] = (
    {"enum": ["a", "b"]},
    {"enum": ["b", "c"]},
    {"enum": ["a", "b", "c"]},
    {"type": "integer", "minimum": 0},
    {"type": "string", "pattern": "^r[0-9]+$"},
    {"type": "boolean"},
    {"enum": ["a"]},
    {"type": ["string", "null"], "pattern": "^r[0-9]+$"},
)
#: One value of each part the leaves cut the JSON values into, so inclusion and overlap of two
#: leaves are read exactly off which of these each holds.
WITNESSES: tuple[Any, ...] = ("a", "b", "c", "r1", 0, True, None)
#: The deepest bound a plan is searched at before the enumerator's program counts as missed.
BOUND = 10


def _holds(leaf: Mapping[str, Any], value: Any) -> bool:
    """Return whether ``value`` lies in ``leaf``; no record lies in one."""
    kind = leaf.get("type")
    if "enum" in leaf:
        return value in leaf["enum"]
    if kind == "integer":
        return type(value) is int
    if kind == "boolean":
        return type(value) is bool
    return value == "r1" or (value is None and isinstance(kind, list))


def _leaf(schema: Mapping[str, Any]) -> bool:
    return schema.get("type") != "object"


def _inside(schema: Mapping[str, Any], leaf: Mapping[str, Any]) -> bool:
    """Return whether every value of ``schema`` lies in ``leaf``."""
    return _leaf(schema) and all(_holds(leaf, one) for one in WITNESSES if _holds(schema, one))


def _meets(schema: Mapping[str, Any], leaf: Mapping[str, Any]) -> bool:
    """Return whether some value of ``schema`` lies in ``leaf``."""
    return _leaf(schema) and any(_holds(schema, one) and _holds(leaf, one) for one in WITNESSES)


def _record(fields: dict[str, Any], required: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": fields,
        "required": [*required],
        "additionalProperties": False,
    }


def _value(drawn: random.Random, depth: int) -> dict[str, Any]:
    """Return a leaf, or a record of one or two fields each required or not."""
    if not depth or drawn.random() < 0.45:
        return drawn.choice(LEAVES)
    keys = drawn.sample("xyz", drawn.randint(1, 2))
    return _record({key: _value(drawn, depth - 1) for key in keys}, _some(drawn, keys, 0.5))


def _some(drawn: random.Random, keys: Sequence[str], share: float) -> list[str]:
    return [key for key in keys if drawn.random() < share]


def _union(drawn: random.Random) -> dict[str, Any]:
    """Return a record of two or three keys whose branches each require some of them."""
    keys = "uvw"[: drawn.randint(2, 3)]
    fields: dict[str, Any] = {key: _value(drawn, 1) for key in keys}
    needs = [sorted(drawn.sample(keys, drawn.randint(1, 2))) for _ in range(drawn.randint(2, 3))]
    if drawn.random() < 0.5:
        keyword = drawn.choice(["anyOf", "anyOf", "oneOf"])
        return {**_record(fields, ()), keyword: [{"required": need} for need in needs]}
    return {
        "type": "object",
        "anyOf": [_record({key: fields[key] for key in need}, need) for need in needs],
    }


class _Drawn(NamedTuple):
    schemas: dict[str, dict[str, Any]]
    contracts: dict[str, Contract]
    inputs: dict[str, dict[str, Any]]
    goal: dict[str, Any]
    task: Task
    errors: bool


def _drawn(kind: str, index: int) -> _Drawn:
    drawn = random.Random(f"{kind}:{index}")
    schemas, contracts = {}, {}
    for name in ("f", "g", "h")[: drawn.randint(1, 3)]:
        takes = {key: drawn.choice(LEAVES) for key in drawn.sample("pq", drawn.randint(0, 2))}
        output = (
            _union(drawn)
            if kind == "unions"
            else _record({key: _value(drawn, 2) for key in "uv"}, _some(drawn, "uv", 0.5))
        )
        schema: dict[str, Any] = {
            "name": name,
            "inputSchema": _record(takes, _some(drawn, [*takes], 0.6)),
            "outputSchema": output,
        }
        if drawn.random() < 0.5:
            schema["annotations"] = {"readOnlyHint": True}
        contracts[name] = read_contract(schema, refuses=drawn.random() < 0.25)
        schemas[name] = schema
    inputs = {"i": drawn.choice(LEAVES)} if drawn.random() < 0.7 else {}
    goal = drawn.choice(LEAVES)
    task = read_task("t", inputs, goal)
    return _Drawn(schemas, contracts, inputs, goal, task, drawn.random() < 0.3)


class _Key(NamedTuple):
    schema: dict[str, Any]
    #: Whether every value of the record carries the key.
    carried: bool
    #: Whether the key's schema is read: below it, and for its members.
    read: bool


def _keys(schema: Mapping[str, Any]) -> dict[str, _Key]:
    """Return the keys of a record a program may read, each with what is known of it.

    A key every branch of a union requires is left out, and a key a branch alone names is read
    as a value nothing is known of but its set, as the method's limits say the planner reads them.
    """
    if _leaf(schema):
        return {}
    branches = schema.get("anyOf", schema.get("oneOf", []))
    if not branches:
        return {
            key: _Key(field, key in schema["required"], read=True)
            for key, field in schema["properties"].items()
        }
    every = set.intersection(*(set(branch["required"]) for branch in branches))
    if "properties" in schema:
        return {
            key: _Key(field, carried=False, read=True)
            for key, field in schema["properties"].items()
            if key not in every
        }
    return {
        key: _Key(field, carried=False, read=False)
        for branch in branches
        for key, field in branch["properties"].items()
        if key not in every
    }


class _Value(NamedTuple):
    """A value a program holds: its reference, its schema and the key tests reading it needs."""

    ref: str
    schema: dict[str, Any]
    tests: tuple[tuple[str, str], ...]
    read: bool = True


def _values(ref: str, schema: dict[str, Any]) -> Iterator[_Value]:
    """Yield a call's result and each field below it a program may read."""
    pending = [_Value(ref, schema, ())]
    while pending:
        value = pending.pop(0)
        yield value
        if value.read:
            pending += [
                _Value(
                    f"{value.ref}.{key}",
                    one.schema,
                    value.tests if one.carried else (*value.tests, (value.ref, key)),
                    one.read,
                )
                for key, one in _keys(value.schema).items()
            ]


class _Test(NamedTuple):
    condition: str
    otherwise: str


class _Call(NamedTuple):
    ref: str
    tool: str
    arguments: tuple[tuple[str, str], ...]
    stop: str | None


class _Return(NamedTuple):
    ref: str


_Step = _Test | _Call | _Return


def _written(steps: Sequence[_Step], contracts: Mapping[str, Contract], *, errors: bool) -> str:
    """Return the program of ``steps``, each test nesting the steps after it, written once."""
    lines: list[str] = []
    opened: list[_Test] = []
    for step in steps:
        pad = "    " * len(opened)
        if isinstance(step, _Test):
            if all(step.condition != one.condition for one in opened):
                lines.append(f"{pad}if {step.condition}:")
                opened.append(step)
        elif isinstance(step, _Call):
            lines += _called(step, contracts[step.tool], pad, errors=errors)
        else:
            lines.append(f"{pad}return {step.ref}")
    while opened:
        test = opened.pop()
        pad = "    " * len(opened)
        lines += [f"{pad}else:", f"{pad}    {test.otherwise}"]
    return "\n".join(lines) + "\n"


def _called(call: _Call, contract: Contract, pad: str, *, errors: bool) -> list[str]:
    """Return the lines of a call: bare, retried, or in a block stopping on what it was given."""
    made = f"{call.tool}({', '.join(f'{key}={ref}' for key, ref in call.arguments)})"
    if not errors and not contract.refuses:
        return [f"{pad}{call.ref} = {made}"]
    if contract.idempotent and not contract.refuses:
        return [f"{pad}{call.ref} = retry({made})"]
    if call.stop is None:
        return [f"{pad}{call.ref} = {made}"]
    return [
        f"{pad}try:",
        f"{pad}    {call.ref} = {made}",
        f"{pad}except ToolError:",
        f"{pad}    stop({call.stop})",
    ]


def _keyed(value: _Value, otherwise: str | None = None) -> list[_Test]:
    """Return the key tests reading ``value`` needs, the last one's other side ``otherwise``."""
    tests = [_Test(f'"{key}" in {ref}', f"stop({ref})") for ref, key in value.tests]
    if otherwise is not None and tests:
        tests[-1] = tests[-1]._replace(otherwise=otherwise)
    return tests


def _endings(value: _Value, held: Sequence[_Value], drawn: _Drawn) -> Iterator[Sequence[_Step]]:
    """Yield the ways a program ends returning ``value``: inside the goal, or tested into it."""
    goal = drawn.goal
    if _inside(value.schema, goal):
        # Where a union's record lacks the key, another of its fields may be shown inside the
        # goal: that program is strong where the one stopping there is not, so it comes first.
        record = value.ref.rpartition(".")[0]
        if value.tests and any(
            one.ref == record and ("anyOf" in one.schema or "oneOf" in one.schema) for one in held
        ):
            for other in held:
                if (
                    other.ref.rpartition(".")[0] == record
                    and other.ref != value.ref
                    and other.tests[:-1] == value.tests[:-1]
                    and _inside(other.schema, goal)
                ):
                    yield [*_keyed(value, f"return {other.ref}"), _Return(value.ref)]
        yield [*_keyed(value), _Return(value.ref)]
    elif (
        value.read
        and value.ref not in drawn.inputs
        and "enum" in value.schema
        and (members := [one for one in value.schema["enum"] if _holds(goal, one)])
    ):
        test = _Test(f"{value.ref} in ({', '.join(map(repr, members))},)", f"stop({value.ref})")
        yield [*_keyed(value), test, _Return(value.ref)]


class _Found(NamedTuple):
    source: str
    strong: bool


def _enumerated(drawn: _Drawn, calls: int = 2, budget: int = 120) -> _Found | None:
    """Return the first program of at most ``calls`` calls the critic proves, or None.

    Each program is judged as written, and at most ``budget`` are, so the enumerator misses some
    a longer search finds: it bounds what the planner is held to from below.
    """
    frontier: list[tuple[tuple[_Step, ...], tuple[_Value, ...]]] = [
        ((), tuple(_Value(name, schema, ()) for name, schema in drawn.inputs.items()))
    ]
    tried = 0
    for made in range(calls + 1):
        following = []
        for steps, held in frontier:
            for value in held:
                for ending in _endings(value, held, drawn):
                    source = _written([*steps, *ending], drawn.contracts, errors=drawn.errors)
                    verification = critique(
                        source, drawn.contracts, drawn.task, errors=drawn.errors
                    ).verification
                    if verification.verified and verification.returns:
                        return _Found(source, verification.proven)
                    tried += 1
                    if tried == budget:
                        return None
            if made < calls:
                following += _following(steps, held, drawn, f"c{made + 1}")
        frontier = following[:budget]
    return None


def _following(
    steps: tuple[_Step, ...], held: tuple[_Value, ...], drawn: _Drawn, ref: str
) -> Iterator[tuple[tuple[_Step, ...], tuple[_Value, ...]]]:
    """Yield each program one call longer, its required arguments filled from ``held``."""
    for name, schema in drawn.schemas.items():
        takes = schema["inputSchema"]
        needed: list[tuple[str, dict[str, Any]]] = [
            (key, takes["properties"][key]) for key in takes["required"]
        ]
        choices: list[list[tuple[str, _Value]]] = [[]]
        for key, argument in needed:
            choices = [
                [*chosen, (key, value)]
                for chosen in choices
                for value in held
                if _meets(value.schema, argument)
                and (value.read or _inside(value.schema, argument))
            ][:20]
        for chosen in choices:
            arguments = tuple((key, value.ref) for key, value in chosen)
            if any(
                isinstance(step, _Call) and (step.tool, step.arguments) == (name, arguments)
                for step in steps
            ):
                continue
            tests = [
                step
                for key, value in chosen
                for step in (
                    *_keyed(value),
                    *(
                        ()
                        if _inside(value.schema, takes["properties"][key])
                        else (_Test(f"{value.ref} in {name}.{key}", f"stop({value.ref})"),)
                    ),
                )
            ]
            given = arguments[0][1] if arguments else None
            stop = given or (held[-1].ref.split(".")[0] if held else None)
            call = _Call(ref, name, arguments, stop)
            yield (*steps, *tests, call), (*held, *_values(ref, schema["outputSchema"]))


def _covers(planned: Plan, found: _Found) -> bool:
    """Return whether ``planned`` has a program, strong where ``found`` is."""
    return planned.program is not None and (planned.strong or not found.strong)


def _deeper(drawn: _Drawn, found: _Found) -> bool:
    """Return whether a search past the default bound, up to BOUND, plans as ``found`` does."""
    return any(
        _covers(plan(drawn.contracts, drawn.task, errors=drawn.errors, depth=depth), found)
        for depth in range(DEPTH + 1, BOUND + 1)
    )


@pytest.mark.parametrize("kind", ["records", "unions"])
def test_every_task_a_program_of_two_calls_solves_is_planned(kind: str) -> None:
    """Each task the enumerator solves is planned, and strong where its program is; each program
    the planner writes the critic proves, strong where the plan says so."""
    solved, missed, unsound = 0, [], []
    for index in range(300):
        drawn = _drawn(kind, index)
        planned = plan(drawn.contracts, drawn.task, errors=drawn.errors)
        if planned.program is not None:
            verification = critique(
                render(planned.program), drawn.contracts, drawn.task, errors=drawn.errors
            ).verification
            if not (verification.verified and verification.returns) or (
                planned.strong and not verification.proven
            ):
                unsound.append(index)
        found = _enumerated(drawn)
        if found is None:
            continue
        solved += 1
        if not _covers(planned, found) and not _deeper(drawn, found):
            missed.append((index, found.source))
    assert unsound == []
    assert missed == []
    assert solved > 100
