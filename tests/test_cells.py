from __future__ import annotations

import math
import random
from typing import Any, cast

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import cells
from valgebra_planning._valgebra import Validator, compile_schema, complement, intersection, nothing
from valgebra_planning.cells import (
    EDGES,
    KINDS,
    Abstraction,
    Predicate,
    _pool,
    _Relations,
    abstract,
    gather,
)
from valgebra_planning.contracts import emptiness, read_contract

SCHEMAS: dict[str, object] = {
    "order_id": {"type": "string", "pattern": "^ord_[0-9]+$"},
    "any_id": {"type": "string", "pattern": "^[a-z]+_[0-9]+$"},
    "status": {"enum": ["open", "shipped", "lost"]},
    "shipped": {"const": "shipped"},
    "total": {"type": "integer", "minimum": 0, "maximum": 1000},
    "high": {"type": "integer", "minimum": 500},
    "ratio": {"type": "number", "exclusiveMinimum": 0, "exclusiveMaximum": 1},
    "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    "flag": {"type": "boolean"},
}


def _predicates() -> list[Predicate]:
    return gather((name, compile_schema(s), s, s) for name, s in SCHEMAS.items())


def _abstraction() -> Abstraction:
    """Return the cut of the schemas, made in the test that reads it rather than at import."""
    return abstract(_predicates())


def _kind(value: Any) -> str:
    return next(kind for kind, values in KINDS.items() if values.is_valid(value))


def _cell_of(abstraction: Abstraction, value: Any) -> int | None:
    kind = _kind(value)
    inside = frozenset(i for i, p in enumerate(abstraction.predicates) if p.values.is_valid(value))
    for i, cell in enumerate(abstraction.cells):
        if cell.kind == kind and cell.inside == inside:
            return i
    return None


JSON_VALUES = st.recursive(
    st.none()
    | st.booleans()
    | st.integers(-2000, 2000)
    | st.floats(allow_nan=True, allow_infinity=True)
    | st.text(alphabet="abcdeforsldp_0123456789", max_size=12)
    | st.sampled_from(["open", "shipped", "lost", "ord_1", "ord_12", "x_9"]),
    lambda inner: (
        st.lists(inner, max_size=4) | st.dictionaries(st.text(max_size=3), inner, max_size=3)
    ),
    max_leaves=8,
)


def _holds_nan(value: Any) -> bool:
    if isinstance(value, float):
        return math.isnan(value)
    if isinstance(value, list):
        return any(map(_holds_nan, value))
    if isinstance(value, dict):
        return any(map(_holds_nan, value.values()))
    return False


def _of_no_kind_and_no_predicate(value: Any, abstraction: Abstraction) -> bool:
    return not any(values.is_valid(value) for values in KINDS.values()) and not any(
        predicate.values.is_valid(value) for predicate in abstraction.predicates
    )


@settings(max_examples=400, deadline=None)
@given(JSON_VALUES)
def test_every_value_lies_in_a_cell_the_abstraction_kept(value: Any) -> None:
    abstraction = _abstraction()
    if _holds_nan(value):
        assert _of_no_kind_and_no_predicate(value, abstraction), value
    else:
        assert _cell_of(abstraction, value) is not None, value


def test_a_value_holding_nan_is_of_no_kind_and_in_no_predicate() -> None:
    # JSON has no NaN (RFC 8259, §6), at the top or below a key or an index.
    nan = float("nan")
    abstraction = _abstraction()
    for value in (nan, [nan], {"k": nan}, [1, {"a": ["x", nan]}]):
        assert _of_no_kind_and_no_predicate(value, abstraction), value


def test_every_edge_and_listed_value_lies_in_a_kept_cell() -> None:
    abstraction = _abstraction()
    for value in (*EDGES, "open", "shipped", "lost", 0, 1000, 500, 0.25):
        assert _cell_of(abstraction, value) is not None, value


def test_the_kinds_partition_json_values() -> None:
    for value in (*EDGES, 2.0, -0.0, math.pi, [1, "a"], {"k": [None]}):
        assert sum(values.is_valid(value) for values in KINDS.values()) == 1, value


def test_a_predicate_is_exactly_the_union_of_its_cells() -> None:
    abstraction = _abstraction()
    status = abstraction.index("status")
    shipped = abstraction.index("shipped")
    # `shipped` is below `status`, so every cell inside it is inside `status` too.
    assert abstraction.cells_of(shipped) <= abstraction.cells_of(status)
    total = abstraction.index("total")
    high = abstraction.index("high")
    both = abstraction.cells_of(total) & abstraction.cells_of(high)
    assert both, "500 to 1000 is a cell inside both ranges"
    for cell in both:
        assert abstraction.cells[cell].values.is_valid(750)


def test_cells_are_decided_and_the_relations_asked_once_each() -> None:
    abstraction = _abstraction()
    assert abstraction.undecided(range(len(abstraction.cells))) == 0
    pairs = len(abstraction.predicates) ** 2
    assert abstraction.asked <= 2 * pairs


def test_one_schema_named_twice_is_one_predicate() -> None:
    order_id = SCHEMAS["order_id"]
    merged = gather(
        [
            ("find.order_id", compile_schema(order_id), order_id, order_id),
            ("refund.order_id", compile_schema(order_id), order_id, order_id),
        ]
    )
    assert len(merged) == 1
    assert merged[0].names == ("find.order_id", "refund.order_id")


def test_a_relation_read_off_the_candidates_is_the_one_valgebra_answers() -> None:
    """A candidate refutes, and valgebra proves: the two readings of a pair are one."""
    predicates = _predicates()
    read = _Relations(predicates, *_pool(predicates, random.Random(0)))
    asked = _Relations(predicates, [])
    pairs = [(i, j) for i in range(len(predicates)) for j in range(len(predicates))]
    for i, j in pairs:
        assert read.is_below(i, j) == asked.is_below(i, j)
        assert read.are_apart(i, j) == asked.are_apart(i, j)
    apart = len(predicates) * (len(predicates) + 1) // 2
    assert read.asked == asked.asked == len(pairs) + apart
    assert any(asked.below.values())
    assert any(asked.apart.values())


def test_a_candidate_in_both_of_two_sets_asks_valgebra_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def refused(*_: object) -> None:
        raise AssertionError

    monkeypatch.setattr(cells, "apart", refused)
    predicates = gather(
        (name, compile_schema(SCHEMAS[name]), SCHEMAS[name], SCHEMAS[name])
        for name in ("status", "shipped")
    )
    read = _Relations(predicates, ["open", "shipped", 1])
    assert not read.are_apart(0, 1)
    assert not read.is_below(0, 1)
    assert read.is_below(1, 0)
    with pytest.raises(AssertionError):
        _Relations(predicates, ["open", 1]).are_apart(0, 1)


def test_a_candidate_in_one_set_alone_asks_valgebra_nothing() -> None:
    """A candidate refutes an inclusion, and one that tells nothing leaves it to valgebra."""

    class Listed:
        def __init__(self, *held: str) -> None:
            self.held = held

        def is_valid(self, value: object) -> bool:
            return value in self.held

        def relation_to(self, _: object) -> str:
            return "subset"

    sets = [Predicate((name,), cast("Any", Listed(*name)), {}, {}) for name in ("ab", "b")]
    read = _Relations(sets, ["a", "b", "c"])
    assert not read.is_below(0, 1)
    assert read.is_below(1, 0)
    assert _Relations(sets, ["b", "c"]).is_below(0, 1)


def test_a_name_two_predicates_bear_stands_for_the_first() -> None:
    both = [
        Predicate(("a", "b"), compile_schema(SCHEMAS["status"]), {}, {}),
        Predicate(("b", "c"), compile_schema(SCHEMAS["total"]), {}, {}),
    ]
    named = Abstraction(tuple(both), ())
    assert [named.index(name) for name in ("a", "b", "c")] == [0, 0, 1]
    with pytest.raises(KeyError):
        named.index("d")


def test_a_string_past_every_length_bound_is_a_candidate() -> None:
    # A name holds strings of any length, a subject up to 200 characters: the names longer than
    # every subject and no email lie where no draw goes, and valgebra leaves that cell
    # undecided; the candidate one character past the subject's bound shows it inhabited.
    schemas: dict[str, object] = {
        "name": {"type": "string", "minLength": 1},
        "subject": {"type": "string", "minLength": 1, "maxLength": 200},
        "email": {"type": "string", "pattern": "^[^@\\s]+@[^@\\s]+\\.[a-z]{2,}$"},
    }
    cut = abstract(gather((name, compile_schema(s), s, s) for name, s in schemas.items()))
    assert [cell for cell in cut.cells if cell.status == "undecided"] == []
    long = next(cell for cell in cut.cells if cell.values.is_valid("a" * 201))
    assert long.status == "inhabited"


def test_a_cell_s_witness_is_the_first_candidate_in_it() -> None:
    # A cell no candidate lies in holds the member built for it, or none is known.
    pool, _ = _pool(_predicates(), random.Random(0))
    for cell in _abstraction().cells:
        inside = [v for v in pool if cell.values.is_valid(v)]
        assert cell.witness[: len(inside)] == tuple(inside[:1])
        assert all(cell.values.is_valid(value) for value in cell.witness)


def test_a_schema_the_sampler_refuses_adds_no_draw_and_the_next_is_drawn() -> None:
    # A goal is kept as written, and the companion's sampler reads a document upgraded: an older
    # draft adds no draw, the schemas after it are still drawn from, and valgebra cuts its cells.
    older = {"$schema": "http://json-schema.org/draft-07/schema#", "items": [{"type": "integer"}]}
    order_id = SCHEMAS["order_id"]
    predicates = gather(
        [
            ("goal", compile_schema(older), older, older),
            ("order_id", compile_schema(order_id), order_id, order_id),
        ]
    )
    pool, _ = _pool(predicates, random.Random(0))
    assert any(isinstance(value, str) and value.startswith("ord_") for value in pool)
    cut = abstract(predicates)
    assert cut.undecided(range(len(cut.cells))) == 0
    paired = _cell_of(cut, [1, "x"])
    assert paired is not None
    assert cut.cells[paired].inside == frozenset({0})
    unpaired = _cell_of(cut, ["x"])
    assert unpaired is not None
    assert unpaired not in cut.cells_of(0)


@pytest.mark.left_open
def test_a_part_valgebra_leaves_undecided_is_asked_once_as_the_set_it_is(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No array holds three booleans without repeating one, which valgebra leaves undecided, and
    # no candidate lies in it. Cut first, the part spelled whole is the set already asked, so it
    # is asked once, and kept undecided.
    unique = {"type": "array", "items": {"type": "boolean"}, "uniqueItems": True, "minItems": 3}
    values = compile_schema(unique)
    asked: list[Validator[Any]] = []
    emptiness = cells._emptiness

    def counted(part: Validator[Any]) -> str:
        asked.append(part)
        return emptiness(part)

    monkeypatch.setattr(cells, "_emptiness", counted)
    cut = abstract(gather([("unique", values, unique, unique)]))
    assert asked == [intersection(KINDS["array"], values)]
    (inside,) = [cell for cell in cut.cells if cell.inside]
    assert (inside.kind, inside.status, inside.witness) == ("array", "undecided", ())


#: Every multiple of 0.9 is one of 0.3, an emptiness valgebra leaves open on these floats.
_EMPTY = {"type": "number", "multipleOf": 0.9, "not": {"multipleOf": 0.3}}


def _read(*schemas: dict[str, Any], **seeded: int) -> Abstraction:
    predicates = [Predicate((str(at),), compile_schema(s), s, s) for at, s in enumerate(schemas)]
    return abstract(predicates, **seeded)


@pytest.mark.left_open
def test_a_cell_valgebra_leaves_open_is_counted_undecided_and_asked_of() -> None:
    held = {"type": "number", "minimum": 0}
    read = _read(_EMPTY, held)
    statuses = [cell.status for cell in read.cells]
    assert statuses == [
        "inhabited",
        "inhabited",
        "inhabited",
        "inhabited",
        "undecided",
        "undecided",
        "inhabited",
        "inhabited",
        "inhabited",
        "inhabited",
        "inhabited",
    ]
    assert read.undecided(frozenset(range(len(read.cells)))) == 2
    assert read.asked == 3


#: An array of unique booleans, which holds no record.
_UNIQUE = {"type": "array", "items": {"type": "boolean"}, "uniqueItems": True}
#: An array holding a record, from which the sampler draws none.
_HOLDING = {
    "type": "array",
    "contains": {"type": "object", "properties": {"c": {"type": "integer"}}, "required": ["c"]},
}


@pytest.mark.left_open
def test_a_part_valgebra_decides_only_spelled_whole_is_proven_inhabited() -> None:
    """Cut by cut, the arrays holding a record are asked outside the unique ones with their
    complement, which valgebra leaves undecided, and no candidate lies there. Spelled whole, the
    complement of a predicate sharing no value with one the part lies inside is left out, and
    valgebra proves the part inhabited."""
    read = _read(_UNIQUE, _HOLDING)
    arrays = [
        (sorted(cell.inside), cell.status, cell.witness)
        for cell in read.cells
        if cell.kind == "array"
    ]
    assert arrays == [
        ([0], "inhabited", ([],)),
        ([1], "inhabited", ()),
        ([], "inhabited", ([None],)),
    ]
    (part,) = [cell for cell in read.cells if cell.inside == {1}]
    assert cells._emptiness(part.values) == "undecided"


#: Every value but an array of records whose `a`, where one holds it, is a string.
_NOT_STRING_A = {
    "not": {"type": "array", "items": {"type": "object", "properties": {"a": {"type": "string"}}}}
}
#: Arrays of one record or more with an integer `a`, none repeated: each lies in the set above.
_INTEGER_A = {
    "type": "array",
    "items": {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]},
    "minItems": 1,
    "uniqueItems": True,
}
#: Arrays of records holding no key.
_KEYLESS = {"type": "array", "items": {"type": "object", "additionalProperties": False}}


@pytest.mark.left_open
def test_a_part_valgebra_decides_only_cut_by_cut_is_proven_inhabited() -> None:
    """The arrays outside the first predicate lie outside the second by a relation, so cut by
    cut, the part outside all three holds no complement of the second, and valgebra proves it
    inhabited where no candidate lies. Spelled whole, with that complement, it is left
    undecided."""
    schemas = (_NOT_STRING_A, _INTEGER_A, _KEYLESS)
    read = _read(*schemas)
    (part,) = [cell for cell in read.cells if cell.kind == "array" and not cell.inside]
    assert (part.status, part.witness) == ("inhabited", ())
    assert cells._emptiness(part.values) == "inhabited"
    whole = intersection(KINDS["array"], *(complement(compile_schema(s)) for s in schemas))
    assert cells._emptiness(whole) == "undecided"


#: Outside it, the arrays are those of three booleans or more, none repeated: there are none.
_NOT_THREE_UNIQUE = {
    "not": {"type": "array", "items": {"type": "boolean"}, "uniqueItems": True, "minItems": 3}
}


@pytest.mark.left_open
def test_a_part_no_value_lies_in_is_not_read_inhabited_off_a_wider_set() -> None:
    """The arrays outside the predicate hold no value, which valgebra leaves undecided cut by cut
    and spelled whole. The part is kept undecided: the arrays it lies in, which are inhabited,
    are not asked in its place."""
    read = _read(_NOT_THREE_UNIQUE)
    arrays = [(sorted(cell.inside), cell.status) for cell in read.cells if cell.kind == "array"]
    assert arrays == [([0], "inhabited"), ([], "undecided")]


@pytest.mark.left_open
def test_a_part_s_emptiness_is_valgebra_s_answer_about_the_part_itself() -> None:
    """Empty where valgebra proves the part inside nothing, inhabited where it refutes that, and
    undecided where it does neither: the null kind holds `None`, and is inhabited."""
    assert cells._emptiness(nothing) == "empty"
    assert cells._emptiness(KINDS["null"]) == "inhabited"
    unique = {"type": "array", "items": {"type": "boolean"}, "uniqueItems": True, "minItems": 3}
    assert cells._emptiness(compile_schema(unique)) == "undecided"


@pytest.mark.left_open
def test_the_members_a_cut_draws_follow_its_seed_zero_unless_given() -> None:
    pattern = {"type": "string", "pattern": "^q[a-z]{5}$"}

    def members(read: Abstraction) -> list[tuple[Any, ...]]:
        return [read.members(cell) for cell in range(len(read.cells))]

    unseeded = members(_read(_EMPTY, pattern))
    assert unseeded == members(_read(_EMPTY, pattern, seed=0))
    assert unseeded != members(_read(_EMPTY, pattern, seed=1))


def test_the_pool_holds_the_edges_a_string_past_each_bound_and_each_listed_value() -> None:
    """Past the edges: a string one character past `maxLength`, and each listed value beside the
    draws that also hold it. The records drawn are kept apart, two a schema, an object itself
    and an array's first item, each under the kind holding it."""
    record = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"]}
    schemas = [
        {"type": "string", "maxLength": 3},
        {"enum": ["x", "y"]},
        record,
        {"type": "array", "items": {**record, "additionalProperties": False}, "minItems": 1},
        {"type": "array", "items": {"const": 1}},
    ]
    predicates = [Predicate((str(at),), compile_schema(s), s, s) for at, s in enumerate(schemas)]
    pool, records = _pool(predicates, random.Random(0))
    assert pool[: len(EDGES)] == list(EDGES)
    assert pool[len(EDGES)] == "aaaa"
    assert (pool.count("x"), pool.count("y")) == (2, 2)
    drawn = {key: found for key, found in records.items() if found}
    assert {key: len(found) for key, found in drawn.items()} == {(2, "object"): 2, (3, "array"): 2}
    assert all(isinstance(record["a"], int) for found in drawn.values() for record in found)
    heads = [value[0] for value in pool if isinstance(value, list) and value]
    assert drawn[3, "array"] == [head for head in heads if isinstance(head, dict)][:2]


def _open(*keys: str) -> dict[str, object]:
    """Return the schema of an open record holding a string at each of ``keys``."""
    text = {"type": "string"}
    return {"type": "object", "properties": dict.fromkeys(keys, text), "required": [*keys]}


@pytest.mark.parametrize("held", ["object", "array"])
def test_every_way_of_lying_in_open_records_has_a_member_built_and_asks_nothing(
    held: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Eight open records meet in every combination, which no draw from one of them reaches: each
    of the 256 cells holds a member, a record of each merged, or an array of one, and valgebra is
    asked whether none is empty."""
    asked: list[object] = []
    emptiness = cells._emptiness

    def asking(values: Validator[Any]) -> str:
        asked.append(values)
        return emptiness(values)

    monkeypatch.setattr(cells, "_emptiness", asking)
    records = [_open(key) for key in "abcdefgh"]
    schemas = (
        records
        if held == "object"
        else [{"type": "array", "items": record, "minItems": 1} for record in records]
    )
    cut = abstract(gather((at, compile_schema(s), s, s) for at, s in enumerate(schemas)))
    found = [cell for cell in cut.cells if cell.kind == held]
    assert len({cell.inside for cell in found}) == len(found) == 2 ** len(records)
    assert all(cell.values.is_valid(value) for cell in found for value in cell.witness)
    assert [cell.inside for cell in found if not cell.witness] == []
    assert asked == []


def test_a_member_is_built_of_either_draw_merged_in_either_order() -> None:
    """Two records hold one key, so the one merged last gives it: a member is found in either
    order, and in the second draws where the first hold none. A value the part's set refuses is
    no member, and a part inside no predicate that draws a record is given none."""
    exact: dict[str, Any] = _open("a") | {"properties": {"k": {"const": 1}}, "required": ["k", "a"]}
    loose: dict[str, Any] = {"properties": {"k": {"type": "integer"}}, "required": ["k", "b"]}
    predicates = [Predicate((at,), compile_schema(s), s, s) for at, s in enumerate((exact, loose))]
    both = intersection(*(p.values for p in predicates), cells.OBJECT)
    drawn = [{"k": 1, "a": 0}], [{"k": 2, "b": 0}]
    for first, second in (drawn, drawn[::-1]):
        read = _Relations(predicates, ["x"], {(0, "object"): first, (1, "object"): second})
        read.members(0)
        assert read.built("object", {0, 1}, both) == 1 << 1
        assert read.pool == ["x", {"k": 1, "a": 0, "b": 0}]
        # The member joins the candidates each predicate is read against, read before it or after.
        assert (read.members(0), read.members(1)) == (
            predicates[0].values.is_valid("x") | 1 << 1,
            predicates[1].values.is_valid("x") | 1 << 1,
        )
        assert read.built("array", {0, 1}, both) == 0
        assert read.built("object", (), both) == 0
    later = {(0, "object"): [{"k": 2, "a": 0}, {"k": 1, "a": 0}]}
    read = _Relations(predicates[:1], [], later)
    assert read.built("object", {0}, intersection(predicates[0].values, cells.OBJECT)) == 1
    assert read.pool == [{"k": 1, "a": 0}]
    assert read.built("object", {0}, cells.ARRAY) == 0


def test_an_abstraction_read_again_asks_valgebra_no_emptiness() -> None:
    """Whether a cell is empty is kept by its set, so the next plan over a library asks none."""
    predicates = _predicates()
    abstract(predicates)
    before = emptiness.cache_info()
    abstract(predicates)
    after = emptiness.cache_info()
    assert after.misses == before.misses
    assert after.hits > before.hits


def test_a_slot_s_cell_lists_what_its_root_s_definitions_leave_under_either_name() -> None:
    """`k` lists `a` and `b`, and a definition the result's root holds takes `b` out; read under
    two names, the slot is one predicate, its cell holding `a` alone."""
    output = {
        "type": "object",
        "$defs": {"notb": {"not": {"const": "b"}}},
        "properties": {"k": {"enum": ["a", "b"], "$ref": "#/$defs/notb"}},
        "required": ["k"],
    }
    spec = {"name": "t", "inputSchema": {"type": "object"}, "outputSchema": output}
    k = read_contract(spec).result("k")
    cut = abstract(gather([(name, k.values, k.schema, k.root) for name in ("k", "again")]))
    assert [predicate.names for predicate in cut.predicates] == [("k", "again")]
    inside = [(cell.status, cut.members(i)) for i, cell in enumerate(cut.cells) if cell.inside]
    assert inside == [("inhabited", ("a",))]


def test_the_pool_lists_what_a_slot_s_schema_names_read_under_its_root() -> None:
    """`k` lists `p` and `q`, and a definition the result's root holds takes `q` out: `p` is a
    candidate beside the draw that also holds it, and `q` is none."""
    output = {
        "type": "object",
        "$defs": {"notq": {"not": {"const": "q"}}},
        "properties": {"k": {"enum": ["p", "q"], "$ref": "#/$defs/notq"}},
        "required": ["k"],
    }
    spec = {"name": "t", "inputSchema": {"type": "object"}, "outputSchema": output}
    k = read_contract(spec).result("k")
    pool, _ = _pool([Predicate(("k",), k.values, k.schema, k.root)], random.Random(0))
    assert (pool.count("p"), pool.count("q")) == (2, 0)


def test_a_cell_only_a_draw_against_the_root_finds_a_member_of_is_inhabited() -> None:
    """valgebra leaves open whether an integer that is a multiple of 0.3 and none of 0.9
    exists, and no edge is one; a draw from the slot's schema, read against the result's root,
    finds one."""
    sparse = {"type": "number", "multipleOf": 0.3, "not": {"multipleOf": 0.9}}
    output = {
        "type": "object",
        "$defs": {"n": sparse},
        "properties": {"k": {"$ref": "#/$defs/n"}},
        "required": ["k"],
    }
    spec = {"name": "t", "inputSchema": {"type": "object"}, "outputSchema": output}
    k = read_contract(spec).result("k")
    cut = abstract(gather([("k", k.values, k.schema, k.root)]))
    statuses = {cell.kind: cell.status for cell in cut.cells if cell.inside}
    assert statuses == {"integer": "inhabited", "fraction": "inhabited"}
