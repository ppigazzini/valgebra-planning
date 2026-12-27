"""A field a library says its tool mints holds another value at each call, and links name it."""

from __future__ import annotations

import itertools
import json
import random
from collections import Counter
from collections.abc import Hashable, Iterator, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from valgebra_planning._instances import KEYS, Instances, Mint, joined
from valgebra_planning._search import _mint, _Search
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.library import read_library
from valgebra_planning.planner import Plan, plan
from valgebra_planning.policy import Monitor, Policy, read_policy
from valgebra_planning.program import Block, Const, Ref
from valgebra_planning.proxy import Gate
from valgebra_planning.run import Run, blame, run
from valgebra_planning.verify import Link, _Claims, verify

TEXT = {"type": "string"}
FLAG = {"type": "boolean"}


def _record(fields: Mapping[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": dict(fields), "required": sorted(fields)}


def _spec(name: str, takes: Mapping[str, Any], gives: Mapping[str, Any]) -> dict[str, Any]:
    return {"name": name, "inputSchema": _record(takes), "outputSchema": _record(gives)}


def _tools(*specs: dict[str, Any], **mints: list[str]) -> dict[str, Contract]:
    """Return the contracts of ``specs``, each tool ``mints`` names minting the fields given."""
    return {spec["name"]: read_contract(spec, mints=mints.get(spec["name"], ())) for spec in specs}


DOORS = (
    _spec("request", {"door": TEXT}, {"request": TEXT}),
    _spec("approve", {"request": TEXT}, {"yes": FLAG}),
    _spec("open", {"door": TEXT, "request": TEXT}, {"opened": FLAG}),
)
SHUT, MINTED = _tools(*DOORS), _tools(*DOORS, request=["request"])
CLAIM = "a new request.request at each call"
#: The claim each of two arguments is told apart by, a request's and a slip's.
CLAIMS = {"request": CLAIM, "slip": "a new ask.slip at each call"}
TASK = read_task(
    "a door", {"mine": TEXT, "other": TEXT, "doors": {"type": "array", "items": TEXT}}, {}
)


def _policy(name: str, *moves: tuple[str, str, str], **more: Any) -> Policy:
    transitions = [{"from": here, "tool": tool, "to": there} for here, tool, there in moves]
    spec = {"name": name, "initial": moves[0][0], "bad": [], "per": "request"} | more
    return read_policy(spec | {"transitions": transitions})


ONCE = _policy(
    "a request opens once",
    ("new", "open", "spent"),
    ("spent", "open", "violated"),
    bad=["violated"],
)
ASKED = _policy(
    "an open needs its own yes",
    ("shut", "approve", "asked"),
    ("shut", "open", "violated"),
    bad=["violated"],
)
OWED = _policy(
    "a yes is used", ("idle", "approve", "owed"), ("owed", "open", "idle"), pending=["owed"]
)


def _links(
    source: str, policy: Policy, tools: Mapping[str, Contract] = MINTED, **rules: Any
) -> list[Link]:
    links = verify(read_program(source), tools, TASK, policies=[policy], **rules).links
    return [link for link in links if link.claim.startswith("policy")]


def _verdict(links: list[Link]) -> str:
    """Return ``refuted`` where one link is, ``undecided`` where one is, else ``proven``."""
    verdicts = {link.verdict for link in links}
    return next(v for v in ("refuted", "undecided", "proven") if v in verdicts)


#: Each program by what it does, under a policy: its verdict with no field minted, and with one.
PROGRAMS = {
    "two requests, each opened once": (
        ONCE,
        """\
m = request(door=mine)
n = request(door=mine)
a = open(door=mine, request=m.request)
b = open(door=mine, request=n.request)
return mine
""",
        ("undecided", "proven"),
    ),
    "the first opened twice": (
        ONCE,
        """\
m = request(door=mine)
n = request(door=mine)
a = open(door=mine, request=m.request)
b = open(door=mine, request=m.request)
return mine
""",
        ("refuted", "refuted"),
    ),
    "its own yes": (
        ASKED,
        """\
m = request(door=mine)
a = approve(request=m.request)
b = open(door=mine, request=m.request)
return mine
""",
        ("proven", "proven"),
    ),
    "another's yes": (
        ASKED,
        """\
o = request(door=other)
m = request(door=mine)
a = approve(request=o.request)
b = open(door=mine, request=m.request)
return mine
""",
        ("undecided", "refuted"),
    ),
    "another's yes, spent on another": (
        OWED,
        """\
o = request(door=other)
m = request(door=mine)
a = approve(request=o.request)
b = open(door=mine, request=m.request)
return mine
""",
        ("undecided", "refuted"),
    ),
    "a request and a task's input": (
        ONCE,
        """\
m = request(door=mine)
a = open(door=mine, request=m.request)
b = open(door=mine, request=other)
return mine
""",
        ("undecided", "undecided"),
    ),
    "a new request each iteration": (
        ONCE,
        """\
for d in doors:
    r = request(door=d)
    a = open(door=d, request=r.request)
return mine
""",
        ("undecided", "proven"),
    ),
    "a new request each iteration, opened twice": (
        ONCE,
        """\
for d in doors:
    r = request(door=d)
    a = open(door=d, request=r.request)
    b = open(door=d, request=r.request)
return mine
""",
        ("undecided", "undecided"),
    ),
    "a request before the loop and one after": (
        ONCE,
        """\
m = request(door=mine)
a = open(door=mine, request=m.request)
for d in doors:
    r = request(door=d)
    b = open(door=d, request=r.request)
n = request(door=other)
c = open(door=other, request=n.request)
return mine
""",
        ("undecided", "proven"),
    ),
    "a loop in a loop": (
        ONCE,
        """\
for d in doors:
    for e in doors:
        r = request(door=e)
        a = open(door=d, request=r.request)
    s = request(door=d)
    b = open(door=d, request=s.request)
return mine
""",
        ("undecided", "proven"),
    ),
    "a new request each iteration, then an input": (
        ONCE,
        """\
for d in doors:
    r = request(door=d)
    a = open(door=d, request=r.request)
b = open(door=mine, request=mine)
return mine
""",
        ("undecided", "undecided"),
    ),
}


@pytest.mark.parametrize("case", PROGRAMS)
def test_two_calls_of_a_minting_tool_return_two_values(case: str) -> None:
    # The last value a tool minted is none of those it minted before, in the iterations over as in
    # the calls above it, and nothing is said of a value from elsewhere.
    policy, source, verdicts = PROGRAMS[case]
    without, claimed = _links(source, policy, SHUT), _links(source, policy)
    assert (_verdict(without), _verdict(claimed)) == verdicts
    # A link names the claim where the verdict is another without it, and no other does.
    assert not any(link.assumed for link in without)
    named = {link.verdict for link in claimed if CLAIM in link.assumed}
    assert named == ({verdicts[1]} if verdicts[0] != verdicts[1] else set())


def test_a_minted_value_is_told_from_its_own_field_s_alone() -> None:
    # Another tool may return a value it was given, and one call's two fields may hold one value.
    tools = _tools(
        *DOORS,
        _spec("renew", {"request": TEXT}, {"request": TEXT, "old": TEXT}),
        request=["request"],
        renew=["request", "old"],
    )
    source = """\
m = request(door=mine)
n = renew(request=m.request)
a = open(door=mine, request={})
b = open(door=mine, request={})
return mine
"""
    for one, other in itertools.permutations(("m.request", "n.request", "n.old"), 2):
        assert _verdict(_links(source.format(one, other), ONCE, tools)) == "undecided"


def test_a_value_the_sets_or_the_text_tell_apart_rests_on_no_claim() -> None:
    # A literal may be the value a call mints; a value of a set apart from it is another anyway.
    tools = _tools(
        *DOORS[:1],
        _spec("open", {"request": TEXT}, {"opened": FLAG}),
        _spec("ask", {}, {"request": _word("q"), "slip": _word("r")}),
        ask=["request", "slip"],
    )
    source = """\
m = ask()
a = open(request=m.request)
b = open(request={})
return mine
"""
    for value, verdict in (("'q1'", "undecided"), ("'r1'", "proven"), ("m.slip", "proven")):
        links = _links(source.format(value), ONCE, tools)
        assert (_verdict(links), any(link.assumed for link in links)) == (verdict, False)


def test_a_link_names_each_claim_it_rests_on_and_no_other_tool_s() -> None:
    tools = _tools(
        *DOORS,
        _spec(
            "ask",
            {},
            {"slip": {"type": "object", "properties": {"no.": TEXT}, "required": ["no."]}},
        ),
        request=["request"],
        ask=['slip["no."]'],
    )
    slip = 'a new ask.slip["no."] at each call'
    source = """\
m = request(door=mine)
n = request(door=mine)
s = ask()
t = ask()
a = open(door=mine, request={})
b = open(door=mine, request={})
return mine
"""
    for values, claim in (
        (("m.request", "n.request"), CLAIM),
        (('s.slip["no."]', 't.slip["no."]'), slip),
    ):
        links = _links(source.format(*values), ONCE, tools)
        assert {link.assumed for link in links} == {(claim,)}
        assert _verdict(links) == "proven"
    both = source.replace("return", "c = open(door=mine, request=n.request)\nreturn")
    links = _links(both.format("m.request", 's.slip["no."]'), ONCE, tools)
    assert _verdict(links) == "undecided"
    assert not any(link.assumed for link in links)


def test_two_policies_name_each_the_claim_its_own_values_are_told_apart_by() -> None:
    tools = _tools(
        DOORS[0],
        _spec("ask", {}, {"slip": TEXT}),
        _spec("open", {"request": TEXT, "slip": TEXT}, {"opened": FLAG}),
        request=["request"],
        ask=["slip"],
    )
    source = """\
m = request(door=mine)
n = request(door=other)
s = ask()
t = ask()
a = open(request=m.request, slip=s.slip)
b = open(request=n.request, slip=t.slip)
return mine
"""
    moves = [("new", "open", "spent"), ("spent", "open", "violated")]
    slips = _policy("a slip opens once", *moves, bad=["violated"], per="slip")
    links = verify(read_program(source), tools, TASK, policies=[ONCE, slips]).links
    assert [link.assumed for link in links if link.claim.startswith("policy")] == [
        (CLAIM,),
        ("a new ask.slip at each call",),
    ]


def test_a_claim_two_values_were_told_apart_by_is_named_past_the_keys_a_policy_holds() -> None:
    # A seventh value takes the policy to one set of states, the bad one left out of it by the claim
    # that told the first two values apart.
    asked = [f"r{at} = request(door=mine)" for at in range(KEYS + 1)]
    opened = [f"o{at} = open(door=mine, request=r{at}.request)" for at in range(2)]
    seen = [f"a{at} = approve(request=r{at}.request)" for at in range(2, KEYS + 1)]
    source = "\n".join([*asked, *opened, *seen, "return mine", ""])
    assert _verdict(_links(source, ONCE, SHUT)) == "undecided"
    links = _links(source, ONCE)
    assert (_verdict(links), {link.assumed for link in links}) == ("proven", {(CLAIM,)})


def test_past_an_iteration_a_mint_is_the_key_of_what_its_body_minted() -> None:
    class _Every:
        def mint(self, key: Hashable) -> Mint:
            del key
            return Mint("request", ("request",))

    held = frozenset({(frozenset({(3, ("request",)), (1, ("door",))}), frozenset({"spent"}))})
    ones = Instances(frozenset({"new"}), held)
    door = (1, ("door",))
    for rests, keys in ((frozenset[str](), {door, _Every().mint(door)}), (None, {door})):
        past = ones._replace(rests=rests).dropped(lambda key: key != door, _Every())
        assert past.held == {(frozenset(keys), frozenset({"spent"}))}


def test_two_paths_joined_rest_on_each_claim_either_rests_on() -> None:
    def ones(claim: str | None, keys: range = range(1), *, weak: bool = False) -> Instances:
        rests = None if claim is None else frozenset({claim})
        return Instances(frozenset({"new"}), resolved=frozenset(keys), weak=weak, rests=rests)

    # As both hold keys, as one is a set of states, and as the two hold more keys than a policy may.
    for one, other in (
        (ones("a"), ones("b")),
        (ones("a", weak=True), ones("b")),
        (ones("a", range(KEYS)), ones("b", range(KEYS, 2 * KEYS))),
    ):
        for left, right in ((one, other), (other, one)):
            both = joined(left, right, lambda *_: False)
            assert both is not None
            assert both.rests == {"a", "b"}
            bare = joined(left._replace(rests=None), right._replace(rests=None), lambda *_: False)
            assert bare is not None
            assert bare.rests is None
            # A side that reads no claim, as a policy's twin, leaves the two resting on none.
            half = joined(left, right._replace(rests=None), lambda *_: False)
            assert half is not None
            assert half.rests is None


def test_instances_reading_no_claim_name_none_and_leave_it_to_those_that_do() -> None:
    claims = _Claims((0,), telling={CLAIM})
    twin = Instances(frozenset({"new"}), rests=None)
    assert claims.leaning(twin) is twin
    assert claims.leaning(twin._replace(rests=frozenset({"b"}))).rests == {CLAIM, "b"}
    assert claims.telling == set()


@pytest.mark.parametrize("sides", [("approve", "open"), ("open", "approve")])
def test_two_minted_values_met_on_two_paths_are_two_where_the_paths_join(
    sides: tuple[str, str],
) -> None:
    """Each side of the test meets one request alone, and past the loop the first is approved and
    the second opened: the policy keeps them only where the claim says they are two."""
    closed = _policy(
        "no open past its yes",
        ("new", "approve", "closed"),
        ("closed", "open", "violated"),
        bad=["violated"],
    )
    calls = {"approve": "a = approve(request=m.request)", "open": "b = open({}n.request)"}
    first, second = (calls[side].format("door=mine, request=") for side in sides)
    source = f"""\
m = request(door=mine)
n = request(door=mine)
for d in doors:
    if d in ("a",):
        {first}
    else:
        {second}
c = approve(request=m.request)
e = open(door=mine, request=n.request)
return mine
"""
    assert _verdict(_links(source, closed, SHUT)) == "undecided"
    links = _links(source, closed)
    assert {(link.verdict, link.assumed) for link in links} == {("proven", (CLAIM,))}
    # The request approved on one side is opened past the loop: a run taking that side breaks it.
    broken = source.replace("c = approve(request=m.request)\n", "").replace(
        "e = open(door=mine, request=n.request)", "e = open(door=mine, request=m.request)"
    )
    assert "undecided" in {link.verdict for link in _links(broken, closed)}


def test_a_link_names_the_hints_its_policy_reads_beside_the_claim_it_rests_on() -> None:
    moves = [
        {"from": "new", "tool": "open", "to": "spent"},
        {"from": "spent", "hint": "idempotentHint", "to": "spent"},
        {"from": "spent", "tool": "open", "to": "violated"},
    ]
    spec = {"name": "opens once", "initial": "new", "bad": ["violated"], "per": "request"}
    hinted = read_policy(spec | {"transitions": moves})
    links = _links(PROGRAMS["two requests, each opened once"][1], hinted)
    hints = "the annotation hints policy opens once reads"
    assert [link.assumed for link in links] == [(hints, CLAIM)]


def test_two_policies_name_each_its_own_claim_past_two_paths_joined() -> None:
    tools = _tools(
        DOORS[0],
        _spec("ask", {}, {"slip": TEXT}),
        _spec("approve", {"request": TEXT, "slip": TEXT}, {"yes": FLAG}),
        _spec("open", {"request": TEXT, "slip": TEXT}, {"opened": FLAG}),
        request=["request"],
        ask=["slip"],
    )
    source = """\
m = request(door=mine)
n = request(door=mine)
s = ask()
t = ask()
for d in doors:
    if d in ("a",):
        a = approve(request=m.request, slip=s.slip)
    else:
        b = open(request=n.request, slip=t.slip)
c = approve(request=m.request, slip=s.slip)
e = open(request=n.request, slip=t.slip)
return mine
"""
    moves = [("new", "approve", "closed"), ("closed", "open", "violated")]
    policies = [_policy(f"by {per}", *moves, bad=["violated"], per=per) for per in CLAIMS]
    links = verify(read_program(source), tools, TASK, policies=policies).links
    named = {(link.claim, link.verdict, link.assumed) for link in links if "policy" in link.claim}
    assert named == {
        (f"policy by {per} holds", "proven", (claim,)) for per, claim in CLAIMS.items()
    }


def test_the_case_a_result_lies_in_is_read_of_the_instances_resting_on_no_claim_too() -> None:
    """Of two requests asked a yes, the first is opened: only where its own yes said no, and the
    other's said so, does the policy turn on the two being two."""
    needed = read_policy(
        {
            "name": "an open needs a yes that says so",
            "initial": "shut",
            "bad": ["violated"],
            "per": "request",
            "transitions": [
                {
                    "from": "shut",
                    "tool": "approve",
                    "result": {"properties": {"yes": {"const": True}}},
                    "to": "asked",
                },
                {"from": "shut", "tool": "open", "to": "violated"},
            ],
        }
    )
    source = """\
m = request(door=mine)
n = request(door=mine)
a = approve(request=m.request)
b = approve(request=n.request)
c = open(door=mine, request=m.request)
return mine
"""
    links = _links(source, needed)
    assert {link.where: (link.verdict, link.assumed) for link in links} == {
        "case:a:0.case:b:0": ("proven", ()),
        "case:a:0.case:b:1": ("proven", ()),
        "case:a:1.case:b:0": ("refuted", (CLAIM,)),
        "case:a:1.case:b:1": ("refuted", ()),
    }


def test_a_reference_is_read_minted_where_its_tool_mints_the_field_it_names() -> None:
    mints = {"request": (("request",),)}
    origins = {"m": "request", "a": "approve"}
    assert _mint(mints, origins, Ref("m", ("request",))) == Mint("request", ("request",))
    # A field beside it, a result of a tool minting none, an input, a constant, and no claim.
    for ref in (Ref("m", ("door",)), Ref("a", ("request",)), Ref("mine", ("request",)), Const("r")):
        assert _mint(mints, origins, ref) is None
    assert _mint({}, origins, Ref("m", ("request",))) is None


def test_that_no_obligation_is_open_where_a_call_fails_rests_on_the_claim() -> None:
    # Two opens of one request owe a yes. Where the last call fails, two requests opened once each
    # owe none by the claim alone: the link the obligation asks for without it stands, naming it.
    again = _policy(
        "two opens of a request owe a yes",
        ("new", "open", "spent"),
        ("spent", "open", "owed"),
        ("owed", "approve", "spent"),
        pending=["owed"],
    )
    source = """\
m = request(door=mine)
n = request(door=mine)
a = open(door=mine, request=m.request)
b = open(door=mine, request=n.request)
o = request(door=mine)
return mine
"""
    without = _links(source, again, SHUT, errors=True)
    claimed = _links(source, again, errors=True)
    ends = [("error:open", 4), ("error:request", 5), ("", 6)]
    assert [(link.where, link.line) for link in without] == ends
    assert [(link.where, link.line) for link in claimed] == ends
    assert {(link.verdict, link.assumed) for link in without} == {("undecided", ())}
    assert {(link.verdict, link.assumed) for link in claimed} == {("proven", (CLAIM,))}


def _minting(taken: Iterator[int], **answers: Any) -> dict[str, Any]:
    """Return the door's tools, ``request`` answering with the names ``taken`` gives in turn."""
    return {
        "request": lambda **_: {"request": f"r{next(taken)}"},
        "approve": lambda **_: {"yes": True},
        "open": lambda **_: {"opened": True},
    } | answers


def _block(
    chance: random.Random, held: list[str], names: Iterator[int], depth: int, deepest: int
) -> list[str]:
    """Return a few statements on the requests ``held``, ``depth`` loops and tests in."""
    held, lines, pad = list(held), [], "    " * depth
    for _ in range(chance.randint(1, 6 - 2 * depth)):
        name, drawn = f"v{next(names)}", chance.random()
        if drawn < 0.4:
            lines.append(f"{pad}{name} = request(door={chance.choice(['mine', 'other'])})")
            held.append(f"{name}.request")
        elif drawn < 0.6 and depth < deepest:
            lines.append(f"{pad}for {name} in doors:")
            lines += _block(chance, held, names, depth + 1, deepest)
        else:
            tool = chance.choice(["approve(", "open(door=mine, "])
            lines.append(f"{pad}{name} = {tool}request={chance.choice(held[-2:])})")
            if tool == "approve(" and drawn > 0.9 and depth < deepest:
                lines.append(f"{pad}if {name}.yes == True:")
                lines += _block(chance, held, names, depth + 1, deepest)
    return lines


@pytest.mark.parametrize("policy", [ONCE, ASKED, OWED], ids=lambda policy: policy.name)
def test_runs_whose_every_request_is_new_keep_what_is_proven_and_break_what_is_refuted(
    policy: Policy,
) -> None:
    # Random programs, each run on lists of up to three doors: a policy the claim proves holds on
    # every one, a link refuted where no test or loop is written breaks on every one, and the links
    # name the claim where the program's verdict is another without it.
    chance, moved = random.Random(0), 0
    for at in range(150):
        names = itertools.count()
        lines = [
            "m = request(door=mine)",
            *_block(chance, ["m.request"], names, 0, at % 3),
            "return mine",
        ]
        source = "\n".join(lines) + "\n"
        verdict, claimed = _verdict(_links(source, policy, SHUT)), _links(source, policy)
        now = _verdict(claimed)
        if now == "undecided" or (now == "refuted" and "    " in source):
            continue
        assert (verdict != now) == any(link.assumed for link in claimed), source
        moved += verdict != now
        for doors, yes in itertools.product(range(4), (True, False)):
            inputs = {"mine": "d1", "other": "d2", "doors": ["d3"] * doors}
            tools = _minting(itertools.count(), approve=lambda yes=yes, **_: {"yes": yes})
            ran = run(read_program(source), MINTED, TASK, inputs, tools, policies=[policy])
            assert ran.outcome == ("returned" if now == "proven" else "refused"), source
    assert moved


def _word(letter: str) -> dict[str, str]:
    return {"type": "string", "pattern": f"^{letter}[0-9]+$"}


JOINED = _record({"done": {"const": True}})
#: A join of a left and a right half, each made from a request of its own.
HALVES = (
    _spec("request", {"door": _word("d")}, {"request": _word("r")}),
    _spec("left", {"request": _word("r")}, {"left": _word("l")}),
    _spec("right", {"request": _word("r")}, {"right": _word("g")}),
    {
        "name": "join",
        "inputSchema": _record({"left": _word("l"), "right": _word("g")}),
        "outputSchema": JOINED,
    },
)
USED = _policy(
    "a request is used once",
    *(("new", half, "used") for half in ("left", "right")),
    *(("used", half, "violated") for half in ("left", "right")),
    bad=["violated"],
)
FIRST = read_policy(
    {
        "name": "every request comes first",
        "initial": "asking",
        "bad": ["violated"],
        "transitions": [
            {"from": "asking", "tool": "left", "to": "using"},
            {"from": "asking", "tool": "right", "to": "using"},
            {"from": "using", "tool": "request", "to": "violated"},
        ],
    }
)


def _joined(
    policies: tuple[Policy, ...], *doors: str, errors: bool = False, **mints: list[str]
) -> Plan:
    task = read_task("a join", dict.fromkeys(doors, _word("d")), JOINED)
    return plan(_tools(*HALVES, **mints), task, policies=policies, errors=errors)


def _calls(program: Block | None) -> list[str]:
    return [] if program is None else [call.tool for call in program.calls]


@pytest.mark.parametrize("errors", [False, True])
def test_a_plan_asks_a_new_value_where_a_policy_spends_each_and_names_the_claim(
    *, errors: bool
) -> None:
    # One request is used once, so a join asks two: the claim alone says the second is another.
    found = _joined((USED,), "door", errors=errors, request=["request"])
    assert _calls(found.program) == ["request", "left", "request", "right", "join"]
    assert found.assumed == (CLAIM,)
    assert _joined((USED,), "door", errors=errors).program is None


@pytest.mark.parametrize("doors", [("door",), ("door", "hall")])
def test_a_plan_asks_every_new_value_before_it_uses_one(doors: tuple[str, ...]) -> None:
    # A call that mints a value is made again on the same arguments while the first is unused.
    found = _joined((USED, FIRST), *doors, request=["request"])
    assert _calls(found.program)[:2] == ["request", "request"]
    assert set(_calls(found.program)[2:]) == {"left", "right", "join"}
    assert _joined((USED, FIRST), *doors).program is None


def test_a_plan_tells_a_minted_value_from_one_of_a_set_apart_from_it() -> None:
    either = _spec(
        "left", {"request": {"type": "string", "pattern": "^[qr]"}}, {"left": _word("l")}
    )
    slip = _spec("slip", {"door": _word("d")}, {"request": _word("q")})
    specs = [spec for spec in HALVES if spec["name"] != "left"]
    task = read_task("a join", {"door": _word("d")}, JOINED)
    found = plan(_tools(*specs, either, slip, slip=["request"]), task, policies=[USED])
    assert sorted(_calls(found.program)) == ["join", "left", "request", "right", "slip"]
    assert found.assumed == ()


class _Unread(dict[Any, Any]):
    """A cache nothing is read from."""

    def get(self, key: object, default: Any = None) -> Any:
        del key
        return default


def test_a_failure_and_a_step_kept_answer_as_a_search_keeping_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Drawn tools, some copying a request and some minting one, under a policy on each request and
    others: what the memo and the kept steps answer is what a search reading neither comes to, and
    each program found strong is proven."""
    solve, policed, failed, kept = _Search.solve, _Search.policed, Counter[bool](), Counter[bool]()

    def solved(self: Any, state: Any, depth: int, *, weak: bool) -> Any:
        before = self.expanded
        found = solve(self, state, depth, weak=weak)
        if found is None and depth and self.expanded == before and type(self.failed) is dict:
            fresh = replace(self, failed=_Unread(), cut=1)
            failed[solve(fresh, state, depth, weak=weak) is None] += 1
        return found

    def stepped(self: Any, state: Any, contract: Any, bindings: Any, result: Any = None) -> Any:
        found = policed(self, state, contract, bindings, result)
        fresh = replace(self, steps={}, instance_steps={})
        kept[found == policed(fresh, state, contract, bindings, result)] += 1
        return found

    monkeypatch.setattr(_Search, "solve", solved)
    monkeypatch.setattr(_Search, "policed", stepped)
    drawn, either, proven = random.Random(0), {"type": "string", "pattern": "^[qr][0-9]+$"}, 0
    for _ in range(60):
        specs = [
            *HALVES,
            _spec("left", {"request": either}, {"left": _word("l")}),
            _spec("copy", {"door": _word("d")}, {"request": _word("r")}),
            _spec("again", {"door": _word("d")}, {"request": _word(drawn.choice("qr"))}),
        ]
        drawn.shuffle(specs)
        policies = [USED, *([FIRST] if drawn.random() < 0.5 else [])]
        if drawn.random() < 0.5:
            one, other = drawn.sample(["request", "copy", "left", "right", "again"], 2)
            moves = [("s", one, "t"), ("t", other, "bad"), ("t", one, drawn.choice("st"))]
            policies.append(_policy("drawn", *moves, bad=["bad"], per=None))
        minting = {"request": ["request"], "again": ["request"]}
        tools = _tools(*specs, **dict(drawn.sample([*minting.items()], drawn.choice([1, 2]))))
        doors = ["door", "hall"][: drawn.choice([1, 2])]
        task = read_task("a join", dict.fromkeys(doors, _word("d")), JOINED)
        errors = drawn.random() < 0.3
        found = plan(tools, task, depth=5, policies=policies, errors=errors, weak=False)
        if found.program is not None:
            links = verify(found.program, tools, task, policies=policies, errors=errors).links
            assert {link.verdict for link in links} == {"proven"}
            proven += 1
    assert failed.keys() == kept.keys() == {True}
    assert proven


def test_a_plan_no_policy_tells_values_apart_in_reads_no_claim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    solve, read = _Search.solve, []

    def solved(self: Any, *args: Any, **rules: Any) -> Any:
        read.append(dict(self.mints))
        return solve(self, *args, **rules)

    monkeypatch.setattr(_Search, "solve", solved)
    bare, claimed = _joined((FIRST,), "door"), _joined((FIRST,), "door", request=["request"])
    assert claimed == bare
    assert not any(read)
    _joined((USED,), "door", request=["request"])
    assert read[-1] == {"request": (("request",),)}
    assert _calls(claimed.program) == ["request", "left", "right", "join"]
    assert claimed.assumed == ()


def _library(tmp_path: Path, **keys: Any) -> Path:
    listed = {"tools": [*DOORS, _spec("look", {}, {"seen": TEXT}) | keys.pop("look", {})]} | keys
    (tmp_path / "tools.json").write_text(json.dumps(listed), encoding="utf-8")
    (tmp_path / "tasks.json").write_text(json.dumps({"tasks": []}), encoding="utf-8")
    return tmp_path


def test_a_library_names_the_fields_a_tool_mints(tmp_path: Path) -> None:
    tools = read_library(_library(tmp_path, mints={"request": ["request"]})).tools
    assert {name: tool.mints for name, tool in tools.items() if tool.mints} == {
        "request": (("request",),)
    }


@pytest.mark.parametrize(
    ("keys", "says"),
    [
        ({"mints": {"requests": ["request"]}}, r"'mints' names no tool: 'requests'$"),
        (
            {"mints": {"request": ["id", "request"]}},
            r"'mints': no result of request is shown to hold 'id'$",
        ),
        (
            {"mints": {"request": ["id", "request", "no"]}},
            r"'mints': no result of request is shown to hold 'id', 'no'$",
        ),
        (
            {"mints": {"look": ["seen"]}, "look": {"annotations": {"idempotentHint": True}}},
            (
                r"'mints': the annotations of look say calling it again acts as calling it once, "
                r"so it may return one value twice$"
            ),
        ),
        (
            {"mints": {"look": ["seen"]}, "look": {"annotations": {"readOnlyHint": True}}},
            r"'mints': the annotations of look say calling it again acts as calling it once",
        ),
        ({"mints": ["request"]}, "mints"),
        ({"mints": {"request": "request"}}, "mints"),
    ],
    ids=["no-tool", "no-field", "no-two-fields", "idempotent", "read-only", "a-list", "a-name"],
)
def test_a_library_is_refused_a_claim_no_call_can_keep(
    tmp_path: Path, keys: dict[str, Any], says: str
) -> None:
    with pytest.raises((TypeError, ValueError), match=says):
        read_library(_library(tmp_path, **keys))


def _ran(taken: Iterator[int], **rules: Any) -> Run:
    tools = _minting(taken)
    inputs = {"mine": "d1", "other": "d2", "doors": []}
    return run(
        read_program(PROGRAMS["two requests, each opened once"][1]),
        MINTED,
        TASK,
        inputs,
        tools,
        **rules,
    )


def test_a_contract_is_read_minting_the_fields_named_as_a_program_reads_them() -> None:
    slip = {"no.": TEXT, "of": _record({"id": TEXT, "note": TEXT}) | {"required": ["id"]}}
    contract = read_contract(_spec("make", {}, slip), mints=['["no."]', "of.id", "of.id"])
    assert contract.mints == (("no.",), ("of", "id"))
    for name in ("no.", "of.note", "make.of.id", ""):
        with pytest.raises(ValueError, match=f"no result of make is shown to hold {name!r}$"):
            read_contract(_spec("make", {}, slip), mints=[name])


def test_a_run_refuses_a_value_returned_again_and_lays_it_on_the_claim() -> None:
    ran = _ran(itertools.repeat(1))
    again = "request returned again a value it returned at request.request"
    assert (ran.outcome, ran.refused, ran.broken) == ("refused", again, (again,))
    assert ran.why is not None
    assert (ran.why.check, ran.why.tool) == ("minted", "request")
    blamed = "request returned twice a value the library says it mints: its declaration"
    assert blame(ran, MINTED, proven=True) == blamed
    # Unenforced, the break is recorded and the run goes on; two values break nothing.
    ran = _ran(itertools.repeat(1), enforce=False)
    assert (ran.outcome, ran.broken) == ("returned", (again,))
    assert _ran(itertools.count()).ok


def test_a_value_is_returned_again_at_its_own_field_alone_and_read_as_json_is() -> None:
    fields = {"id": {}, "at": {"type": "object", "properties": {"id": {}}, "required": ["id"]}}
    contract = _tools(_spec("make", {}, fields), make=["id", "at.id"])["make"]
    met: set[Any] = set()
    assert contract.returned_again({"id": 1, "at": {"id": 2}}, met) is None
    assert contract.returned_again({"id": 2, "at": {"id": 1}}, met) is None
    # JSON tells `true` from `1`, which Python's equality does not, and holds `1.0` to be `1`.
    assert contract.returned_again({"id": True, "at": {"id": [1]}}, met) is None
    again = "make returned again a value it returned at make."
    assert contract.returned_again({"id": 3, "at": {"id": [1.0]}}, met) == f"{again}at.id"
    assert contract.returned_again({"id": 3, "at": {"id": 4}}, met) == f"{again}id"
    # Of two fields returned again, the first the library names.
    assert contract.returned_again({"id": 1, "at": {"id": 2}}, met) == f"{again}id"
    # A run whose contracts are not enforced goes on with a result lacking the field.
    assert contract.returned_again({"id": 5}, met) is None
    assert contract.returned_again("no record", met) is None
    # What it lacks is no value two calls gave, and the field after it is read.
    assert contract.returned_again({"at": {"id": 6}}, met) is None
    assert contract.returned_again({"at": {"id": 6}}, met) == f"{again}at.id"


def test_a_proxy_refuses_a_value_returned_again_to_anyone() -> None:
    gate = Gate(MINTED, [Monitor(ONCE)], [])
    for value in ("r1", "r2"):
        assert gate.before("request", {"door": "d1"}) is None
        assert gate.after("request", {"request": value}, {"door": "d1"}) is None
    assert gate.before("request", {"door": "d1"}) is None
    again = "request returned again a value it returned at request.request"
    assert gate.after("request", {"request": "r1"}, {"door": "d1"}) == again
