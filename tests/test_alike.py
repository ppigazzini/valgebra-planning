"""A program names each choice among a task's inputs that nothing it is held to makes.

The oracle writes the other program as text, reads it and verifies it, so it asks a whole walk of
each exchange where the package may ask none.
"""

from __future__ import annotations

import itertools
import json
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import _alike, critic, meaning
from valgebra_planning.cli import main
from valgebra_planning.contracts import Contract, Task, inside, read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.flows import Flow, read_flow
from valgebra_planning.library import Library, read_library
from valgebra_planning.meaning import findings
from valgebra_planning.planner import plan
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import Call, render
from valgebra_planning.verify import Verification, WalkError, verify

#: Two inputs, and where a program gives one for the other.
_Choice = tuple[str, str, str]
DAY = {"type": "string", "format": "date"}
KWH = {"type": "object", "properties": {"kwh": {"type": "number"}}, "required": ["kwh"]}


def _tool(name: str, takes: dict[str, Any], gives: dict[str, Any] = KWH) -> Contract:
    schema = {"type": "object", "properties": takes, "required": [*takes]}
    return read_contract(
        {"name": name, "inputSchema": schema, "outputSchema": gives}
        | {"annotations": {"readOnlyHint": True}}
    )


def _only(tool: str, argument: str, *sources: str) -> Flow:
    return read_flow(
        {
            "name": f"{argument} is its own",
            "sources": [*sources],
            "only": True,
            "sink": {"tool": tool, "argument": argument},
        }
    )


TOTALS = {"totals": _tool("totals", {"since": DAY, "until": DAY})}
PERIOD = read_task("totals between two dates", {"since": DAY, "until": DAY}, KWH)
EXCHANGED = "alike: since and until are proven exchanged, at {} and {}"


def _unread(other: str, one: str, at: str = "totals.since or totals.until") -> str:
    return f"alike: {other}, passed to no call, is proven in place of {one} at {at}"


@pytest.mark.parametrize(
    ("since", "until", "note"),
    [
        ("since", "until", EXCHANGED.format("totals.since", "totals.until")),
        ("until", "since", EXCHANGED.format("totals.until", "totals.since")),
        ("since", "since", _unread("until", "since")),
        ("until", "until", _unread("since", "until")),
    ],
)
def test_two_dates_are_named_until_a_rule_for_each_settles_them(
    since: str, until: str, note: str
) -> None:
    source = f"c1 = totals(since={since}, until={until})\nreturn c1"
    checked = critique(source, TOTALS, PERIOD)
    assert (checked.accepted, checked.notes) == (True, (note,))
    rules = [_only("totals", "since", "since"), _only("totals", "until", "until")]
    checked = critique(source, TOTALS, PERIOD, flows=rules)
    assert checked.accepted is ((since, until) == ("since", "until"))
    assert not [each for each in checked.notes if each.startswith("alike")]


def test_a_rule_for_one_date_leaves_the_other_named() -> None:
    """The rule parts the two exchanged, and the date given twice still hides the one not read."""
    rules = [_only("totals", "since", "since")]
    notes = {
        until: critique(
            f"c1 = totals(since=since, until={until})\nreturn c1", TOTALS, PERIOD, flows=rules
        ).notes
        for until in ("since", "until")
    }
    assert notes == {"since": (_unread("until", "since", "totals.until"),), "until": ()}


NAME, NARROW = {"enum": ["a", "b", "c", "d"]}, {"enum": ["a", "b"]}
MADE = {"type": "object", "properties": {"id": NAME, "ok": {"type": "boolean"}}}
DRAWN = {
    "ask": _tool("ask", {"x": NAME}, MADE | {"required": ["id", "ok"]}),
    "pair": _tool("pair", {"x": NAME, "y": NAME}, MADE | {"required": ["id", "ok"]}),
    "near": _tool("near", {"x": NARROW}, MADE | {"required": ["id", "ok"]}),
}
HELD = {"p": NAME, "q": NAME, "r": NAME, "n": NARROW, "xs": {"type": "array", "items": NAME}}


@st.composite
def _drawn(draw: st.DrawFn) -> tuple[str, Task, tuple[Policy, ...], tuple[Flow, ...], bool]:
    """Draw a program over inputs of one set and a narrower one, and what it is held to."""
    inputs = draw(st.lists(st.sampled_from(["p", "q", "r", "n"]), min_size=2, unique=True))
    lines: list[str] = []
    numbered = itertools.count(1)

    def call(indent: str, *more: str) -> str:
        tool = draw(st.sampled_from([*DRAWN]))
        made, held = f"c{next(numbered)}", [*inputs, *inputs, *more]
        passed = ", ".join(
            f"{slot.path[0]}={draw(st.sampled_from(held))}" for slot in DRAWN[tool].arguments
        )
        written = f"{made} = {tool}({passed})"
        if draw(st.integers(0, 3)):
            lines.append(indent + written)
        else:
            stopped = draw(st.sampled_from(held))
            lines.extend(
                f"{indent}{line}"
                for line in ("try:", f"    {written}", "except ToolError:", f"    stop({stopped})")
            )
        return made

    if draw(st.booleans()):
        lines.append("for each in xs:")
        call("    ", "each")
    made = call("")
    if draw(st.booleans()):
        tested = draw(st.sampled_from([*inputs, f"{made}.id"]))
        lines.append(f"if {tested} in ('a', 'b'):")
        again = call("    ", f"{made}.id")
        lines += [f"    return {again}.id", "else:", f"    stop({tested})"]
    else:
        again = call("", f"{made}.id")
        lines.append(f"return {draw(st.sampled_from([f'{again}.id', *inputs]))}")
    reads = draw(st.lists(st.sampled_from(inputs), max_size=1))
    stops = dict.fromkeys(draw(st.lists(st.sampled_from(inputs), unique=True)), NAME)
    task = read_task(
        "drawn", {name: HELD[name] for name in [*inputs, "xs"]}, NAME, reads=reads, stops=stops
    )
    steps = [
        {"from": "s", "tool": draw(st.sampled_from([*DRAWN])), "to": "t"},
        {"from": "s", "tool": draw(st.sampled_from([*DRAWN])), "to": "bad"},
    ]
    policy = {"name": "drawn", "initial": "s", "bad": ["bad"], "per": "x", "transitions": steps}
    policies = (
        (read_policy(policy),)
        if draw(st.booleans()) and steps[0]["tool"] != steps[1]["tool"]
        else ()
    )
    flows = tuple(
        read_flow(
            {
                "name": f"rule {at}",
                "sources": draw(st.lists(st.sampled_from(inputs), min_size=1, unique=True)),
                "only": draw(st.booleans()),
                "sink": {"tool": "pair", "argument": argument},
            }
        )
        for at, argument in enumerate(draw(st.lists(st.sampled_from("xy"), unique=True)))
    )
    return "\n".join(lines), task, policies, flows, draw(st.booleans())


def _renamed(source: str, one: str, other: str) -> str:
    names = {one: other, other: one}
    return re.sub(rf"\b({one}|{other})\b", lambda found: names[found[0]], source)


@settings(deadline=None)
@given(drawn=_drawn())
def test_the_choices_named_are_those_a_walk_of_each_other_program_proves(
    drawn: tuple[str, Task, tuple[Policy, ...], tuple[Flow, ...], bool],
) -> None:
    source, task, policies, flows, errors = drawn

    def walked(text: str) -> Verification:
        program = read_program(text, task.held)
        return verify(program, DRAWN, task, policies=policies, flows=flows, errors=errors)

    held = walked(source)

    def holds(text: str) -> bool:
        found = walked(text)
        left = {(gap.where, gap.tolerated) for gap in found.gaps}
        left -= {(gap.where, gap.tolerated) for gap in held.gaps}
        return found.verified and found.returns == held.returns and not left

    checked = critique(source, DRAWN, task, policies=policies, flows=flows, errors=errors)
    notes = [each for each in checked.notes if each.startswith("alike: ")]
    if not held.verified:
        assert notes == []
        return
    assert set(_told(notes)) == {
        *_unpassed(source, task, holds),
        *_exchanges(source, task, holds),
    }


def _places(source: str, task: Task) -> dict[str, dict[str, None]]:
    """Return the arguments the text passes each input to, in the order it does."""
    places: dict[str, dict[str, None]] = {name: {} for name in task.held if name != "xs"}
    for tool, passed in re.findall(r"(\w+)\((\w+=[^)]*)\)", source):
        for argument, name in re.findall(r"(\w+)=([\w.]+)", passed):
            if name in places:
                places[name][f"{tool}.{argument}"] = None
    return places


def _unpassed(source: str, task: Task, holds: Callable[[str], bool]) -> Iterable[_Choice]:
    places = _places(source, task)
    for one, other in itertools.product(places, places):
        if not places[one] or places[other]:
            continue
        alone = [
            at
            for at in places[one]
            if len(places[one]) > 1 and holds(_given(source, at, one, other))
        ]
        if alone:
            yield other, one, " or ".join(alone)
        elif holds(_renamed(source, one, other)):
            yield other, one, " and ".join(places[one])


def _exchanges(source: str, task: Task, holds: Callable[[str], bool]) -> Iterable[_Choice]:
    passed = [name for name, at in _places(source, task).items() if at]
    for one, other in itertools.combinations(passed, 2):
        if holds(_renamed(source, one, other)):
            yield one, other, ""
            continue
        for line in source.splitlines():
            changed = source.replace(line, _renamed(line, one, other))
            if _passing(line, one) and _passing(line, other) and holds(changed):
                yield one, other, line.partition("(")[0].split()[-1]


def _passing(line: str, name: str) -> bool:
    return bool(re.search(rf"={name}\b(?!\.)", line)) and "(" in line


def _given(source: str, at: str, one: str, other: str) -> str:
    tool, _, argument = at.partition(".")
    return re.sub(
        rf"(?<= = ){tool}\([^)]*\)",
        lambda call: re.sub(rf"\b{argument}={one}\b", f"{argument}={other}", call[0]),
        source,
    )


def _told(notes: Iterable[str]) -> Iterable[_Choice]:
    """Read each note back into the choices it names."""
    for note in notes:
        said = note.removeprefix("alike: ")
        if found := re.fullmatch(
            r"(.+), passed to no call, (?:is|are) proven in place of (\w) at (.+)", said
        ):
            for other in re.split(r", | and ", found[1]):
                yield other, found[2], found[3]
        elif found := re.fullmatch(r"(\w) and (\w) are proven exchanged, at .+", said):
            yield found[1], found[2], ""
        else:
            found = re.fullmatch(r"(\w) and (\w) are proven exchanged, in (\w+) alone", said)
            assert found is not None, note
            yield found[1], found[2], found[3]


PAIR_HELD = {"p": NAME, "q": NAME, "r": NAME}
PAIR = read_task("a pair", PAIR_HELD, NAME)


@pytest.mark.parametrize(
    "source",
    [
        "p = ask(x=p)\nc2 = pair(x=p.id, y=q)\nreturn c2.id",
        "c1 = ask(x=p)\ntry:\n    q = ask(x=q)\nexcept ToolError:\n    stop(p)\nreturn q.id",
    ],
)
def test_an_input_whose_name_is_bound_anew_is_exchanged_with_none(source: str) -> None:
    """Past the call that binds it, the name is the result's, and an exchange would read that."""
    notes = critique(source, DRAWN, PAIR).notes
    assert not [note for note in notes if "exchanged" in note]


def test_a_loop_s_item_named_as_an_input_is_exchanged_with_none() -> None:
    task = read_task("a loop", HELD, NAME)
    looped = "for {0} in xs:\n    c1 = ask(x={0})\nc2 = pair(x=p, y=q)\nreturn c2.id"
    for item, named in (("each", True), ("r", False)):
        notes = critique(looped.format(item), DRAWN, task).notes
        assert "alike: p and q are proven exchanged, at pair.x and pair.y" in notes
        assert any(re.search(r"\br\b", note) for note in notes) is named


def test_inputs_passed_to_no_call_share_a_note_at_the_places_they_share() -> None:
    held = dict.fromkeys(("p", "q", "r"), NAME) | {"n": NARROW}
    task = read_task("one of four", held, NAME)
    checked = critique("c1 = ask(x=p)\nreturn c1.id", DRAWN, task)
    assert checked.notes == (
        "alike: q, r and n, passed to no call, are proven in place of p at ask.x",
    )
    # The set `near` takes holds two names, and of the four inputs only `n` lies inside it.
    assert critique("c1 = near(x=n)\nreturn c1.id", DRAWN, task).notes == ()


def test_a_program_with_a_link_unproven_names_no_choice() -> None:
    source = "c1 = near(x=p)\nreturn c1.id"
    checked = critique(source, DRAWN, PAIR)
    assert not checked.verified
    assert not [note for note in checked.notes if note.startswith("alike")]


def test_a_program_longer_to_walk_than_the_bound_is_not_proven_in_its_place() -> None:
    program = read_program("c1 = ask(x=p)\nreturn c1.id", PAIR.held)
    checked = verify(program, DRAWN, PAIR)
    long = mock.Mock(side_effect=WalkError(1, 9))
    assert not _alike.proven_as(checked, long, program)
    assert _alike.proven_as(checked, lambda _: checked, program)


def test_a_symmetry_is_asked_of_no_walk() -> None:
    """The task holds both dates alike and no rule names one, so no second program is walked."""
    source = "c1 = totals(since=since, until=until)\nreturn c1"
    with mock.patch.object(critic, "verify", side_effect=verify) as walked:
        assert critique(source, TOTALS, PERIOD).notes
    assert walked.call_count == 1
    with mock.patch.object(critic, "verify", side_effect=verify) as walked:
        assert critique("c1 = ask(x=p)\nreturn c1.id", DRAWN, PAIR).notes
    assert walked.call_count == 1
    apart = read_task("one date read", {"since": DAY, "until": DAY}, KWH, reads=["since"])
    with mock.patch.object(critic, "verify", side_effect=verify) as walked:
        assert critique(source, TOTALS, apart).notes
    assert walked.call_count == 2
    both = [_only("totals", "since", "since", "until")]
    with mock.patch.object(critic, "verify", side_effect=verify) as walked:
        assert critique(source, TOTALS, PERIOD, flows=both).notes
    assert walked.call_count == 1


def test_an_input_proven_only_at_every_place_together_is_named_at_them_all() -> None:
    """The policy asks for a call on the name paired, so `q` at one place alone breaks it."""
    policy = read_policy(
        {
            "name": "asked before it is paired",
            "initial": "unasked",
            "bad": ["bad"],
            "per": "x",
            "transitions": [
                {"from": "unasked", "tool": "ask", "to": "asked"},
                {"from": "unasked", "tool": "near", "to": "bad"},
            ],
        }
    )
    task = read_task("asked, then near", {"p": NARROW, "q": NARROW}, NAME)
    source = "c1 = ask(x=p)\nc2 = near(x=p)\nreturn c2.id"
    checked = critique(source, DRAWN, task, policies=[policy])
    assert checked.accepted
    assert checked.notes == (_unread("q", "p", "ask.x and near.x"),)


def test_the_inputs_inside_a_set_are_asked_of_once() -> None:
    task = read_task("two sets", {"p": NAME, "n": NARROW}, NAME)
    near = DRAWN["near"].argument("x").values
    assert task.inside(near) == {"n"}
    assert task.inside(near) is task.inside(near)


def _library(where: Path, **more: Any) -> Library:
    days = {"since": DAY, "until": DAY}
    schema = {"type": "object", "properties": days, "required": [*days]}
    tool = {"name": "totals", "inputSchema": schema, "outputSchema": KWH}
    held = {"flows": [rule["name"] for rule in more.get("flows", ())]}
    task = {"name": "a period", "inputs": days, "goal": KWH} | held | more.pop("task", {})
    written = {"tools": [tool], "tasks": [task]} | more
    for key, entries in written.items():
        (where / f"{key}.json").write_text(json.dumps({key: entries}), encoding="utf-8")
    return read_library(where)


def _ruled(argument: str) -> dict[str, Any]:
    sink = {"tool": "totals", "argument": argument}
    return {"name": f"its {argument}", "sources": [argument], "only": True, "sink": sink}


def test_a_plan_names_the_choice_it_made(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The plan gives the period's first day twice, and says which date it left unread."""
    library = _library(tmp_path)
    found = plan(library.tools, library.problems[0].task)
    assert found.program is not None
    assert render(found.program) == "c1 = totals(since=since, until=since)\nreturn c1"
    note = _unread("until", "since")
    assert (found.alike, found.assumed) == ((note.removeprefix("alike: "),), ())
    assert main(["plan", str(tmp_path)]) == 0
    assert note in capsys.readouterr().out.splitlines()
    assert main(["plan", str(tmp_path), "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["alike"] == [note.removeprefix("alike: ")]


def test_a_plan_a_rule_for_each_date_settles_names_none(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _library(tmp_path, flows=[_ruled("since"), _ruled("until")])
    assert main(["plan", str(tmp_path), "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)
    assert row["program"] == "c1 = totals(since=since, until=until)\nreturn c1"
    assert "alike" not in row


ALIKE = "{} since or until alike, and no flow rule of the task says which each is given"
BOTH = ALIKE.format("totals.since and totals.until take")


@pytest.mark.parametrize(
    ("more", "said"),
    [
        ({}, [BOTH]),
        ({"flows": [_ruled("since")]}, [ALIKE.format("totals.until takes")]),
        ({"flows": [_ruled("since"), _ruled("until")]}, []),
        # A rule on the values a source may give, which every date keeps, settles nothing.
        ({"flows": [_ruled("since") | {"endorsed": DAY}]}, [BOTH]),
        ({"flows": [_ruled("since") | {"only": False}]}, [ALIKE.format("totals.until takes")]),
        ({"task": {"constants": {"totals": {"since": "2026-12-01"}}}}, []),
        ({"task": {"inputs": {"since": DAY}}}, []),
        ({"task": {"inputs": {"since": DAY, "until": {"type": "integer"}}}}, []),
    ],
    ids=["none", "one", "each", "endorsed", "barred", "constant", "one-input", "two-sets"],
)
def test_check_notes_two_arguments_that_take_the_same_inputs(
    tmp_path: Path, more: dict[str, Any], said: list[str]
) -> None:
    noted = [f for f in findings(_library(tmp_path, **more)) if f.where == "task a period"]
    assert [each.finding for each in noted] == said
    assert {each.certainty for each in noted} <= {"proven"}


PLACED = {"x": NAME, "y": NAME}
TWO, ONE = ({"type": "object", "properties": each} for each in (PLACED, {"x": NAME}))


def _taking(where: Path, tools: dict[str, Any], *tasks: dict[str, Any]) -> Library:
    """Return a library of the tools these input schemas make, a task holding each of ``tasks``."""
    written = [{"name": name, "inputSchema": schema} for name, schema in tools.items()]
    held = [{"name": f"task {at}", "goal": NAME, "inputs": one} for at, one in enumerate(tasks)]
    return _library(where, tools=written, tasks=held)


def test_check_notes_each_task_and_tool_past_one_with_nothing_alike(tmp_path: Path) -> None:
    """The inputs are named as the task writes them, those of one set not first."""
    tools = {"a": ONE, "b": {"type": "object", "properties": {"x": NAME, "y": {"type": "integer"}}}}
    held = {"p": NAME, "n": NARROW, "q": NAME}
    library = _taking(tmp_path, tools | {"c": TWO, "d": TWO}, {"p": NAME}, held, held)
    noted = [(f.where, f.finding) for f in findings(library) if "alike" in f.finding]
    ending = "take p or n or q alike, and no flow rule of the task says which each is given"
    said = [f"{tool}.x and {tool}.y {ending}" for tool in "cd"]
    assert noted == [(f"task task {at}", each) for at in (1, 2) for each in said]


@pytest.mark.parametrize(
    ("held", "tools", "asked"),
    [
        # Two inputs of one set are asked of an argument as one, and the third, alone, after them.
        ({"n": NARROW, "p": NAME, "q": NAME}, {"c": TWO}, [NAME, NARROW] * 2),
        # An argument that takes neither of the two can be left one input at the most.
        ({"n": NARROW, "p": DAY, "q": DAY}, {"c": TWO}, [DAY] * 2),
        ({"n": NARROW, "m": DAY}, {"c": TWO}, [NARROW, DAY] * 2),
        ({"p": NAME}, {"c": TWO}, []),
        ({"p": NAME, "q": NAME}, {"a": ONE}, []),
    ],
    ids=["one set", "taken by none", "of two sets", "one input", "one argument"],
)
def test_an_argument_is_asked_of_the_sets_that_may_make_two(
    tmp_path: Path, held: dict[str, Any], tools: dict[str, Any], asked: list[dict[str, Any]]
) -> None:
    library = _taking(tmp_path, tools, held)
    written = {slots[0].values: held[name] for name, slots in library.problems[0].task.held.items()}
    with mock.patch.object(meaning, "inside", side_effect=inside) as asking:
        meaning._untold(library)
    assert [written[one] for (one, _), _ in asking.call_args_list] == asked


NESTED = """\
try:
    c1 = pair(x=p, y=q)
except ToolError:
    c2 = ask(x=q)
    if p in ('a',):
        c3 = near(x=p)
        return q
    else:
        for each in xs:
            c4 = pair(x=q, y=p)
        try:
            c5 = ask(x=p)
        except ToolError:
            stop(q)
        return c5.id
for item in p:
    c6 = ask(x=q)
if q in ('b',):
    c7 = pair(x=p, y=p)
    return p
else:
    c8 = ask(x=q)
    stop(p)"""


def test_a_program_is_rewritten_as_its_text_is() -> None:
    held = frozenset({"p", "q", "xs"})
    program = read_program(NESTED, held)
    assert _alike._exchanged(program, "p", "q") == read_program(_renamed(NESTED, "p", "q"), held)
    # One argument of a tool is given the other input at each call to it, wherever it stands.
    given = NESTED.replace("ask(x=p)", "ask(x=q)")
    assert _alike._at(program, "ask.x", "p", "q") == read_program(given, held)
    given = NESTED.replace("pair(x=p", "pair(x=q")
    assert _alike._at(program, "pair.x", "p", "q") == read_program(given, held)
    calls, tested, bound = list[Call](), set[str](), set[str]()
    _alike._gathered(program, calls, tested, bound)
    named = {call.result: call for call in calls}
    assert sorted(named) == [f"c{at}" for at in range(1, 9)]
    assert (tested, bound) == ({"p", "q"}, {*named, "each", "item"})
    alone = NESTED.replace("pair(x=q, y=p)", "pair(x=p, y=q)")
    assert _alike._exchanged(program, "p", "q", only=named["c4"]) == read_program(alone, held)


SPLIT = "if {0} in ('a', 'b'):\n    c1 = near(x={0})\n    return c1.id\nelse:\n    stop({0})"


@pytest.mark.parametrize(
    ("tolerated", "named"), [(("p", "q"), "q"), (("p", "r"), "r"), (("p",), "")]
)
def test_an_input_the_task_tolerates_no_stop_on_is_proven_in_place_of_none(
    tolerated: tuple[str, ...], named: str
) -> None:
    """The program stops as the task tolerates, and on another input it would stop on, not."""
    task = read_task("split", PAIR_HELD, NAME, stops=dict.fromkeys(tolerated, NAME))
    checked = critique(SPLIT.format("p"), DRAWN, task)
    assert checked.weak
    notes = [note for note in checked.notes if note.startswith("alike")]
    assert notes == [_unread(named, "p", "near.x")] * bool(named)


def test_a_program_that_stops_nowhere_names_no_input_it_would_stop_on() -> None:
    held = {"n": NARROW, "m": NARROW, "p": NAME}
    task = read_task("split", held, NAME, stops=dict.fromkeys(held, NAME))
    checked = critique(SPLIT.format("n"), DRAWN, task)
    assert (checked.accepted, critique(SPLIT.format("p"), DRAWN, task).weak) == (True, True)
    assert checked.notes[-1] == _unread("m", "n", "near.x")


def test_a_call_is_named_as_a_program_writes_its_tool() -> None:
    """A rule parts the two at one tool, so they are exchanged in a call to the other alone."""
    tools = {name: _tool(name, {"x": NAME, "y": NAME}, MADE) for name in ("pair", "to-pair")}
    sink = {"tool": "pair", "argument": "x"}
    rule = read_flow({"name": "its x", "sources": ["p"], "only": True, "sink": sink})
    task = read_task("two pairs", {"p": NAME, "q": NAME}, MADE)
    source = "c1 = pair(x=p, y=q)\nc2 = to_pair(x=p, y=q)\nreturn c2"
    checked = critique(source, tools, task, flows=[rule])
    assert checked.notes == ("alike: p and q are proven exchanged, in to_pair alone",)


def test_inputs_of_sets_apart_are_named_where_one_argument_takes_both() -> None:
    """No set tells a topic from a place where the tool takes any text for each."""
    text = {"type": "string"}
    tools = {"find": _tool("find", {"about": text, "near": text}, MADE)}
    task = read_task("find", {"topic": NARROW, "town": {"enum": ["x", "y"]}}, MADE)
    checked = critique("c1 = find(about=topic, near=town)\nreturn c1", tools, task)
    assert checked.notes == (
        "alike: topic and town are proven exchanged, at find.about and find.near",
    )
    checked = critique("c1 = find(about=topic, near=topic)\nreturn c1", tools, task)
    assert checked.notes == (_unread("town", "topic", "find.about or find.near"),)


BOX = MADE | {"required": ["id"]}
LINE = {"type": "integer"}
APART = {
    "both": _tool("both", {"x": NAME, "y": NARROW, "z": LINE}, MADE | {"required": ["id"]}),
    **DRAWN,
}


HALF = "ask(x=n)\nc2 = near(x=n)\nc3 = pair(x=p, y=p)"


@pytest.mark.parametrize(
    ("source", "inputs", "walks"),
    [
        # Neither input lies in the argument taking the other, or one of them alone does.
        ("both(x=p, y=n, z=1)", {"p": NAME, "n": NARROW}, 1),
        ("both(x=p, y=n, z=1)", {"n": NARROW, "p": NAME}, 1),
        ("both(x=p, y='a', z=i)", {"p": NAME, "i": LINE}, 1),
        # One passed to no call fits one of two places, and is asked of there alone.
        ("both(x=n, y=n, z=1)", {"n": NARROW, "p": NAME}, 2),
        ("both(x=n, y=n, z=1)", {"n": NARROW, "i": LINE}, 1),
        # The whole of an input stands for no field of another.
        ("ask(x=b.id)", {"b": BOX, "n": NARROW}, 1),
        # Of two alike and one apart, the exchange of the two is asked once: the task reads one.
        ("pair(x=p, y=q)", {"p": NAME, "q": {"enum": ["d", "c", "b", "a"]}, "i": LINE}, 2),
        # One of two passed fits one place of the other and not all, whichever the task holds first.
        (HALF, {"p": NAME, "n": NARROW}, 1),
        (HALF, {"n": NARROW, "p": NAME}, 1),
        # Nor does it fit there in the one call taking both.
        ("ask(x=n)\nc2 = both(x=p, y=n, z=1)", {"p": NAME, "n": NARROW}, 1),
        ("ask(x=n)\nc2 = both(x=p, y=n, z=1)", {"n": NARROW, "p": NAME}, 1),
    ],
)
def test_a_program_is_walked_again_only_where_the_sets_let_an_input_in(
    source: str, inputs: dict[str, Any], walks: int
) -> None:
    task = read_task("walked", inputs, NAME)
    with mock.patch.object(critic, "verify", side_effect=verify) as walked:
        assert critique(f"c1 = {source}\nreturn c1.id", APART, task).accepted
    assert walked.call_count == walks


@pytest.mark.parametrize("order", ["np", "pn"])
def test_a_call_exchanges_what_its_own_arguments_take(order: str) -> None:
    """The set of ``p`` lies in no argument of `near`, and in both of the pair that takes it."""
    task = read_task("a pair", {name: {"n": NARROW, "p": NAME}[name] for name in order}, NAME)
    checked = critique("c1 = near(x=n)\nc2 = pair(x=n, y=p)\nreturn c2.id", DRAWN, task)
    named = " and ".join(order)
    assert checked.notes == (f"alike: {named} are proven exchanged, in pair alone",)


TESTED = """\
c1 = ask(x=n)
if q in ('a', 'b'):
    c2 = {}
    return c2.id
else:
    stop(q)"""


@pytest.mark.parametrize(
    ("then", "note"),
    [
        # The set of q lies in no set `near` takes, and what the test leaves of it does.
        ("near(x=n)", _unread("q", "n", "ask.x or near.x")),
        ("both(x=q, y=n, z=1)", "alike: n and q are proven exchanged, in both alone"),
        (
            "both(x=n, y=q, z=1)",
            "alike: n and q are proven exchanged, at ask.x, both.x and both.y",
        ),
    ],
)
def test_an_input_a_test_narrows_is_proven_past_it(then: str, note: str) -> None:
    held = {"n": NARROW, "q": NAME}
    task = read_task("tested", held, NAME, stops=dict.fromkeys(held, NAME))
    assert note in critique(TESTED.format(then), APART, task).notes
    # Named in the order the task holds them, whichever of the two is tested.
    held = {"q": NAME, "n": NARROW}
    task = read_task("tested", held, NAME, stops=dict.fromkeys(held, NAME))
    note = note.replace("n and q", "q and n").replace(
        "ask.x, both.x and both.y", "both.y, ask.x and both.x"
    )
    assert note in critique(TESTED.format(then), APART, task).notes


def test_a_test_alone_lets_an_input_stand_where_neither_set_does() -> None:
    """The set of ``q`` lies in no set the program gives ``n`` to, and past its test it does."""
    task = read_task("tested", {"n": NARROW, "q": NAME}, NAME, stops={"q": NAME})
    source = TESTED.replace("ask", "near").format("both(x='a', y=n, z=1)")
    assert critique(source, APART, task).notes[-1] == _unread("q", "n", "both.y")


@pytest.mark.parametrize(
    ("rule", "named"),
    [
        (_only("ask", "x", "p"), False),
        (_only("ask", "x", "p", "q"), True),
        (_only("ask", "x", "q", "r", "p"), True),
        (_only("near", "x", "p"), True),
    ],
)
def test_a_rule_naming_one_input_parts_it_from_another_at_its_one_place(
    rule: Flow, *, named: bool
) -> None:
    """A rule of a tool the program never calls names one of the two, and parts neither."""
    task = read_task("a name", {"p": NAME, "q": NAME}, NAME)
    ruled = critique("c1 = ask(x=p)\nreturn c1.id", DRAWN, task, flows=[rule])
    assert ruled.accepted
    assert ruled.notes == ((_unread("q", "p", "ask.x"),) if named else ())


def test_a_test_exchanged_with_its_input_narrows_the_other() -> None:
    """Neither set lies in the other nor in what `near` takes, and the test leaves both inside."""
    held = {"m": {"enum": ["a", "b", "z"]}, "q": NAME}
    task = read_task("tested", held, NAME, stops=held)
    assert critique(SPLIT.format("m"), DRAWN, task).notes[-1] == _unread("q", "m", "near.x")


def test_an_input_no_value_of_which_meets_the_test_is_in_place_of_none() -> None:
    """An array is no name, so the program testing it returns on none, every link proven."""
    task = read_task("listed", {"q": NAME, "xs": HELD["xs"]}, NAME)
    source = "if {0} in ('a', 'b'):\n    c1 = near(x={0})\n    return c1.id\nelse:\n    stop({0})"
    listed = critique(source.format("xs"), DRAWN, task)
    assert (listed.verified, listed.verification.returns) == (True, ())
    checked = critique(source.format("q"), DRAWN, task)
    assert checked.verified
    assert not [note for note in checked.notes if note.startswith("alike")]


def test_an_input_fitting_one_place_alone_is_not_walked_in_every_place() -> None:
    sink = {"tool": "both", "argument": "x"}
    rule = read_flow({"name": "its own", "sources": ["n"], "only": True, "sink": sink})
    task = read_task("both", {"n": NARROW, "p": NAME}, NAME)
    with mock.patch.object(critic, "verify", side_effect=verify) as walked:
        source = "c1 = both(x=n, y=n, z=1)\nreturn c1.id"
        assert critique(source, APART, task, flows=[rule]).notes == ()
    assert walked.call_count == 2


def test_a_program_that_would_stop_with_another_input_does_not_name_it() -> None:
    """Every link of the other is proven too, and it stops where this one never does."""
    source = "if {0} in ('a', 'b'):\n    c1 = ask(x={0})\n    return c1.id\nelse:\n    stop({0})"
    held = {"n": NARROW, "p": NAME}
    task = read_task("stopping", held, NAME, stops=dict.fromkeys(held, NAME))
    other = critique(source.format("p"), DRAWN, task)
    assert (other.accepted, other.weak) == (False, True)
    checked = critique(source.format("n"), DRAWN, task)
    assert checked.accepted
    assert not [note for note in checked.notes if note.startswith("alike")]


def test_a_field_of_an_input_is_exchanged_for_the_same_field_of_another() -> None:
    task = read_task("boxes", {"p": BOX, "q": BOX, "n": NARROW}, NAME)
    checked = critique("c1 = ask(x=p.id)\nreturn c1.id", DRAWN, task)
    assert checked.notes == (_unread("q", "p", "ask.x"),)
    sink = {"tool": "ask", "argument": "x"}
    rule = read_flow({"name": "its own", "sources": ["p"], "only": True, "sink": sink})
    checked = critique(
        "c1 = ask(x=p.id)\nc2 = pair(x=p.id, y=q.id)\nreturn c2.id", DRAWN, task, flows=[rule]
    )
    assert checked.notes == ("alike: p and q are proven exchanged, in pair alone",)


@pytest.mark.parametrize(
    ("rule", "barred"),
    [
        ({"only": True}, {"until", "third"}),
        ({"only": False}, {"since"}),
        ({"only": True, "endorsed": DAY}, set()),
        ({"only": False, "endorsed": {"const": "2026-12-01"}}, {"since"}),
    ],
)
def test_a_rule_bars_the_inputs_it_holds_from_its_sink(
    rule: dict[str, Any], barred: set[str]
) -> None:
    flow, day = read_flow(_ruled("since") | rule), PERIOD.held["since"][0].values
    assert {name for name in ("since", "until", "third") if flow.bars(name, day)} == barred


def test_a_task_of_one_input_is_asked_for_no_exchange() -> None:
    task = read_task("a day", {"since": DAY}, KWH)
    with mock.patch.object(critic, "exchangeable", side_effect=AssertionError):
        checked = critique("c1 = totals(since=since, until=since)\nreturn c1", TOTALS, task)
    assert checked.accepted
