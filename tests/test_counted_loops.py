"""A loop over `range` runs its body a number of times the program writes: a poll with an end."""

from __future__ import annotations

import itertools
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning import critic
from valgebra_planning.contracts import Contract, read_contract, read_task
from valgebra_planning.critic import MAX_ROUNDS, Critique, ProgramError, critique, read_program
from valgebra_planning.flows import read_flow
from valgebra_planning.policy import Policy, read_policy
from valgebra_planning.program import Block, For, Ref, alias, counting, render, steps
from valgebra_planning.run import Run, run
from valgebra_planning.verify import verify

COMMAND = {"type": "string", "pattern": "^cmd_"}
STATUSES = ["arrived", "blocked", "moving"]
READS, AGAIN = {"readOnlyHint": True}, {"idempotentHint": True}


def _record(properties: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": properties, "required": [*properties]}


def _tool(
    name: str, given: dict[str, Any], returned: dict[str, Any], hints: dict[str, Any] | None = None
) -> Contract:
    return read_contract(
        {
            "name": name,
            "inputSchema": _record(given),
            "outputSchema": _record(returned),
            "annotations": hints or {},
        }
    )


TOOLS = {
    tool.name: tool
    for tool in (
        _tool("navigate", {"place": {"type": "string"}}, {"command_id": COMMAND}),
        _tool("status", {"command_id": COMMAND}, {"status": {"enum": STATUSES}}, READS),
        _tool("cancel", {"command_id": COMMAND}, {"status": {"enum": ["canceled"]}}, AGAIN),
        _tool(
            "page", {"n": {"type": "integer", "minimum": 0, "maximum": 4}}, {"m": {"type": "null"}}
        ),
    )
}
TASK = read_task("go", {"place": {"type": "string"}}, {"enum": ["arrived", "blocked", "canceled"]})


def _poll(times: int) -> str:
    return (
        f"c1 = navigate(place=place)\nfor _ in range({times}):\n"
        "    c2 = status(command_id=c1.command_id)\n"
        "    if c2.status in ('arrived', 'blocked',):\n        return c2.status\n"
        "c3 = cancel(command_id=c1.command_id)\nreturn c3.status\n"
    )


def _at_most(polls: int, per: str | None = None) -> Policy:
    """Return the policy under which the status is read ``polls`` times, and then no more."""
    return read_policy(
        {
            "name": "polls",
            "per": per,
            "initial": "0",
            "bad": ["bad"],
            "transitions": [
                {
                    "from": str(at),
                    "tool": "status",
                    "to": "bad" if at == polls else str(at + 1),
                }
                for at in range(polls + 1)
            ],
        }
    )


def _ran(source: str, answers: list[str], **rules: Any) -> tuple[Run, list[str]]:
    """Return a run whose status reads give ``answers`` in turn, and the tools it called."""
    made: list[str] = []

    def answering(name: str) -> Any:
        def answer(**_: Any) -> Any:
            made.append(name)
            if name == "status":
                return {"status": answers.pop(0)}
            return {"navigate": {"command_id": "cmd_1"}, "cancel": {"status": "canceled"}}[name]

        return answer

    tools = {name: answering(name) for name in TOOLS}
    return run(read_program(source), TOOLS, TASK, {"place": "hall"}, tools, **rules), made


def test_a_poll_that_says_what_follows_its_last_read_is_a_strong_plan() -> None:
    """Each run is one of the finite plans the loop unrolls to, so no fairness is assumed; and a
    poll that leaves the robot under way is told which case it leaves."""
    assert critique(_poll(10), TOOLS, TASK).accepted
    left, _ = _poll(10).split("c3 = ")
    found = critique(left + "stop(c1.command_id)\n", TOOLS, TASK)
    assert found.notes == ("uncovered: c1.command_id (at top)",)


@pytest.mark.parametrize(
    ("answers", "value", "polls"),
    [(["moving"] * 3, "canceled", 3), (["moving", "arrived"], "arrived", 2)],
    ids=["to its count", "to the answer it waits for"],
)
def test_a_run_reads_the_status_as_often_as_the_loop_says(
    answers: list[str], value: str, polls: int
) -> None:
    done, made = _ran(_poll(3), [*answers])
    assert done.value == value
    assert made.count("status") == polls


@pytest.mark.parametrize("polls", range(1, 5))
@pytest.mark.parametrize("times", range(1, 5))
def test_a_policy_that_counts_is_held_by_a_loop_counting_no_further(times: int, polls: int) -> None:
    found = critique(_poll(times), TOOLS, TASK, policies=[_at_most(polls)])
    assert found.accepted is (times <= polls)
    done, _ = _ran(_poll(times), ["moving"] * times, policies=[_at_most(polls)])
    assert bool(done.broken) is (times > polls)


def test_a_second_loop_of_one_count_goes_on_from_where_the_first_left_the_policy() -> None:
    twice = "for _ in range(2):\n    c1 = status(command_id=at)\n" * 2 + "stop(at)\n"
    task = read_task("poll", {"at": COMMAND}, {"type": "null"})
    for polls in (3, 4):
        found = critique(twice, TOOLS, task, policies=[_at_most(polls)])
        assert ("policy polls" in "".join(found.notes)) is (polls == 3)


@pytest.mark.parametrize("per", [None, "command_id"])
def test_a_breach_in_a_later_iteration_names_the_call_that_made_it(per: str | None) -> None:
    """Past a return in the body and past the loop, the call at line 3 broke the policy, from the
    state the iterations before it left."""
    counting_polls = _at_most(2, per)
    held = verify(read_program(_poll(2)), TOOLS, TASK, policies=[counting_polls])
    assert not held.broken
    checked = verify(read_program(_poll(4)), TOOLS, TASK, policies=[counting_polls])
    of = "command_id c1.command_id" if per else ""
    assert {(told.tool, told.line, told.of) for told in checked.broken.values()} == {
        ("status", 3, of)
    }
    assert len(checked.broken) == 2


def test_a_return_is_told_the_call_an_earlier_iteration_broke_a_policy_by() -> None:
    """The iteration that returns makes no call the policy refuses, and the one before it did."""
    policy = read_policy(
        {
            "name": "no cancel",
            "initial": "in",
            "bad": ["out"],
            "transitions": [{"from": "in", "tool": "cancel", "to": "out"}],
        }
    )
    task = read_task("poll", {"at": COMMAND}, {"enum": STATUSES})
    source = (
        "for _ in range(2):\n    c1 = status(command_id=at)\n    if c1.status in ('arrived',):\n"
        "        return c1.status\n    c2 = cancel(command_id=at)\nstop(at)\n"
    )
    checked = verify(read_program(source), TOOLS, task, policies=[policy])
    assert [link.line for link in checked.links if link.verdict != "proven"] == [4, 6]
    assert [(told.tool, told.line) for told in checked.broken.values()] == [("cancel", 5)] * 2


def _round(tail: int, turn: int, pending: int, per: str | None = None) -> Policy:
    """Return a policy each status read steps: ``tail`` states, then ``turn`` in a ring."""
    last = tail + turn - 1
    return read_policy(
        {
            "name": "round",
            "per": per,
            "initial": "0",
            "bad": [],
            "pending": [str(pending)],
            "transitions": [
                {"from": str(at), "tool": "status", "to": str(at + 1 if at < last else tail)}
                for at in range(tail + turn)
            ],
        }
    )


@pytest.mark.parametrize("per", [None, "command_id"], ids=["shared", "an instance a command"])
@pytest.mark.parametrize("ends", [False, True], ids=["runs to its count", "may end at each read"])
def test_a_loop_leaves_the_state_its_count_steps_to(per: str | None, *, ends: bool) -> None:
    """Past the loop a policy is in the one state so many steps lead to, on the way there or round
    a ring; a return in the body is in the one of its own iteration."""
    task = read_task("poll", {"at": COMMAND}, {"enum": STATUSES})
    body = "    c1 = status(command_id=at)\n"
    body += "    if c1.status in ('arrived',):\n        return c1.status\n" if ends else ""
    for tail, turn, times in itertools.product(range(3), range(1, 4), range(1, 9)):
        states, stepped = tail + turn, [0]
        for _ in range(times):
            stepped.append(stepped[-1] + 1 if stepped[-1] < states - 1 else tail)
        # The instance of a value no call took is in the first state, pending or not.
        for pending in range(1 if per else 0, states):
            source = f"for _ in range({times}):\n{body}stop(at)\n"
            policy = _round(tail, turn, pending, per)
            checked = verify(read_program(source), TOOLS, task, policies=[policy])
            links = checked.links
            named = "command_id at" if per else ""
            assert {breach.of for breach in checked.broken.values()} <= {named}
            told = {link.line for link in links if link.verdict != "proven"}
            open_at = {4} if ends and pending in stepped[1:] else set()
            open_at |= {5 if ends else 3} if pending == stepped[-1] else set()
            assert told == open_at, (tail, turn, times, pending)


STATES = ("a", "b", "c", "bad")
STEP = st.tuples(
    st.sampled_from("abc"),
    st.sampled_from(["status", "cancel"]),
    st.sampled_from([None, "arrived", "moving"]),
    st.sampled_from(STATES),
)
#: What one iteration makes, each call named by the loop's nesting and place where it is written
#: out, and whether it may end the run.
BODIES = {
    "poll": "{at}x = status(command_id=c)\n",
    "poll and cancel": "{at}x = status(command_id=c)\n{at}y = cancel(command_id=c)\n",
    "poll or cancel": (
        "{at}x = status(command_id=c)\nif {at}x.status in ('moving',):\n"
        "    {at}y = cancel(command_id=c)\n"
    ),
    "poll until": (
        "{at}x = status(command_id=c)\nif {at}x.status in ('arrived',):\n    return {at}x.status\n"
    ),
}


def _verdicts(source: str, policy: Policy) -> set[str]:
    """Return the verdicts of the policy's links on a program."""
    task = read_task("poll", {"c": COMMAND}, {"enum": ["arrived", "canceled"]})
    links = critique(source, TOOLS, task, policies=[policy]).verification.links
    return {link.verdict for link in links if link.claim.startswith("policy")}


@settings(max_examples=250, deadline=None)
@given(
    steps=st.lists(STEP, min_size=1, max_size=6, unique_by=lambda one: one[:3]),
    pending=st.sampled_from([[], ["b"], ["c"]]),
    body=st.sampled_from(sorted(BODIES)),
    times=st.integers(1, 7),
)
def test_a_counted_loop_is_proven_where_its_body_written_out_as_often_is(
    steps: list[Any], pending: list[str], body: str, times: int
) -> None:
    """The walk steps the loop's iterations and comes back to a start it had, or to none."""
    reached = {"a"}
    while more := {to for at, _, _, to in steps if at in reached} - reached:
        reached |= more
    policy = read_policy(
        {
            "name": "p",
            "initial": "a",
            "bad": ["bad"] if "bad" in reached else [],
            "pending": [state for state in pending if state in reached],
            "transitions": [
                {"from": at, "tool": tool, "to": to}
                | ({"result": _record({"status": {"const": shown}})} if shown else {})
                for at, tool, shown, to in steps
                if at in reached
            ],
        }
    )
    end = "z = cancel(command_id=c)\nreturn z.status\n"
    inside = "".join(f"    {line}\n" for line in BODIES[body].format(at="l").splitlines())
    looped = _verdicts(f"for _ in range({times}):\n{inside}{end}", policy)
    written = "".join(BODIES[body].format(at=f"l{at}") for at in range(times))
    unrolled = _verdicts(written + end, policy)
    assert (looped == {"proven"}) is (unrolled == {"proven"})


PAGED = "for i in range({times}):\n    c = page(n=i)\n{after}stop(x)\n"


@pytest.mark.parametrize(
    ("times", "refuted"),
    [(5, ()), (6, ("5 lies outside",))],
)
def test_the_item_is_each_number_below_the_count(times: int, refuted: tuple[str, ...]) -> None:
    task = read_task("page", {"x": {"type": "string"}}, {"type": "null"})
    notes = critique(PAGED.format(times=times, after=""), TOOLS, task).notes
    assert notes[-1] == "uncovered: x (at top)"
    assert len(notes) == 1 + len(refuted)
    assert all(shown in note for shown, note in zip(refuted, notes, strict=False))


def test_a_return_on_a_number_the_count_does_not_reach_is_unreached() -> None:
    task = read_task("page", {"x": {"type": "string"}}, {"type": "integer"})
    for number, noted in ((3, True), (2, False), (0, False)):
        test = f"    if i in ({number},):\n        return i\n"
        found = critique(
            PAGED.format(times=3, after="").replace("stop", test + "stop"), TOOLS, task
        )
        assert any(note.startswith("unreached: return i") for note in found.notes) is noted


def test_no_two_iterations_hold_one_number() -> None:
    """A page read once is one the loop read, so one read again past it breaks the policy."""
    once = read_policy(
        {
            "name": "each page once",
            "per": "n",
            "initial": "unread",
            "bad": ["again"],
            "transitions": [
                {"from": "unread", "tool": "page", "to": "read"},
                {"from": "read", "tool": "page", "to": "again"},
            ],
        }
    )
    task = read_task("page", {"x": {"type": "string"}}, {"type": "null"})
    for after, kept in (("", True), ("d = page(n=2)\n", False)):
        found = critique(PAGED.format(times=3, after=after), TOOLS, task, policies=[once])
        assert ("policy each page once" not in "".join(found.notes)) is kept


def test_reads_before_a_loop_are_of_another_command_than_its_own() -> None:
    """Each command is read at most three times, and the loop spends all of one's."""
    source = (
        "c1 = status(command_id=a)\nfor _ in range(3):\n    c2 = status(command_id=b)\nstop(a)\n"
    )
    for other, kept in (("cmd_2", True), ("cmd_1", False)):
        task = read_task("poll", {"a": {"const": "cmd_1"}, "b": {"const": other}}, {"type": "null"})
        found = critique(source, TOOLS, task, policies=[_at_most(3, "command_id")])
        assert ("policy polls" not in "".join(found.notes)) is kept


def test_a_page_read_before_a_loop_is_one_its_iterations_may_read_again() -> None:
    """The numbers the loop counts are told apart from the one read before it."""
    once = read_policy(
        {
            "name": "each page once",
            "per": "n",
            "initial": "unread",
            "bad": ["again"],
            "transitions": [
                {"from": "unread", "tool": "page", "to": "read"},
                {"from": "read", "tool": "page", "to": "again"},
            ],
        }
    )
    task = read_task("page", {"x": {"type": "string"}}, {"type": "null"})
    for number, kept in ((4, True), (1, False)):
        source = f"d = page(n={number})\n" + PAGED.format(times=3, after="")
        found = critique(source, TOOLS, task, policies=[once])
        assert ("policy each page once" not in "".join(found.notes)) is kept


def test_a_call_one_iteration_lost_is_no_call_of_another_on_its_own_number() -> None:
    """The page an error left in doubt is of one number, and the next iteration asks for another,
    so nothing is asked twice; a call on no number is."""
    task = read_task("page", {"x": {"type": "string"}}, {"type": "null"})
    source = (
        "for i in range(3):\n    try:\n        c = page(n={})\n"
        "    except ToolError:\n        pass\nstop(x)\n"
    )
    for number, told in (("i", False), ("1", True)):
        found = critique(source.format(number), TOOLS, task, errors=True)
        assert ("page may be retried" in "".join(found.notes)) is told


@pytest.mark.parametrize("implicit", [False, True])
def test_a_count_is_read_from_nothing_a_rule_holds(*, implicit: bool) -> None:
    """The program writes the number: a loop on it is a test of no value, and its items, as a
    literal, are no value of the rule's sources."""
    rule = {"name": "own pages", "sources": ["status"], "only": True, "implicit": implicit}
    flow = read_flow(rule | {"sink": {"tool": "cancel", "argument": "command_id"}})
    paged = read_flow(
        rule | {"sink": {"tool": "page", "argument": "n"}, "endorsed": {"enum": [0, 1]}}
    )
    task = read_task("page", {"x": COMMAND}, {"type": "null"})
    source = (
        "for i in range({times}):\n    c = page(n=i)\nd = cancel(command_id='cmd_1')\nstop(x)\n"
    )
    for times, held in ((2, True), (3, False)):
        text = source.format(times=times)
        notes = "".join(critique(text, TOOLS, task, flows=[flow, paged]).notes)
        assert "runs under a test" not in notes
        shown = "flow own pages: i from range(3) reaches page.n"
        assert (shown not in notes) is held
        tools = {"page": lambda **_: {"m": None}, "cancel": lambda **_: {"status": "canceled"}}
        done = run(read_program(text), TOOLS, task, {"x": "cmd_0"}, tools, flows=[paged])
        assert done.broken == (() if held else (shown,))


COUNT = f"`range` takes one whole number, written there, from 1 to {MAX_ROUNDS}"
HELD = "a loop runs over an array the program holds, or a number of times, `range(10)`"


@pytest.mark.parametrize(
    ("over", "refused"),
    [
        *(
            (f"range({given})", COUNT)
            for given in ("0", "-1", "n", "1.0", "True", "'3'", "", "1, 3")
        ),
        (f"range({MAX_ROUNDS + 1})", COUNT),
        ("range(stop=3)", COUNT),
        ("range(3, step=1)", COUNT),
        ("[1, 2]", HELD),
        ("f()", HELD),
        ("tools.range(3)", HELD),
    ],
)
def test_a_loop_over_anything_else_is_refused_at_its_line(over: str, refused: str) -> None:
    with pytest.raises(ProgramError) as told:
        read_program(f"c1 = f()\nfor i in {over}:\n    c2 = f()\nreturn c1\n")
    assert str(told.value) == f"line 2: {refused}"


def test_the_counts_of_loops_one_inside_another_are_multiplied() -> None:
    inside = (
        "for i in range({}):\n    for x in xs:\n        for j in range({}):\n            c = f()\n"
    )
    assert steps(read_program(inside.format(20, 50) + "stop(xs)\n")) == 4
    beside = (
        "try:\n    d = f()\nexcept ToolError:\n"
        "    for i in range(3):\n        c = f()\n    stop(xs)\n"
    )
    read_program(inside.format(20, 50) + beside + "stop(xs)\n")
    for source in (
        inside.format(20, 51) + "stop(xs)\n",
        "try:\n    d = f()\nexcept ToolError:\n"
        + "".join(f"    {line}\n" for line in inside.format(20, 51).splitlines())
        + "    stop(xs)\nstop(xs)\n",
        "if xs in (1,):\n    stop(xs)\n" + inside.format(20, 51) + "stop(xs)\n",
        "if xs in (1,):\n"
        + "".join(f"    {line}\n" for line in inside.format(20, 51).splitlines())
        + "    stop(xs)\nstop(xs)\n",
        "try:\n    d = f()\nexcept ToolError:\n"
        + "".join(f"    {line}\n" for line in inside.format(20, 51).splitlines())
        + "    stop(xs)\nfor k in range(2):\n    e = f()\nstop(xs)\n",
        "try:\n    d = f()\nexcept ToolError:\n"
        + "".join(f"    {line}\n" for line in inside.format(20, 51).splitlines())
        + "    stop(xs)\nif xs in (1,):\n    stop(xs)\nstop(xs)\n",
        "for k in range(1):\n    d = f()\n" + inside.format(20, 51) + "stop(xs)\n",
    ):
        with pytest.raises(ProgramError, match="run 1020 times, past 1000: count fewer"):
            read_program(source)


def test_what_follows_an_if_is_counted_once_however_many_sides_run_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Each `if` in a row that runs on shares the rest, which a reading of each path doubles."""
    read: list[int] = []
    rounds = critic._rounds

    def reading(block: Block, counted: dict[int, int]) -> int:
        read.append(id(block))
        return rounds(block, counted)

    monkeypatch.setattr(critic, "_rounds", reading)
    row = "if xs in (1,):\n    d = f()\n" * 8
    inside = "for i in range(20):\n    for j in range({}):\n        c = f()\nstop(xs)\n"
    read_program(row + inside.format(50))
    assert len(read) < 50
    with pytest.raises(ProgramError, match="run 1020 times, past 1000: count fewer"):
        read_program(row + inside.format(51))


@pytest.mark.parametrize(
    "source", ["while c1.s in (1,):\n    c1 = f()\nreturn c1\n", "while True:\n    c1 = f()\n"]
)
def test_a_while_is_refused_naming_the_loop_to_write(source: str) -> None:
    with pytest.raises(
        ProgramError, match=r"^line 1: a program reads no `while`, .* `for _ in ran"
    ):
        read_program(source)


def test_a_name_range_is_the_language_s() -> None:
    """A tool named so is called by another name, and a value bound so is what Python calls."""
    assert alias("range") == "range_"
    with pytest.raises(ProgramError, match="range is a name the program binds"):
        read_program("range = f()\nfor i in range(3):\n    c = f()\nreturn range\n")
    with pytest.raises(ProgramError, match="range is a task input"):
        read_program("for i in range(3):\n    c = f()\nreturn range\n", {"range"})


def test_a_counted_loop_is_written_as_it_is_read() -> None:
    program = read_program(_poll(3))
    loop = program.end
    assert isinstance(loop, For)
    assert (loop.ref, loop.times) == (counting(3), 3)
    assert For(Ref("xs"), "x", loop.body, loop.after).times == 0
    assert "\nfor _ in range(3):\n" in render(program)
    assert read_program(render(program)) == program


def test_a_long_poll_is_checked_in_the_steps_of_a_short_one() -> None:
    """The iterations come back to a start they had, so a count of 1,000 walks as few as one of
    10 does."""
    ways = [critique(_poll(times), TOOLS, TASK, policies=[_at_most(2)]) for times in (10, 1_000)]
    assert all(isinstance(way, Critique) and not way.accepted for way in ways)
    assert ways[0].notes == ways[1].notes
