from __future__ import annotations

import itertools
import json
import random
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from valgebra_planning._valgebra import Sampler
from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import critique, read_program
from valgebra_planning.planner import plan
from valgebra_planning.program import Block, Call, Ref, Return, render
from valgebra_planning.run import ToolError, run
from valgebra_planning.verify import verify

EXAMPLE = Path(__file__).parent.parent / "examples" / "parcels"
TOOLS = {
    contract.name: contract
    for contract in map(
        read_contract, json.loads((EXAMPLE / "tools.json").read_text(encoding="utf-8"))["tools"]
    )
}
SETTLE = next(
    read_task(spec["name"], spec["inputs"], spec["goal"])
    for spec in json.loads((EXAMPLE / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    if spec["name"] == "settle a parcel"
)


def test_a_tool_is_idempotent_where_its_annotations_say_so() -> None:
    assert TOOLS["find_parcel"].idempotent
    assert TOOLS["open_claim"].idempotent
    assert not TOOLS["book_return"].idempotent
    assert not TOOLS["notify"].idempotent


def test_a_retry_is_accepted_only_for_an_idempotent_tool() -> None:
    lookup = Call("find_parcel", (("tracking", Ref("tracking")),), "c1", retry=True)
    program = Block((lookup,), Return(Ref("c1", ("parcel", "parcel_id"))))
    retried = next(link for link in verify(program, TOOLS, SETTLE).links if "retried" in link.claim)
    assert retried.verdict == "proven"
    booking = Call(
        "book_return",
        (
            ("parcel_id", Ref("c1", ("parcel", "parcel_id"))),
            ("state", Ref("c1", ("parcel", "state"))),
            ("weight_g", Ref("c1", ("parcel", "weight_g"))),
        ),
        "c2",
        retry=True,
    )
    program = Block((lookup, booking), Return(Ref("c2", ("label_id",))))
    claims = {link.claim: link.verdict for link in verify(program, TOOLS, SETTLE).links}
    assert claims["book_return may be retried"] == "refuted"


#: A booking made again in its own error block, as a model writing code would retry it.
BOOK = (
    "book_return(parcel_id=c1.parcel.parcel_id, state=c1.parcel.state, weight_g=c1.parcel.weight_g)"
)
AGAIN = (
    "c1 = retry(find_parcel(tracking=tracking))\n"
    f"try:\n    c2 = {BOOK}\n"
    f"except ToolError:\n    c3 = {BOOK}\n    return c3.label_id\n"
    "return c2.label_id"
)


def _retries(source: str) -> list[tuple[str, str, str, tuple[str, ...]]]:
    checked = verify(read_program(source), TOOLS, SETTLE, errors=True)
    return [
        (link.where, link.claim, link.verdict, link.assumed)
        for link in checked.links
        if link.claim.endswith(" may be retried")
    ]


def test_a_call_made_again_in_its_own_error_block_is_a_retry() -> None:
    assert _retries(AGAIN)[1:] == [
        ("error:book_return", "book_return may be retried", "refuted", ()),
    ]
    claimed = AGAIN.replace("book_return", "open_claim").replace(
        ", weight_g=c1.parcel.weight_g", ""
    )
    assert _retries(claimed)[1:] == [
        (
            "error:open_claim",
            "open_claim may be retried",
            "proven",
            ("the annotations of open_claim, a hint its server gives",),
        ),
    ]


def test_a_call_on_a_value_read_again_after_the_error_may_repeat_it() -> None:
    # The parcel read again may be the one the failed booking was given: booking it is a retry,
    # refuted with no read a postcondition covers to show the first did not act.
    read_again = AGAIN.replace(
        "except ToolError:\n",
        "except ToolError:\n    c1 = retry(find_parcel(tracking=tracking))\n",
    )
    assert [(claim, verdict) for _, claim, verdict, _ in _retries(read_again)] == [
        ("find_parcel may be retried", "proven"),
        ("find_parcel may be retried", "proven"),
        ("book_return may be retried", "refuted"),
    ]


def test_an_error_nothing_handles_is_a_gap_when_tools_may_fail() -> None:
    lookup = Call("find_parcel", (("tracking", Ref("tracking")),), "c1")
    program = Block((lookup,), Return(Ref("c1", ("parcel", "parcel_id"))))
    assert verify(program, TOOLS, SETTLE).gaps == ()
    gaps = verify(program, TOOLS, SETTLE, errors=True).gaps
    assert [(gap.where, gap.ref) for gap in gaps] == [("", "an error of find_parcel")]


def test_when_tools_may_fail_the_plan_retries_or_stops_and_reads_back() -> None:
    assert plan(TOOLS, SETTLE).strong
    found = plan(TOOLS, SETTLE, errors=True)
    assert not found.strong
    assert found.program is not None
    text = render(found.program)
    assert text.count("retry(") == 4
    assert text.count("except ToolError:") == 2
    assert render(read_program(text)) == text
    checked = verify(found.program, TOOLS, SETTLE, errors=True)
    assert checked.count("proven") == len(checked.links)
    assert sorted(gap.where for gap in checked.gaps) == [
        "then.else.error:book_return",
        "then.then.error:book_freight_return",
    ]
    assert sorted(gap.where for gap in found.uncovered) == sorted(gap.where for gap in checked.gaps)


def test_a_run_against_failing_tools_breaks_no_contract() -> None:
    found = plan(TOOLS, SETTLE, errors=True)
    assert found.program is not None
    rng = random.Random(3)

    def failing(name: str) -> Callable[..., Any]:
        contract = TOOLS[name]

        def tool(**_: Any) -> Any:
            if rng.random() < 0.3:
                raise ToolError(name)
            whole = contract.result()
            return rng.choice(Sampler(whole.root, rng).draw(whole.schema, 8))

        return tool

    tools = {name: failing(name) for name in TOOLS if TOOLS[name].returns is not None}
    tracking = SETTLE.held["tracking"][0]
    outcomes = set()
    for _ in range(60):
        inputs = {"tracking": rng.choice(Sampler(tracking.root, rng).draw(tracking.schema, 4))}
        # The waits between attempts are the runner's, and no check reads them.
        result = run(found.program, TOOLS, SETTLE, inputs, tools, pause=lambda _: 0.0)
        assert result.broken == ()
        outcomes.add("stopped" if result.stopped else "returned")
    assert outcomes == {"stopped", "returned"}


#: A lookup made again inside a `try` whose block stops on the tracking number it was given.
TRIED = (
    "try:\n    c1 = retry(find_parcel(tracking=tracking))\n"
    "except ToolError:\n    stop(tracking)\nreturn c1.parcel.parcel_id\n"
)


def test_a_retry_of_a_refusing_tool_is_accepted_only_inside_a_block_that_takes_its_error() -> None:
    # The same tracking number is refused again, so a bare retry never leaves the refusal; inside
    # a `try` the attempts end in the block, and the retry rests on the annotations alone.
    refusing = TOOLS | {"find_parcel": replace(TOOLS["find_parcel"], refuses=True)}
    bare = read_program("c1 = retry(find_parcel(tracking=tracking))\nreturn c1.parcel.parcel_id\n")
    retried = [link for link in verify(bare, refusing, SETTLE).links if "retried" in link.claim]
    assert [link.verdict for link in retried] == ["refuted"]
    retried = [
        link
        for link in verify(read_program(TRIED), refusing, SETTLE).links
        if "retried" in link.claim
    ]
    assert [(link.verdict, link.assumed) for link in retried] == [
        ("proven", ("the annotations of find_parcel, a hint its server gives",))
    ]
    # A tool refusing nothing takes its errors as transient inside a `try` as well: the block
    # takes what outlasts the attempts.
    retried = [
        link for link in verify(read_program(TRIED), TOOLS, SETTLE).links if "retried" in link.claim
    ]
    assert [(link.verdict, link.assumed) for link in retried] == [
        ("proven", ("the annotations of find_parcel, a hint its server gives",))
    ]


HAND = {"enum": ["left", "right", "both"]}
HANDS = ("left", "right", "both")
GRASP = {
    "grasp": read_contract(
        {
            "name": "grasp",
            "inputSchema": {
                "type": "object",
                "properties": {"hand": HAND, "to": HAND},
                "required": ["hand", "to"],
            },
            "outputSchema": {
                "type": "object",
                "properties": {"grip": {"type": "string"}},
                "required": ["grip"],
            },
        }
    )
}
GRASPING = read_task("grasp", {"p": HAND, "q": HAND}, {"type": "string"})


def _again(
    first: Sequence[str], tests: Sequence[tuple[str, str, bool]], second: Sequence[str]
) -> str:
    """Return a program that grasps, and on an error grasps again past ``tests``, or stops."""
    lines = ["try:", f"    c1 = grasp(hand={first[0]}, to={first[1]})", "except ToolError:"]
    indent = "    "
    for name, value, held in tests:
        word = "==" if held else "!="
        lines.append(f'{indent}if {name} {word} "{value}":')
        indent += "    "
    lines += [
        f"{indent}try:",
        f"{indent}    c2 = grasp(hand={second[0]}, to={second[1]})",
        f"{indent}except ToolError:",
        f"{indent}    stop(p)",
        f"{indent}return c2.grip",
    ]
    lines += [f"{'    ' * depth}stop(p)" for depth in range(len(tests), 0, -1)]
    return "\n".join([*lines, "return c1.grip", ""])


def _read(name: str) -> st.SearchStrategy[str]:
    return st.sampled_from((name, *(f'"{hand}"' for hand in HANDS)))


@given(
    first=st.tuples(_read("p"), _read("q")),
    tests=st.lists(
        st.tuples(st.sampled_from(("p", "q")), st.sampled_from(HANDS), st.booleans()), max_size=3
    ),
    second=st.tuples(_read("p"), _read("q")),
)
@settings(max_examples=300, deadline=None)
def test_a_call_in_its_error_block_is_a_retry_exactly_where_a_run_repeats_it(
    first: tuple[str, str], tests: list[tuple[str, str, bool]], second: tuple[str, str]
) -> None:
    """A test made since the call failed shows which values it was made on, and so whether the call
    after it takes others: over every input, the verdict is what the runs do."""
    program = read_program(_again(first, tests, second))
    links = verify(program, GRASP, GRASPING, errors=True).links
    held = {link.claim: link.verdict for link in links}
    repeated = []
    for p, q in itertools.product(HANDS, repeat=2):
        made: list[dict[str, str]] = []

        def grasp(made: list[dict[str, str]] = made, **arguments: str) -> Any:
            made.append(arguments)
            message = "it slipped"
            raise ToolError(message)

        run(program, GRASP, GRASPING, {"p": p, "q": q}, {"grasp": grasp})
        repeated.append(len(made) == 2 and made[0] == made[1])
    assert (held.get("grasp may be retried") == "refuted") is any(repeated)


def test_the_remedy_of_a_call_made_again_names_the_test_that_tells_it_apart() -> None:
    """A block around the second call is there already, and a test of the value the first took is
    what is missing."""
    told = [("p", "left", True)]
    source = _again(("p", '"left"'), told, ('"right"', '"left"'))
    assert not any(
        "retried" in note for note in critique(source, GRASP, GRASPING, errors=True).notes
    )
    notes = critique(
        source.replace('if p == "left"', 'if q == "left"'), GRASP, GRASPING, errors=True
    )
    [note] = [note for note in notes.notes if "retried" in note]
    assert note == (
        "refuted: grasp may be retried (at error:grasp.then, line 6); the call that failed may "
        "have acted on the same values: make this one under a test showing that one took another "
        "value, or after a read showing that it did not act"
    )


def test_a_test_shows_nothing_of_a_value_the_failed_call_could_not_read() -> None:
    """The first call reads a key its record may lack: nothing here says what it took."""
    maybe = read_contract(
        {
            "name": "look",
            "inputSchema": {"type": "object"},
            "outputSchema": {"type": "object", "properties": {"hand": HAND}},
        }
    )
    source = "c0 = look()\n" + _again(
        ("c0.hand", '"left"'), [("p", "left", True)], ('"right"', '"left"')
    )
    links = verify(read_program(source), {**GRASP, "look": maybe}, GRASPING, errors=True).links
    assert ("grasp may be retried", "refuted") in [(link.claim, link.verdict) for link in links]


@pytest.mark.left_open
def test_a_test_of_a_loop_s_item_shows_nothing_of_the_item_before_it() -> None:
    """Of the hands right and left, the first grasp fails on the right, and the second iteration,
    whose item is the left, makes it again."""
    task = read_task("grasp", {"hands": {"type": "array", "items": HAND}}, {"type": "string"})
    source = (
        "for h in hands:\n"
        '    if h == "left":\n'
        "        try:\n"
        '            c1 = grasp(hand="right", to="left")\n'
        "        except ToolError:\n"
        "            stop(hands)\n"
        "    else:\n"
        "        try:\n"
        '            c2 = grasp(hand=h, to="left")\n'
        "        except ToolError:\n"
        "            pass\n"
        "stop(hands)\n"
    )
    links = verify(read_program(source), GRASP, task, errors=True).links
    assert [(link.where, link.verdict) for link in links if "retried" in link.claim] == [
        ("for:h.then", "refuted"),
        ("for:h.else", "refuted"),
    ]
    made: list[dict[str, str]] = []

    def grasp(**arguments: str) -> Any:
        made.append(arguments)
        message = "it slipped"
        raise ToolError(message)

    run(read_program(source), GRASP, task, {"hands": ["right", "left"]}, {"grasp": grasp})
    assert made[0] == made[1]
