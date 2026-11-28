from __future__ import annotations

from valgebra_planning.critic import read_program
from valgebra_planning.program import (
    Block,
    For,
    Next,
    Ref,
    Return,
    aliases,
    named,
    render,
    renumber,
    steps,
)

#: A loop over a listing's runs, each read by an alias of `get-run`, and a summary after it.
LOOPED = (
    "a = list_runs()\n"
    "for run in a.runs:\n"
    "    b = get_run(id=run.id)\n"
    "d = summarize(runs=a.runs)\n"
    "return d.text\n"
)


def test_a_loop_s_body_and_what_follows_it_are_each_numbered_on_from_the_calls_before_it() -> None:
    # What the body calls is scoped to its iteration, so the call after the loop takes the
    # number the body's first call took.
    assert render(renumber(read_program(LOOPED))) == (
        "c1 = list_runs()\n"
        "for run in c1.runs:\n"
        "    c2 = get_run(id=run.id)\n"
        "c2 = summarize(runs=c1.runs)\n"
        "return c2.text"
    )


def test_a_tool_a_loop_calls_by_its_alias_is_named_by_its_tool_in_the_body() -> None:
    program = named(read_program(LOOPED), aliases(["list_runs", "get-run", "summarize"]))
    assert isinstance(program.end, For)
    assert [call.tool for call in program.end.body.calls] == ["get-run"]
    assert [call.tool for call in program.end.after.calls] == ["summarize"]


def test_a_loop_whose_body_calls_nothing_is_written_with_pass_and_reads_back() -> None:
    empty = Block((), Next())
    program = Block((), For(Ref("c1", ("runs",)), "run", empty, Block((), Return(Ref("c1")))))
    text = render(program)
    assert text == "for run in c1.runs:\n    pass\nreturn c1"
    assert read_program(text) == program


def test_the_longest_path_takes_a_loop_its_body_and_what_follows_it() -> None:
    # The listing, the loop, the body's call and the summary.
    assert steps(read_program(LOOPED)) == 4


def test_the_longest_path_may_run_through_an_error_block() -> None:
    # One call when it answers; three when it errs and its block makes two more.
    source = (
        "try:\n"
        "    a = find(x=x)\n"
        "except ToolError:\n"
        "    b = look(x=x)\n"
        "    c = fetch(y=b.y)\n"
        "    return c\n"
        "return a\n"
    )
    assert steps(read_program(source)) == 3
