from __future__ import annotations

import ast

import pytest

from valgebra_planning.critic import read_program
from valgebra_planning.program import (
    Block,
    Branch,
    Call,
    Const,
    For,
    Next,
    Ref,
    Return,
    aliases,
    named,
    quoted,
    render,
    renumber,
    sided,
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


def test_the_end_of_an_iteration_is_equal_to_any_other_and_to_nothing_else() -> None:
    assert Next() == Next()
    assert Next() != Return(Ref("c1"))
    assert {Next(), Next()} == {Next()}
    assert repr(Block((), Next())) == "Block(calls=(), end=Next())"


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


def test_a_branch_given_new_sides_keeps_the_line_it_stands_on() -> None:
    # Equality reads no line, so each field is compared on its own: the branch rebuilt stands
    # on the test's line, which a note names.
    program = read_program("a = find()\nif a.kind in (1,):\n    return a\nstop(a)\n")
    branch = program.end
    assert isinstance(branch, Branch)
    then, otherwise = Block((), Return(Ref("a", ("id",)))), Block((), Next())
    rebuilt = sided(branch, then, otherwise, Ref("b", ("kind",)))
    assert (rebuilt.ref, rebuilt.then, rebuilt.otherwise) == (Ref("b", ("kind",)), then, otherwise)
    assert (rebuilt.tool, rebuilt.argument, rebuilt.values) == ("", "", (1,))
    assert (rebuilt.key, rebuilt.negated, rebuilt.line) == ("", False, 2)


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


#: A call whose error block, and the call after a loop under a test, read by an alias.
NESTED = (
    "try:\n    a = list_runs()\nexcept ToolError:\n    b = get_run(id=x)\n    return b.text\n"
    "if a.kind in (1,):\n"
    "    for run in a.runs:\n        c = summarize(runs=a.runs)\n"
    "    d = get_run(id=a.first)\n    return d.text\n"
    "else:\n    stop(a)\n"
)


def test_a_tool_an_error_block_or_the_steps_after_a_loop_call_is_named_by_its_tool() -> None:
    program = named(read_program(NESTED), aliases(["list_runs", "get-run", "summarize"]))
    erred = program.calls[0].on_error
    assert erred is not None
    assert [call.tool for call in erred.calls] == ["get-run"]
    assert isinstance(program.end, Branch)
    looped = program.end.then.end
    assert isinstance(looped, For)
    assert [call.tool for call in looped.after.calls] == ["get-run"]


def test_the_steps_after_a_loop_are_written_at_the_loop_s_own_depth() -> None:
    assert render(read_program(NESTED)) == NESTED.removesuffix("\n")


#: `a.b` is called `a_b`: where the program holds that name, Python reads the held value there.
A_B = Call("a.b", (("c", Ref("q")),), "c1")


@pytest.mark.parametrize(
    ("program", "held", "text"),
    [
        (Block((A_B,), Return(Ref("c1"))), (), "c1 = a_b(c=q)\nreturn c1"),
        (Block((A_B,), Return(Ref("c1"))), ("a_b",), "c1 = tools.a_b(c=q)\nreturn c1"),
        # An input named in Fraktur letters, which Python reads as the alias's.
        (
            Block((A_B,), Return(Ref("c1"))),
            ("\N{MATHEMATICAL FRAKTUR SMALL A}_\N{MATHEMATICAL FRAKTUR SMALL B}",),
            "c1 = tools.a_b(c=q)\nreturn c1",
        ),
        (
            Block((Call("h", (), "a_b"), A_B), Return(Ref("c1"))),
            (),
            "a_b = h()\nc1 = tools.a_b(c=q)\nreturn c1",
        ),
        (
            Block((Call("a.b", (("c", Ref("a_b")),), "c1"),), Return(Ref("c1"))),
            (),
            "c1 = tools.a_b(c=a_b)\nreturn c1",
        ),
        (
            Block(
                (Call("h", (), "c2"),),
                Branch(
                    Ref("c2", ("o",)),
                    "a.b",
                    "c",
                    Block((), Return(Ref("c2"))),
                    Block((), Return(Ref("a_b"))),
                ),
            ),
            (),
            "c2 = h()\nif c2.o in tools.a_b.c:\n    return c2\nelse:\n    return a_b",
        ),
        (
            Block(
                (Call("h", (), "c2"),),
                For(
                    Ref("c2", ("runs",)), "a_b", Block((A_B,), Next()), Block((), Return(Ref("c2")))
                ),
            ),
            (),
            "c2 = h()\nfor a_b in c2.runs:\n    c1 = tools.a_b(c=q)\nreturn c2",
        ),
        (
            Block(
                (Call("h", (), "c2", on_error=Block((A_B,), Return(Ref("c1")))),),
                Return(Ref("c2")),
            ),
            ("a_b",),
            (
                "try:\n    c2 = h()\nexcept ToolError:\n"
                "    c1 = tools.a_b(c=q)\n    return c1\nreturn c2"
            ),
        ),
        (
            Block(
                (Call("h", (), "c2", on_error=Block((), Return(Ref("a_b")))), A_B),
                Return(Ref("c1")),
            ),
            (),
            "try:\n    c2 = h()\nexcept ToolError:\n    return a_b\nc1 = tools.a_b(c=q)\nreturn c1",
        ),
        (
            Block(
                (Call("h", (), "c2"),),
                For(
                    Ref("c2", ("runs",)),
                    "run",
                    Block((Call("h", (("c", Ref("a_b")),), "c3"),), Next()),
                    Block((A_B,), Return(Ref("c1"))),
                ),
            ),
            (),
            "c2 = h()\nfor run in c2.runs:\n    c3 = h(c=a_b)\nc1 = tools.a_b(c=q)\nreturn c1",
        ),
    ],
    ids=[
        "no-name-held",
        "an-input",
        "an-input-in-nfkc-form",
        "a-result",
        "a-name-read",
        "a-tested-argument",
        "a-loop-item",
        "inside-a-handler",
        "read-in-a-handler-alone",
        "read-in-a-loop-body-alone",
    ],
)
def test_a_tool_whose_alias_the_program_holds_is_called_off_the_tools_module(
    program: Block, held: tuple[str, ...], text: str
) -> None:
    # Python calls a bare name's value, and reads the module's attribute off the module.
    assert render(program, held=held) == text


def test_render_names_what_it_was_handed_in_place_of_a_program() -> None:
    text: object = "c1 = look()"
    with pytest.raises(TypeError) as raised:
        render(text)  # ty: ignore[invalid-argument-type]
    assert str(raised.value) == "render takes a program, a Block, not str"


@pytest.mark.parametrize("name", ["\U00010000", "a\U0001f600", "\uffff", "plain"])
def test_a_name_is_written_as_a_literal_reading_back_as_that_one_name(name: str) -> None:
    assert ast.literal_eval(quoted(name)) == name


def test_a_constant_object_is_one_whatever_order_its_keys_were_given_in() -> None:
    assert Const.of({"b": 1, "a": [2]}) == Const.of({"a": [2], "b": 1})
    assert Const.of({"b": 1, "a": [2]}).text == '{"a": [2], "b": 1}'


def test_a_reference_is_hashed_and_compared_as_a_tuple() -> None:
    # A search hashes and compares references in every key it reads: the interpreter does both
    # for a tuple without calling Python code. A reference is written with each field after its
    # variable, a key no attribute names subscripted, the text of a path kept for the next.
    assert Ref.__hash__ is tuple.__hash__
    assert Ref.__eq__ is tuple.__eq__
    assert Ref("c1", ("order", "status")) == Ref("c1", ("order", "status"))
    assert str(Ref("c1", ("order", "status"))) == "c1.order.status"
    assert str(Ref("c2", ("order", "status"))) == "c2.order.status"
    assert str(Ref("c1", ("reply-to", "class"))) == 'c1["reply-to"]["class"]'
    assert str(Ref("c1", ("__debug__", "debug"))) == 'c1["__debug__"].debug'
    assert str(Ref("x")) == "x"
