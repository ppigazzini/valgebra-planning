"""What each Fixed and Security entry of the changelog says, asked of the package's public names.

`tools/entries.py` asks these questions of a release in an environment of its own and
`tests/test_entries.py` asks them of the tree, so this module imports what both releases hold: a
name one of them lacks is imported inside the question. A fix adds its entry's probe here, and the
first fix after a release takes the place of that release's probes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.critic import read_program
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.program import render
from valgebra_planning.verify import verify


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


def _lifted(tells: bool) -> str:  # noqa: FBT001 - the case a probe asks of
    """Return the plan of a use after a lift, of a value the lift never took where ``tells``."""
    starts = {name: {"type": "string", "pattern": f"^{name}"} for name in ("a", "b", "[ab]", "g")}
    takes = {"lift": starts["[ab]"], "use": starts["a"]}
    gives = {"lift": {"a": starts["a"], "b": starts["b"]}, "use": {"g": starts["g"]}}
    contracts = {
        name: read_contract(
            {
                "name": name,
                "inputSchema": {
                    "type": "object",
                    "properties": {"x": takes[name]},
                    "required": ["x"],
                },
                "outputSchema": {
                    "type": "object",
                    "properties": gives[name],
                    "required": [*gives[name]],
                },
            }
        )
        for name in takes
    }
    moves = {
        "a lifted object is not used": [("s", "lift", "up"), ("up", "use", "bad")],
        "a use follows a lift": [("s", "lift", "one"), ("s", "use", "bad")],
    }
    policies = [
        read_policy(
            {
                "name": name,
                "initial": "s",
                "bad": ["bad"],
                "transitions": [{"from": a, "tool": tool, "to": b} for a, tool, b in steps],
            }
            | ({"per": "x"} if "lifted" in name else {})
        )
        for name, steps in moves.items()
        if tells or "lifted" not in name
    ]
    task = read_task("one used", {"p": starts["[ab]"]}, starts["g"])
    program = plan(contracts, task, policies=policies).program
    return "none" if program is None else render(program)


def _opened(second: str) -> list[str]:
    """Return each verdict on opens in a loop over ``second`` after yeses in one over `doors`."""
    contracts = {
        name: read_contract({"name": name, "inputSchema": {"type": "object"}})
        for name in ("approve", "open")
    }
    policy = read_policy(
        {
            "name": "an open follows a yes",
            "initial": "shut",
            "bad": ["violated"],
            "transitions": [
                {"from": "shut", "tool": "approve", "to": "approved"},
                {"from": "shut", "tool": "open", "to": "violated"},
            ],
        }
    )
    array = {"type": "array", "items": {"type": "string"}}
    task = read_task("doors", {"doors": array, "halls": array}, True)
    source = (
        f"for d in doors:\n    a = approve()\nfor e in {second}:\n    b = open()\nreturn doors\n"
    )
    checked = verify(read_program(source, task.held), contracts, task, policies=[policy])
    return sorted({link.verdict for link in checked.links if link.claim.startswith("policy ")})


def _contradicted(second: str) -> list[str]:
    """Return each verdict on a call past a test of `p` for `a`, then one asking ``second``."""
    taken = {"type": "object", "properties": {"x": {"const": "a"}}, "required": ["x"]}
    contracts = {"take": read_contract({"name": "take", "inputSchema": taken})}
    letter = {"enum": ["a", "b"]}
    task = read_task("letters", {"p": letter, "q": letter}, letter)
    source = f"if p == 'a':\n    if {second}:\n        c = take(x=q)\n        return p\nreturn p\n"
    checked = verify(read_program(source, task.held), contracts, task)
    return sorted({link.verdict for link in checked.links if link.claim.startswith("q ")})


def _passed(second: str) -> list[str]:
    """Return each verdict on the items of ``second`` past a loop returning at one not an `a`."""
    taken = {"type": "object", "properties": {"x": {"const": "a"}}, "required": ["x"]}
    contracts = {"take": read_contract({"name": "take", "inputSchema": taken})}
    letter = {"enum": ["a", "b"]}
    letters = {"type": "array", "items": letter}
    task = read_task("letters", {"p": letter, "xs": letters, "ys": letters}, letter)
    source = (
        "for d in xs:\n    if d in take.x:\n        a = take(x=d)\n    else:\n        return p\n"
        f"for e in {second}:\n    b = take(x=e)\nreturn p\n"
    )
    checked = verify(read_program(source, task.held), contracts, task)
    return sorted({link.verdict for link in checked.links if link.claim.startswith("e ")})


def _opened_twice(tested: str) -> list[str]:
    """Return each verdict on opening `x` and then a `b`, where a test of ``tested`` ends a side."""
    letter = {"enum": ["a", "b"]}
    taken = {"type": "object", "properties": {"door": letter}, "required": ["door"]}
    contracts = {"open": read_contract({"name": "open", "inputSchema": taken})}
    policy = read_policy(
        {
            "name": "a door opens once",
            "initial": "shut",
            "bad": ["violated"],
            "per": "door",
            "transitions": [
                {"from": "shut", "tool": "open", "to": "opened"},
                {"from": "opened", "tool": "open", "to": "violated"},
            ],
        }
    )
    task = read_task("doors", {"x": letter, "y": {"const": "b"}, "z": letter}, letter)
    source = (
        f"if {tested} == 'a':\n    a = open(door={tested})\n    return x\n"
        "b = open(door=x)\nc = open(door=y)\nreturn x\n"
    )
    checked = verify(read_program(source, task.held), contracts, task, policies=[policy])
    return [link.verdict for link in checked.links if link.claim.startswith("policy ")]


def _paid(most: int) -> list[str]:
    """Return the verdict of paying each id of a list of ``most`` at most, read fresh."""
    text = {"type": "string"}
    ids = {"type": "array", "items": text, "maxItems": most}
    contracts = {
        name: read_contract(
            {
                "name": name,
                "inputSchema": {"type": "object", "properties": takes, "required": [*takes]},
                "outputSchema": {"type": "object", "properties": gives, "required": [*gives]},
            }
        )
        for name, takes, gives in (("look", {}, {"ids": ids}), ("pay", {"id": text}, {"ok": text}))
    }
    task = read_task("pay", {"q": text}, text, fresh={"pay": ["id"]})
    source = "a = look()\nfor x in a.ids:\n    b = pay(id=x)\nreturn q\n"
    links = verify(read_program(source, task.held), contracts, task).links
    return [link.verdict for link in links if "is read after every call" in link.claim]


_USED = "c1 = lift(x=p)\nc2 = use(x=c1.a)\nreturn c2.g"

PROBES: tuple[Probe, ...] = (
    Probe(
        entry="A loop on an array of one item at most",
        question=_paid,
        case=1,
        then=["refuted"],
        now=["proven"],
        control=2,
        alike=["refuted"],
    ),
    Probe(
        entry="A link on a side no run takes is no longer refuted",
        question=_contradicted,
        case="p == 'b'",
        then=["refuted"],
        now=["proven"],
        control="p == 'a'",
        alike=["refuted"],
    ),
    Probe(
        entry="A link past a loop that returns at the first item failing a test reads the items",
        question=_passed,
        case="xs",
        then=["refuted"],
        now=["proven"],
        control="ys",
        alike=["refuted"],
    ),
    Probe(
        entry="A program looping twice on one array is no longer refuted on a path no run takes",
        question=_opened,
        case="doors",
        then=["proven", "refuted"],
        now=["proven"],
        control="halls",
        alike=["proven", "refuted"],
    ),
    Probe(
        entry="`plan` finds a program where a test tells a value a policy with `per` read",
        question=_lifted,
        case=True,
        then="none",
        now="if p in use.x:\n    stop(p)\nelse:\n"
        + "".join(f"    {line}\n" for line in _USED.splitlines()).rstrip("\n"),
        control=False,
        alike=_USED,
    ),
    Probe(
        entry="`verify` and `critique` read what a test shows of two values on the test's own side",
        question=_opened_twice,
        case="x",
        then=["proven", "proven"],
        now=["proven", "undecided"],
        control="z",
        alike=["proven", "undecided"],
    ),
)
