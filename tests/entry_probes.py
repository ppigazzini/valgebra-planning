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
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.program import render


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


_USED = "c1 = lift(x=p)\nc2 = use(x=c1.a)\nreturn c2.g"

PROBES: tuple[Probe, ...] = (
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
)
