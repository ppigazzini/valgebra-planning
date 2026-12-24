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

from valgebra_planning.critic import ProgramError, read_program
from valgebra_planning.program import Branch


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


def _tested(argument: str) -> str:
    """Return how a test of ``argument``, a field of a name the program binds, is read."""
    try:
        read = read_program(
            f"send = look(x=x)\nif x in {argument}:\n    return x\nstop(x)\n", ["x"]
        )
    except ProgramError:
        return "refused"
    return f"read as {read.end.against}" if isinstance(read.end, Branch) else "read"


PROBES: tuple[Probe, ...] = (
    Probe(
        "`critique` and `read_program` refuse a test of an argument written as a subscript",
        _tested,
        case='send["from"]',
        then='read as send["from"]',
        now="refused",
        control="send.to",
        alike="refused",
    ),
)
