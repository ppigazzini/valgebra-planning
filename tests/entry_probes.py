"""What each Fixed and Security entry of the changelog says, asked of the package's public names.

`tools/entries.py` asks these questions of a release in an environment of its own and
`tests/test_entries.py` asks them of the tree, so this module imports what both releases hold: a
name one of them lacks is imported inside the question. A fix adds its entry's probe here, and the
first fix after a release takes the place of that release's probes.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mcp.client import Client
from mcp.server.lowlevel import Server

from valgebra_planning.contracts import read_contract
from valgebra_planning.library import read_library
from valgebra_planning.proxy import proxy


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


def _ruled(rules: list[dict[str, Any]]) -> list[str]:
    """Return how a proxy of one tool, `look`, takes each of ``rules``."""
    look = read_contract({"name": "look", "inputSchema": {"type": "object"}})
    taken = []
    for rule in rules:
        try:
            proxy(Client(Server("none")), [], {"look": look}, **rule)
        except (AttributeError, TypeError) as error:
            taken.append(type(error).__name__)
        else:
            taken.append("taken")
    return taken


def _read(listing: str) -> list[str]:
    """Return the tools of a library whose ``tools.json`` holds the text ``listing``."""
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "tools.json").write_text(listing, encoding="utf-8")
        return sorted(read_library(Path(directory)).tools)


PROBES: tuple[Probe, ...] = (
    Probe(
        "`read_library`, and each command given a library, reads one with valgebra 0.0.43",
        _read,
        case='{"tools": [{"name": "look", "inputSchema": {"type": "object"}}]}',
        then="raises TypeError",
        now=["look"],
        control="{",
        alike="raises ValueError",
    ),
    Probe(
        "`proxy`, `read_proxy` and `serve` refuse a rule of another form",
        _ruled,
        case=[
            {"forwards_elicitation": ("look",)},
            {"forwards_elicitation": {"look": {"forms": {}}}},
            {"non_text_blocks": {"look": "image"}},
            {"forwards_elicitation": ()},
            {"error_texts": ()},
            {"after_violation": {}},
            {"preempts": {}},
        ],
        then=["AttributeError", *["taken"] * 6],
        now=["TypeError"] * 7,
        control=[
            {"forwards_elicitation": {"look": {"form": {}}}},
            {"non_text_blocks": ["look"]},
            {"forwards_elicitation": {}, "error_texts": {}, "after_violation": (), "preempts": ()},
        ],
        alike=["taken"] * 3,
    ),
)
