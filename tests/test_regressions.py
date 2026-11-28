"""The regression corpus's laws, and its reading of a loss.

A listing's member order means nothing (RFC 8259, §4), and a tool's name breaks only a tie: each
law holds over every library of the corpus, and `tools/regressions.py` reads a task losing its
program, a proven link or a world as a regression.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from valgebra_planning.contracts import read_contract, read_task
from valgebra_planning.planner import plan
from valgebra_planning.program import render

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import regressions

LIBRARIES = sorted(path for path in regressions.CORPUS.iterdir() if path.is_dir())


def _reversed(tool: dict[str, Any]) -> dict[str, Any]:
    """Return a tool whose schemas list their properties in the reverse order."""
    out = dict(tool)
    for key in ("inputSchema", "outputSchema"):
        schema = tool.get(key)
        if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
            out[key] = {**schema, "properties": dict(reversed(schema["properties"].items()))}
    return out


def _tasks(directory: Path) -> list[Any]:
    specs = json.loads((directory / "tasks.json").read_text(encoding="utf-8"))["tasks"]
    return [
        read_task(
            spec["name"],
            {n: spec["inputs"]["properties"][n] for n in spec["inputs"].get("required", [])},
            spec["goal"],
        )
        for spec in specs
    ]


def _tools(directory: Path) -> list[dict[str, Any]]:
    return json.loads((directory / "tools.json").read_text(encoding="utf-8"))["tools"]


def _text(found: Any) -> str | None:
    return None if found.program is None else render(found.program)


def _read(contracts: dict[str, Any], task: Any) -> tuple[str, int, int]:
    """Return what a plan does: its kind, its proven links, the worlds a run of it returns on."""
    found = plan(contracts, task)
    if found.program is None:
        return "none", 0, 0
    proven = regressions.verify(found.program, contracts, task).count("proven")
    rules = {"depth": regressions.DEPTH}
    reached = regressions.worlds(
        found.program, contracts, task, rules, regressions.WORLDS, regressions._witnesses(found)
    )
    return "strong" if found.strong else "weak", proven, reached


@pytest.mark.parametrize("directory", LIBRARIES, ids=lambda path: path.name)
def test_the_order_a_listing_writes_moves_no_plan_s_reach(directory: Path) -> None:
    # The tools listed in reverse, each listing its properties in reverse, plan every task to a
    # program as strong, proving as many links and returning on as many worlds. Which of two
    # partial arguments a guard tests first follows the order the tool lists them in, so the
    # programs' texts may differ where their reach does not.
    tools = _tools(directory)
    forward = {tool["name"]: read_contract(tool) for tool in tools}
    backward = {tool["name"]: read_contract(_reversed(tool)) for tool in reversed(tools)}
    for task in _tasks(directory):
        assert _read(forward, task) == _read(backward, task), task.name


@pytest.mark.parametrize("directory", LIBRARIES, ids=lambda path: path.name)
def test_a_name_given_every_tool_alike_moves_no_program(directory: Path) -> None:
    # Each tool named `z_` and its name keeps the order of the names, which breaks the ties.
    tools = _tools(directory)
    named = {tool["name"]: read_contract(tool) for tool in tools}
    renamed = {
        f"z_{tool['name']}": read_contract({**tool, "name": f"z_{tool['name']}"}) for tool in tools
    }
    for task in _tasks(directory):
        one, other = _text(plan(named, task)), _text(plan(renamed, task))
        if one is not None:
            for name in named:
                one = one.replace(f"{name}(", f"z_{name}(").replace(f" {name}.", f" z_{name}.")
        assert one == other, task.name


def test_a_loss_of_a_program_a_link_or_a_world_is_a_regression() -> None:
    row = {"library": "l", "task": "t", "program": "strong", "links": 4, "proven": 4, "worlds": 9}
    before = {"worlds": 96, "rows": [row]}
    for change, said in (
        ({"program": "weak"}, "program strong -> weak"),
        ({"proven": 3}, "proven links 4 -> 3"),
        ({"worlds": 8}, "worlds 9 -> 8 of 96"),
    ):
        worse, other = regressions.compared(before, {"worlds": 96, "rows": [{**row, **change}]})
        assert worse == [f"l: t: {said}"]
        assert other == []
    worse, other = regressions.compared(before, {"worlds": 96, "rows": [{**row, "worlds": 10}]})
    assert worse == []
    assert other == ["l: t: worlds 9 -> 10"]
