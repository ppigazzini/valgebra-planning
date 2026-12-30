"""The regression corpus's laws, and its reading of a loss.

A listing's member order means nothing (RFC 8259, §4), and a tool's name breaks only a tie: each
law holds over every library of the corpus, and `tools/regressions.py` reads a task losing its
program or a world, or leaving more links unproven, as a regression.
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from valgebra_planning.contracts import read_contract
from valgebra_planning.planner import plan
from valgebra_planning.program import render

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import regressions

LIBRARIES = regressions.EXAMPLES


def _reversed(tool: dict[str, Any]) -> dict[str, Any]:
    """Return a tool whose schemas list their properties in the reverse order."""
    out = dict(tool)
    for key in ("inputSchema", "outputSchema"):
        schema = tool.get(key)
        if isinstance(schema, dict) and isinstance(schema.get("properties"), dict):
            out[key] = {**schema, "properties": dict(reversed(schema["properties"].items()))}
    return out


def _tasks(name: str) -> list[Any]:
    return [task for task, _ in regressions._example(name)[1]]


def _tools(name: str) -> list[dict[str, Any]]:
    listing = regressions.ROOT / "examples" / name / "tools.json"
    return json.loads(listing.read_text(encoding="utf-8"))["tools"]


def _renamed(task: Any, prefix: str) -> Any:
    """Return ``task`` naming each tool it names with ``prefix`` before it."""
    return replace(
        task,
        stops=tuple((prefix + tool, values) for tool, values in task.stops),
        constants=tuple((prefix + tool, arg, value) for tool, arg, value in task.constants),
        fresh=tuple((prefix + tool, arg) for tool, arg in task.fresh),
    )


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


@pytest.mark.parametrize("library", LIBRARIES)
def test_the_order_a_listing_writes_moves_no_plan_s_reach(library: str) -> None:
    # The tools listed in reverse, each listing its properties in reverse, plan every task to a
    # program as strong, proving as many links and returning on as many worlds. Which of two
    # partial arguments a guard tests first follows the order the tool lists them in, so the
    # programs' texts may differ where their reach does not.
    tools = _tools(library)
    forward = {tool["name"]: read_contract(tool) for tool in tools}
    backward = {tool["name"]: read_contract(_reversed(tool)) for tool in reversed(tools)}
    for task in _tasks(library):
        assert _read(forward, task) == _read(backward, task), task.name


@pytest.mark.parametrize("library", LIBRARIES)
def test_a_name_given_every_tool_alike_moves_no_program(library: str) -> None:
    # Each tool named `z_` and its name, in the task as in the listing, keeps the order of the
    # names, which breaks the ties.
    tools = _tools(library)
    named = {tool["name"]: read_contract(tool) for tool in tools}
    renamed = {
        f"z_{tool['name']}": read_contract({**tool, "name": f"z_{tool['name']}"}) for tool in tools
    }
    for task in _tasks(library):
        one, other = _text(plan(named, task)), _text(plan(renamed, _renamed(task, "z_")))
        if one is not None:
            for name in named:
                one = one.replace(f"{name}(", f"z_{name}(").replace(f" {name}.", f" z_{name}.")
        assert one == other, task.name


def test_a_release_is_read_on_its_own_examples_where_it_holds_them(tmp_path: Path) -> None:
    """An example of the tree may use a key the last release does not read."""
    assert regressions.examples(tmp_path) == regressions.ROOT / "examples"
    (tmp_path / "examples").mkdir()
    assert regressions.examples(tmp_path) == tmp_path / "examples"


def test_a_loss_of_a_program_or_a_world_or_a_link_left_unproven_is_a_regression() -> None:
    row = {"library": "l", "task": "t", "program": "strong", "links": 4, "proven": 4, "worlds": 9}
    before = {"worlds": 96, "rows": [row]}
    for change, said in (
        ({"program": "weak"}, "program strong -> weak"),
        ({"proven": 3}, "unproven links 0 -> 1"),
        ({"links": 6, "proven": 5}, "unproven links 0 -> 1"),
        ({"worlds": 8}, "worlds 9 -> 8 of 96"),
    ):
        worse, other = regressions.compared(before, {"worlds": 96, "rows": [{**row, **change}]})
        assert worse == [f"l: t: {said}"]
        assert other == []
    worse, other = regressions.compared(before, {"worlds": 96, "rows": [{**row, "worlds": 10}]})
    assert worse == []
    assert other == ["l: t: worlds 9 -> 10"]


def test_a_shorter_program_and_the_first_one_found_are_no_regression() -> None:
    """Fewer calls leave fewer links to prove, and a program found where there was none may leave
    one unproven: a task reads worse by neither."""
    found = {"library": "l", "task": "t", "program": "weak", "links": 4, "proven": 4, "worlds": 9}
    none = {**found, "program": "none", "links": 0, "proven": 0, "worlds": 0}
    for row, change in ((found, {"links": 3, "proven": 3}), (none, {**found, "proven": 3})):
        after = {"worlds": 96, "rows": [{**row, **change}]}
        worse, other = regressions.compared({"worlds": 96, "rows": [row]}, after)
        assert worse == []
        assert len(other) == 1
