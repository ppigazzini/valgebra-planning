"""A name a library writes is one it holds, or the library is refused naming it as it is read."""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

import pytest

from valgebra_planning.cli import main
from valgebra_planning.library import read_library
from valgebra_planning.planner import plan
from valgebra_planning.policy import read_policy
from valgebra_planning.proxy import _gate

PARCELS = Path(__file__).parent.parent / "examples" / "parcels"
READS = "a tool a policy reads would move it after the session stopped"
FREIGHT = (
    f"approve_freight is called after a violation, and freight approved first reads it: {READS}"
)
UNRESOLVED = {"$ref": "#/nowhere"}


def _library(tmp_path: Path, name: str, change: Callable[[dict[str, Any]], Any]) -> Path:
    """Return the parcels, the file ``name`` changed."""
    library = tmp_path / "library"
    shutil.copytree(PARCELS, library)
    path = library / f"{name}.json"
    document = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps(change(document)), encoding="utf-8")
    return library


def _refused(library: Path, capsys: pytest.CaptureFixture[str]) -> str:
    """Return why ``check`` refuses the library, which `read_library` says too."""
    with pytest.raises((TypeError, ValueError)) as raised:
        read_library(library)
    assert main(["check", str(library)]) == 2
    said = capsys.readouterr()
    assert not said.out
    assert said.err.rstrip("\n").endswith(str(raised.value))
    return str(raised.value)


#: What ``tools.json`` names for a proxy, by its key: the rule a proxy takes it as, an entry it
#: refuses, and what the library says.
ANSWERING: dict[str, tuple[str, str, Any, str]] = {
    "a stop": ("afterViolation", "after_violation", ["stpo"], "names no tool: 'stpo'"),
    "two stops": ("preempts", "preempts", ["stpo", "hlt"], "names no tool: 'hlt', 'stpo'"),
    "a camera": ("nonTextBlocks", "non_text_blocks", ["camra"], "names no tool: 'camra'"),
    "a camera's block": (
        "nonTextBlocks",
        "non_text_blocks",
        {"camra": ["image"]},
        "names no tool: 'camra'",
    ),
    "an error": ("errorTexts", "error_texts", {"notfy": True}, "names no tool: 'notfy'"),
    "a person": (
        "forwardsElicitation",
        "forwards_elicitation",
        {"notfy": {"form": {"type": "object"}}},
        "names no tool: 'notfy'",
    ),
    "a set of errors": (
        "errorTexts",
        "error_texts",
        {"notify": UNRESOLVED},
        "notify: $ref '#/nowhere'",
    ),
    "a set of answers": (
        "forwardsElicitation",
        "forwards_elicitation",
        {"notify": {"url": UNRESOLVED}},
        "notify: $ref '#/nowhere'",
    ),
}


@pytest.mark.parametrize(("key", "rule", "entry", "said"), ANSWERING.values(), ids=ANSWERING)
def test_check_refuses_what_the_proxy_refuses_of_its_tools(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    key: str,
    rule: str,
    entry: Any,
    said: str,
) -> None:
    whole = read_library(PARCELS)
    with pytest.raises(ValueError, match=r"stpo|hlt|camra|notfy|nowhere"):
        _gate(whole.tools, policies=tuple(whole.policies.values()), **{rule: entry})
    library = _library(tmp_path, "tools", lambda document: document | {key: entry})
    refused = _refused(library, capsys)
    assert refused.startswith(f"tools.json: {key!r}{':' if 'nowhere' in said else ''} {said}")


def test_check_refuses_a_stop_a_policy_reads_as_the_proxy_does(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    whole = read_library(PARCELS)
    policies = tuple(whole.policies.values())
    with pytest.raises(ValueError, match="is called after a violation") as raised:
        _gate(whole.tools, policies=policies, after_violation=["approve_freight", "notify"])
    assert str(raised.value) == FREIGHT
    named = {"afterViolation": ["approve_freight", "notify"]}
    assert _refused(_library(tmp_path, "tools", lambda held: held | named), capsys) == FREIGHT


def test_a_refusal_s_set_valgebra_does_not_read_is_refused_at_its_tool(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    named = {"refuses": ["notify"], "refusalTexts": {"notify": UNRESOLVED}}
    refused = _refused(_library(tmp_path, "tools", lambda held: held | named), capsys)
    assert refused.startswith("tools.json: 'refusalTexts': notify: $ref '#/nowhere'")


def test_a_library_naming_its_own_tools_for_a_proxy_is_read(tmp_path: Path) -> None:
    named = {
        "afterViolation": ["close_case"],
        "preempts": ["close_case"],
        "nonTextBlocks": ["customs_form"],
        "errorTexts": {"notify": {"enum": ["no such contact"]}},
        "refuses": ["notify"],
        "refusalTexts": {"notify": {"enum": ["no such contact"]}},
        "forwardsElicitation": {"open_claim": {"form": {"type": "object"}}},
    }
    library = _library(tmp_path, "tools", lambda document: document | named)
    assert read_library(library).tools.keys() == read_library(PARCELS).tools.keys()


@pytest.mark.parametrize(
    ("per", "near"), [("parcel", " (parcel_id?)"), ("zzz", "")], ids=["misspelled", "unlike"]
)
def test_a_policy_s_per_no_tool_it_reads_takes_is_refused_as_it_makes_one_rule_of_all(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], per: str, near: str
) -> None:
    def sliced(document: dict[str, Any]) -> dict[str, Any]:
        (policy,) = document["policies"]
        return {"policies": [policy | {"per": per}]}

    said = (
        f"policy 'freight approved first': 'per' names {per!r}, an argument no tool its "
        f"transitions read takes{near}"
    )
    assert _refused(_library(tmp_path, "policies", sliced), capsys) == said
    (policy,) = json.loads((PARCELS / "policies.json").read_text(encoding="utf-8"))["policies"]
    with pytest.raises(ValueError, match="'per' names") as raised:
        _gate(read_library(PARCELS).tools, policies=[read_policy(policy | {"per": per})])
    assert str(raised.value) == said


@pytest.mark.parametrize(
    "policy",
    [
        {"per": "parcel_id"},
        # One tool of those it reads takes it: a call to any other is one on every value.
        {"per": "weight_g"},
        {"per": None},
        # A hint reads each tool that sets it.
        {
            "per": "tracking",
            "transitions": [{"from": "start", "hint": "readOnlyHint", "to": "bad"}],
        },
        # One that reads no tool holds no call, whatever it names, and is reported as such.
        {"per": "zzz", "transitions": [{"from": "start", "hint": "idempotentHint", "to": "bad"}]},
    ],
    ids=["an argument", "one of two", "none", "by a hint", "no tool read"],
)
def test_a_policy_s_per_some_tool_it_reads_takes_is_read(
    tmp_path: Path, policy: Mapping[str, Any]
) -> None:
    held = {"name": "p", "initial": "start", "bad": ["bad"]}
    book = [{"from": "start", "tool": "book_freight_return", "to": "bad"}]
    book += [{"from": "start", "tool": "approve_freight", "to": "bad"}]
    changed: dict[str, Any] = {**held, "transitions": book, **policy}

    def listed(document: dict[str, Any]) -> dict[str, Any]:
        for tool in document["tools"]:
            tool["annotations"] = {"readOnlyHint": tool["name"] == "find_parcel"}
        return document

    library = _library(tmp_path, "tools", listed)
    (library / "tasks.json").unlink()
    (library / "policies.json").write_text(json.dumps({"policies": [changed]}), encoding="utf-8")
    assert read_library(library).policies["p"].per == policy["per"]


def test_a_task_stopping_on_what_is_no_tool_and_no_input_is_refused(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It tolerates nothing, so a right program is read as leaving a value uncovered."""

    def stopping(**stops: Any) -> Callable[[dict[str, Any]], Any]:
        def changed(document: dict[str, Any]) -> dict[str, Any]:
            first, *others = document["tasks"]
            return {"tasks": [first | {"stops": stops}, *others]}

        return changed

    said = "task 'return a parcel' stops on a_parcel, find_parcl, neither a tool nor an input"
    broken = _library(tmp_path, "tasks", stopping(find_parcl=True, a_parcel=True, tracking=True))
    assert _refused(broken, capsys) == said
    whole = read_library(PARCELS)
    task = whole.problems[0].task
    (name,) = task.held
    held = _library(tmp_path / "held", "tasks", stopping(find_parcel=True, **{name: True}))
    assert len(read_library(held).problems[0].task.stops) == 2


def test_a_task_is_planned_without_a_tool_it_stops_on(tmp_path: Path) -> None:
    """No program over the other tools reaches the goal, so the task needs the one left out."""

    def stopping(document: dict[str, Any]) -> dict[str, Any]:
        first, *others = document["tasks"]
        return {"tasks": [first | {"stops": {"find_parcel": True}}, *others]}

    library = read_library(_library(tmp_path, "tasks", stopping))
    task = library.problems[0].task
    assert plan(library.tools, task).program is not None
    fewer = {name: tool for name, tool in library.tools.items() if name != "find_parcel"}
    assert plan(fewer, task).program is None


def test_two_tasks_of_one_name_are_refused_naming_each_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A program is held to the task it is named for, so a copy held to fewer rules would do."""

    def copied(document: dict[str, Any]) -> dict[str, Any]:
        first, second, *others = document["tasks"]
        return {"tasks": [second, first, second, *others, first, first]}

    refused = _refused(_library(tmp_path, "tasks", copied), capsys)
    assert refused == "tasks.json lists two tasks named 'return a parcel', 'settle a parcel'"


def test_a_server_s_own_listing_is_read_as_the_tools_it_lists(tmp_path: Path) -> None:
    """What the SDK writes of a ``tools/list`` result holds MCP's own keys beside ``tools``."""
    listed = {
        "_meta": None,
        "ttlMs": 0,
        "cacheScope": "private",
        "resultType": "complete",
        "nextCursor": None,
    }
    library = _library(tmp_path, "tools", lambda document: document | listed)
    assert read_library(library).tools == read_library(PARCELS).tools


def test_one_page_of_a_server_s_listing_is_refused_as_a_part(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    library = _library(tmp_path, "tools", lambda document: document | {"nextCursor": "p2"})
    said = "tools.json: 'nextCursor' names a page more: the listing holds a part"
    assert _refused(library, capsys) == said
