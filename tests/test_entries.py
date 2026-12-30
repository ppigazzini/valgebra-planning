"""The changelog's Fixed and Security entries hold what they say of the tree.

`tools/entries.py` asks the same questions of the last release, which no runner holds.
"""

from __future__ import annotations

import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import entries
from entry_probes import PROBES, Probe

CHANGELOG = """# Changelog

## [Unreleased]

### Added

- `plan` reads a clock.

### Fixed

- `check` reads a file twice,
  and once only.

## [0.0.2] - 2026-12-02

### Security

- A proxy holds a call.

### Changed

- A name moves.

## [0.0.1] - 2026-12-01

### Fixed

- A task ends.

[0.0.2]: https://example.com/2
  a line below no heading of an entry
"""


def _doubled(case: Any) -> Any:
    """Return twice ``case``, as a release that adds does."""
    return case + case


def _probe(entry: str, then: Any = 1, now: Any = 2) -> Probe:
    return Probe(entry, _doubled, 1, then, now, 0, 0)


def test_each_unreleased_entry_has_a_probe_the_tree_answers() -> None:
    sections = entries.recorded((entries.ROOT / "CHANGELOG.md").read_text(encoding="utf-8"))
    unreleased, newest = list(sections.values())[:2]
    assert entries.paired(unreleased, PROBES)[1] == []
    # A release's own probes stay until the first fix after it.
    assert len(entries.paired(unreleased or newest, PROBES)[0]) == len(PROBES)
    for probe in (each for each in PROBES if each.windows or sys.platform != "win32"):
        assert entries.answer(probe, probe.case) == probe.now != probe.then
        assert entries.answer(probe, probe.control) == probe.alike


def test_the_entries_read_are_fixed_and_security_in_each_section() -> None:
    assert entries.recorded(CHANGELOG) == {
        "Unreleased": ["`check` reads a file twice, and once only."],
        "0.0.2": ["A proxy holds a call."],
        "0.0.1": ["A task ends."],
    }


def test_an_entry_is_paired_with_the_one_probe_that_opens_as_it_does() -> None:
    named, other = _probe("A proxy"), _probe("A task")
    assert entries.paired(["A proxy holds a call."], [named, other]) == (
        [("A proxy holds a call.", named)],
        [],
    )
    assert entries.paired(["A name moves."], [named, other]) == ([], ["A name moves."])
    assert entries.paired(["A proxy holds a call."], [named, named])[1] == ["A proxy holds a call."]


def test_an_answer_is_a_json_value_or_the_error_the_release_ends_in(
    capsys: pytest.CaptureFixture[str],
) -> None:
    def spoken(case: Any) -> Any:
        print("a line a command prints")
        return (case, {"held": case})

    assert entries.answer(Probe("", spoken, 1, 0, 0, 0, 0), 1) == [1, {"held": 1}]
    # The answers of another release are read off its output, which a question adds nothing to.
    assert capsys.readouterr().out == ""
    assert entries.answer(_probe(""), None) == "raises TypeError"


@pytest.mark.parametrize(
    ("release", "given", "served", "count", "lines"),
    [
        ("0.0.2", [1, 0], False, 1, []),
        (
            "0.0.2",
            [2, 0],
            False,
            1,
            ["`check` reads: 0.0.2 answers the case 2, where the probe says 1"],
        ),
        (
            "0.0.2",
            [1, 5],
            False,
            1,
            ["`check` reads: 0.0.2 answers the control 5, where the probe says 0"],
        ),
        ("0.0.2", [1, 0], True, 1, ["A proxy holds a call....: not one probe opens as this entry"]),
        ("Unreleased", [2, 0], True, 1, []),
        ("Unreleased", [2, 0], False, 0, []),
        (
            "0.0.1",
            [1, 0],
            False,
            2,
            ["A proxy holds a call....: not one probe opens as this entry"],
        ),
        ("0.0.3", [1, 0], False, 0, ["the changelog holds no section of 0.0.3"]),
    ],
)
def test_the_last_release_answers_as_an_entry_says_it_did_and_a_served_one_as_it_does(
    monkeypatch: pytest.MonkeyPatch,
    release: str,
    given: list[Any],
    count: int,
    lines: list[str],
    *,
    served: bool,
) -> None:
    monkeypatch.setattr(entries, "PROBES", (_probe("`check` reads"),))
    read = {"release": release, "answers": {"`check` reads": given}}
    assert entries.differing(read, CHANGELOG, served=served) == (count, lines)


def test_a_problem_is_printed_and_exits_1(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    (tmp_path / "CHANGELOG.md").write_text(CHANGELOG, encoding="utf-8")
    monkeypatch.setattr(entries, "ROOT", tmp_path)
    monkeypatch.setattr(entries, "PROBES", (_probe("`check` reads"),))
    read = {"release": "0.0.2", "answers": {"`check` reads": [1, 0]}}
    monkeypatch.setattr(entries, "of", lambda _: read)
    assert entries.main(["--against", "last"]) == 0
    assert capsys.readouterr().out == "1 entries asked of 0.0.2: 0 problems\n"
    assert entries.main(["--served", "last"]) == 1
    assert capsys.readouterr().out == (
        "A proxy holds a call....: not one probe opens as this entry\n"
        "1 entries asked of 0.0.2: 1 problems\n"
    )


@pytest.mark.skipif(sys.platform == "win32", reason="an environment's interpreter lies elsewhere")
def test_a_release_is_asked_in_its_own_environment(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    held = entries.of(Path(sys.prefix))
    # `test_each_unreleased_entry_has_a_probe_the_tree_answers` asks this process the same.
    assert held["release"] == version("valgebra-planning")
    assert held["answers"] == {probe.entry: [probe.now, probe.alike] for probe in PROBES}
    monkeypatch.setattr(entries, "of", {Path(sys.prefix): held}.__getitem__)
    # Asked as the last release, the tree gives each unreleased entry's own answer, a problem.
    status = entries.main(["--against", sys.prefix])
    said = capsys.readouterr().out.splitlines()[-1]
    assert f" entries asked of {held['release']}: " in said
    assert status == (not said.endswith(" 0 problems"))
