"""Start every test with the package's caches empty, as a run of that test alone starts.

A cached function answers a call it has seen from what an earlier test computed, so the
function beneath it runs for the first test that asks and for no other. The coverage run
then credits that function to the first test alone, and the mutation sweep, which runs a
mutant against the tests credited with its function, runs none of the rest. mutmut 3.10.0
forks each mutant's run from the process that ran the suite once already, so a mutant of a
function a cached one calls is never run: the cache answers from the unmutated code.
"""

from __future__ import annotations

import os
import signal
import sys
from typing import TYPE_CHECKING, Any

import pytest

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

PACKAGE = "valgebra_planning"


def pytest_configure() -> None:
    """Hand ``-X warn_default_encoding`` to each worker, which takes the environment alone."""
    if sys.flags.warn_default_encoding:
        os.environ["PYTHONWARNDEFAULTENCODING"] = "1"


@pytest.fixture(autouse=True)
def _fresh_caches() -> None:
    """Empty the cache of every cached function the package's modules define."""
    for name, module in list(sys.modules.items()):
        if name != PACKAGE and not name.startswith(f"{PACKAGE}."):
            continue
        for value in list(vars(module).values()):
            if getattr(value, "__module__", None) == name and hasattr(value, "cache_clear"):
                value.cache_clear()


@pytest.fixture
def _termination_is_taken() -> Iterator[None]:
    """Fail a test that sends itself a SIGTERM no session takes, which ends the suite's process."""

    def untaken(*_: object) -> None:
        message = "no session took the SIGTERM"
        raise AssertionError(message)

    before = signal.signal(signal.SIGTERM, untaken)
    yield
    signal.signal(signal.SIGTERM, before)


@pytest.fixture(autouse=True)
def _open_questions(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, _fresh_caches: None
) -> Iterator[None]:
    """Hold the mark `left_open` to the tests that ask valgebra a question it leaves undecided.

    What the package does past such an answer, a value drawn or a set spelled again, runs for no
    question valgebra decides. A release deciding one a test needs open leaves the test passing
    and the code it reads unread, so a marked test that asks none is an error: its set is written
    again as one left open. An unmarked test that asks one is an error too, so the marks are all
    of them. A drawn test asks what it draws, and carries none. A mutant asks questions of its
    own, and what the package then does is what catches it, so its run is held to no mark.

    The questions are those of `contracts.emptiness` and `contracts.inside`. A test of an answer
    a module reads from `relation_to` itself states that answer.
    """
    contracts = sys.modules.get(f"{PACKAGE}.contracts")
    drawn = getattr(request.function, "is_hypothesis_test", False)
    if contracts is None or drawn or "__mutmut_" in os.environ.get("MUTANT_UNDER_TEST", ""):
        yield
        return
    left: list[str] = []

    def heard(name: str, ask: Callable[..., str]) -> Callable[..., str]:
        def answered(*sets: Any) -> str:
            answer = ask(*sets)
            if answer == "undecided":
                left.append(name)
            return answer

        return answered

    for name in ("emptiness", "inside"):
        ask = getattr(contracts, name)
        hearing = heard(name, ask)
        for path, module in list(sys.modules.items()):
            if path.startswith(f"{PACKAGE}.") and vars(module).get(name) is ask:
                monkeypatch.setattr(module, name, hearing)
    yield
    if request.node.get_closest_marker("left_open") is None:
        assert not left, "valgebra leaves a question of this test open: mark it `left_open`"
    else:
        assert left, (
            "valgebra decides every question of this test: write its set as one left open, "
            "or drop the mark where it reads nothing past such an answer"
        )
