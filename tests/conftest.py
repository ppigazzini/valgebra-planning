"""Start every test with the package's caches empty, as a run of that test alone starts.

A cached function answers a call it has seen from what an earlier test computed, so the
function beneath it runs for the first test that asks and for no other. The coverage run
then credits that function to the first test alone, and the mutation sweep, which runs a
mutant against the tests credited with its function, runs none of the rest. mutmut 3.10.0
forks each mutant's run from the process that ran the suite once already, so a mutant of a
function a cached one calls is never run: the cache answers from the unmutated code.
"""

from __future__ import annotations

import sys

import pytest

PACKAGE = "valgebra_planning"


@pytest.fixture(autouse=True)
def _fresh_caches() -> None:
    """Empty the cache of every cached function the package's modules define."""
    for name, module in list(sys.modules.items()):
        if name != PACKAGE and not name.startswith(f"{PACKAGE}."):
            continue
        for value in list(vars(module).values()):
            if getattr(value, "__module__", None) == name and hasattr(value, "cache_clear"):
                value.cache_clear()
