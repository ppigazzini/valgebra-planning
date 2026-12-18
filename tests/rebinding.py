"""Replace a name in each module of the planner binding it, as a test of what the search calls does.

A name the planner's modules define or import is a binding in each module reading it, so a test
replacing a function the search calls replaces every binding, and each reader calls the
replacement.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from valgebra_planning import _ranking, _reach, _reasons, _search, _tidying, planner

if TYPE_CHECKING:
    import pytest

#: The modules the planner is cut into.
PLANNER = (planner, _ranking, _tidying, _reach, _search, _reasons)


def rebind(patch: pytest.MonkeyPatch, name: str, value: object) -> None:
    """Bind ``name`` to ``value`` through ``patch`` in each module of the planner binding it."""
    held = [module for module in PLANNER if name in vars(module)]
    assert held, name
    for module in held:
        patch.setattr(module, name, value)
