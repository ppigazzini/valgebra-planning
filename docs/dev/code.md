# Code

How the package's modules are cut, and the Python they are written in: what each private module
holds, what is kept whole and why, and each idiom refused with the count or the test refusing it.
A proposal to cut a module again, or to take an idiom, starts here.

## Modules

A public module holds what [the API page](../api.md) lists for it, each name defined in it, as
`tests/test_api.py` holds; `tools/api_changes.py` reads a module's API from those definitions. A
module whose name begins with an underscore serves the others and is not public.

`_orders.py` holds the states a policy may be in while calls overlap, for the gate in `proxy.py`,
which sends the calls and reads the clock.

The planner is cut by what each part does with a search:

| module | what it holds |
|---|---|
| `planner.py` | `plan`, what it returns, and the order of its searches |
| `_reach.py` | the tools a program may call to some end, read before the search |
| `_search.py` | the search: a state, and the calls, tests and stops written from it |
| `_ranking.py` | the program returned among those a search finds |
| `_tidying.py` | the program found, rewritten where the verifier reads it the same |
| `_reasons.py` | why a search found no program |

No module imports, at run time, one that imports it: `_ranking` and `_tidying` name `_Search`
and `_State` in annotations alone, imported under `TYPE_CHECKING`. A name one module defines and
another imports is a binding in each, so a test replacing a function the search calls replaces
every binding (`tests/rebinding.py`).

Two things stay whole:

- **`_Search`**, 87 methods over 45 fields in 1,860 lines. The methods call each other from
  `solve` down to a call or a test and back, and the fields are the memo they share. Split into
  mixins by concern, a method calling another mixin's leaves ty nothing to check the call against
  but a protocol restating that method's signature. Reference type checkers keep such a class
  whole: mypy 2.5.0's `TypeChecker` holds 238 methods, pydantic 2.14.4's `GenerateSchema` 71.
- **`verify.py`**. The public values of a verification are defined in it, as `tests/test_api.py`
  asks of a listed name, and `_Walk` builds them, so the walk cannot leave the module without an
  import cycle. The helpers that could leave, 592 lines, serve the walk alone, and a module of
  them would hold no concern of its own.

## Idioms

The floor is Python 3.11. The releases supported are CPython's, on CPython's calendar, as
[valgebra's releasing page](https://github.com/ppigazzini/valgebra/blob/main/docs/dev/releasing.md#which-interpreters-a-release-supports)
sets them for valgebra, valgebra-jsonschema and this package alike: the first release after 3.11's
last security release, which PEP 664 schedules for October 2027, drops it, valgebra first. ruff's
`select = ["ALL"]` at `target-version = "py311"` holds the idioms that version allows,
pyupgrade's among them. The floors after it take more:

- 3.12: type parameters and the `type` statement (PEP 695), which ruff's `UP040`, `UP046` and
  `UP047` write in place of `TypeAlias` and `TypeVar` once `target-version` moves.
- 3.14: deferred annotations (PEP 649, PEP 749), which leave `from __future__ import
  annotations` nothing to do.
- 3.15: explicit lazy imports (PEP 810), which would take the place of the imports of the `mcp`
  extra and of asyncio written inside the functions needing them, and of their seven
  `noqa: PLC0415`.

Refused, each with what refuses it:

- **`match` on a program's ending.** On CPython 3.15.2 under cachegrind, a class pattern takes 46
  instructions a dispatch more than the `isinstance` chain it would replace, 1.027 of its 1,710,
  and a pattern reading fields by keyword 326 more, 1.191. The chain stays.
- **`functools.cached_property` for a cache on a frozen dataclass.** The classes are slotted, so
  they hold no `__dict__` for it, and mutmut mutates no function under a decorator but
  `staticmethod` and `classmethod`. A cache is a field holding a tuple of one, filled through
  `object.__setattr__`, as `Slot` and `Contract` keep their readings.
- **ruff 0.17.7's preview rules.** The docstring sections of `DOC201`, `DOC402` and `DOC501`
  are a form [the writing rules](writing.md) do not use. `PLR6104` would write `held |= found`
  for `held = held | found`, and `|=` changes a mapping the caller holds where `|` builds a
  new one. `B909` flags a worklist that grows while it is read, which a breadth-first walk is.
  `B901` flags a generator returning a value, which `yield from` reads in the run. `RUF105`
  asks for `# ruff: ignore` in place of `# noqa`; stable ruff reads both, and the rule is taken
  when it leaves preview.
