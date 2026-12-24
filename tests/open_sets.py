"""Schemas whose set valgebra proves neither empty nor inhabited.

A test of what the package does past an answer valgebra leaves undecided, marked `left_open`
(`tests/conftest.py`), takes its set from here, so a release that decides one is met in one place.
"""

from __future__ import annotations

from typing import Any

#: The multiples of 0.3 that are none of 0.6. It holds 0.3, and a draw finds a member.
SPARSE: dict[str, Any] = {"type": "number", "multipleOf": 0.3, "not": {"multipleOf": 0.6}}
#: The multiples of 0.9 that are none of 0.3: there are none.
UNMET: dict[str, Any] = {"type": "number", "multipleOf": 0.9, "not": {"multipleOf": 0.3}}
#: The arrays of three items or more, each 0 or 1 and none repeated: there are none.
UNMET_ARRAY: dict[str, Any] = {
    "type": "array",
    "items": {"type": "integer", "minimum": 0, "maximum": 1},
    "uniqueItems": True,
    "minItems": 3,
}
