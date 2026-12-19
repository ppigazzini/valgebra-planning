"""The boundary: every name this package takes from valgebra and valgebra-jsonschema.

No other module imports either package, so a rename upstream is one edit here, and
`tests/test_boundaries.py` holds that line.
"""

from __future__ import annotations

from valgebra import (
    ValidationError,
    Validator,
    anything,
    complement,
    intersection,
    nothing,
    recursive,
    union,
)
from valgebra_jsonschema import (
    ANNOTATIONS,
    ARRAY,
    BOOLEAN,
    INTEGER,
    JSON,
    NULL,
    NUMBER,
    OBJECT,
    REFUSED,
    STRING,
    SUPPORTED,
    Compiler,
    Tool,
    Unsupported,
    closed,
    compile_schema,
    compile_with_fallbacks,
    ecma,
    finite,
    interval,
    json_key,
    length,
    older,
    read_tool,
    upgrade,
)
from valgebra_jsonschema.sample import Sampler

__all__ = [
    "ANNOTATIONS",
    "ARRAY",
    "BOOLEAN",
    "INTEGER",
    "JSON",
    "NULL",
    "NUMBER",
    "OBJECT",
    "REFUSED",
    "STRING",
    "SUPPORTED",
    "Compiler",
    "Sampler",
    "Tool",
    "Unsupported",
    "ValidationError",
    "Validator",
    "anything",
    "closed",
    "compile_schema",
    "compile_with_fallbacks",
    "complement",
    "ecma",
    "finite",
    "intersection",
    "interval",
    "json_key",
    "length",
    "nothing",
    "older",
    "read_tool",
    "recursive",
    "union",
    "upgrade",
]
