"""A library on disk: a server's tool list, the tasks over it and the rules each is held to.

A library is a directory. ``tools.json`` holds a server's ``tools/list`` result, ``{"tools":
[...]}``, ``"trusted": true`` where the server's annotations are trusted, and
``"closedResults": true`` where each whole result is read closed, an assumption about the
server (`valgebra_planning.contracts.read_contract`), ``"afterViolation"``, the tools a proxy
calls after a violation (`after_violation`), ``"preempts"``, the tools a proxy sends at once,
past the order a policy's calls hold (`preempts`), ``"settles"``, the tools whose calls that
timed out each tool ends (`settles`), ``"nonTextBlocks"``, the tools whose blocks other than text
a proxy keeps (`non_text_blocks`), ``"errorTexts"``, the set each tool's
error text lies in to be passed on (`error_texts`), ``"forwardsElicitation"``, what each tool's
server may ask a person through a proxy, a form's answers or a URL (`forwards_elicitation`),
``"refuses"``, the
tools that refuse some arguments their contract admits, each read with its contract's
`refuses` set, and ``"refusalTexts"``, the set each of those tools' refusal text lies in, at
which a run ends a retry's attempts (`refusal_texts`), and ``"mints"``, the fields of each tool's
result where no two calls return one value, as a handle's a tool creates
(`valgebra_planning.contracts.minting`), and ``"echoes"``, the fields that repeat an argument of the
call (`valgebra_planning.contracts.echoing`), and ``"instructions"``, the words a proxy gives an
agent on the server (`instructions`). ``tasks.json``
holds ``{"tasks": [...]}``, each task its ``name``, the JSON Schema of each input in ``inputs``
and of the ``goal``, the rules it names, ``errors`` (any tool may fail), ``policies`` and
``flows`` by name, and ``types``, the file of observed calls its types are mined from, and
``depth``, the calls and tests a path of its program may take where it sets its own bound; a tool
listed without an ``outputSchema`` gets one shaped from its results in those observed calls, an
assumption (`valgebra_planning.mining.infer_outputs`). ``policies.json`` and ``flows.json`` hold
the rules a task names, as `valgebra_planning.policy.read_policy` and
`valgebra_planning.flows.read_flow` read them. ``sets.json`` holds ``{"sets": {name: schema}}``,
the sets a program tests a value against by name, `if c1 in sets.within_reach:`, as
`valgebra_planning.contracts.read_sets` reads them.
"""

from __future__ import annotations

import functools
import hashlib
import json
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, NamedTuple, TypeVar

from valgebra_planning._valgebra import (
    Unsupported,
    ValidationError,
    Validator,
    closed,
    compile_schema,
)
from valgebra_planning.contracts import (
    Contract,
    Postcondition,
    Slot,
    Task,
    by_name,
    echoing,
    fixes,
    flag,
    keying,
    keys_read,
    minting,
    read_contract,
    read_postcondition,
    read_sets,
    read_task,
    refused_at,
    unshadowed,
)
from valgebra_planning.flows import Flow, check_flow, read_flow
from valgebra_planning.policy import (
    Policy,
    check_after_violation,
    check_policy,
    check_settles,
    read_policy,
)
from valgebra_planning.program import SETS, aliases

if TYPE_CHECKING:
    from valgebra_planning.mining import Types

__all__ = [
    "BLOCK_TYPES",
    "MEDIA_BLOCKS",
    "Library",
    "Problem",
    "Written",
    "after_violation",
    "asked_sets",
    "askings",
    "asserts_format",
    "digest",
    "error_texts",
    "forwards_elicitation",
    "non_text_blocks",
    "passed_blocks",
    "preempts",
    "read_library",
    "reads_closed",
    "refusal_texts",
    "settled_tools",
    "settles",
    "tool_names",
    "tool_schemas",
]


@dataclass(frozen=True, slots=True)
class Problem:
    """A task and the rules a program for it is held to."""

    task: Task
    errors: bool = False
    policies: tuple[Policy, ...] = ()
    flows: tuple[Flow, ...] = ()
    types: Types | None = None
    #: The calls and tests a path may take where the task sets its own bound.
    depth: int | None = None
    #: The library's postconditions, which every task's programs are verified and run under.
    postconditions: tuple[Postcondition, ...] = ()


class Written(NamedTuple):
    """A schema a library's author writes beside its tools', as written.

    A contract keeps its tool's entry (`valgebra_planning.contracts.Contract.listing`), and what
    is read of any other schema is its set: the text says which keywords its draft ignores.
    """

    #: The set, the task or the rule holding it, as a finding names one.
    where: str
    #: The keys and the places in lists that lead to it in that entry of its file.
    path: tuple[str | int, ...]
    schema: object

    @property
    def at(self) -> str:
        """Return the JSON pointer to it in that entry (RFC 6901, §3)."""
        steps = (str(step).replace("~", "~0").replace("/", "~1") for step in self.path)
        return "".join(f"/{step}" for step in steps)


#: The keys of a transition that hold a schema.
_GUARDS = ("arguments", "result")


_Specs = tuple[Mapping[str, Any], ...]
#: What a library's files list beside its tools, as their readers read them: the sets, the
#: postconditions, the policies, the flow rules and the tasks.
_Entries = tuple[Mapping[str, object], _Specs, _Specs, _Specs, _Specs]
_NONE: _Entries = MappingProxyType({}), (), (), (), ()


@dataclass(frozen=True, slots=True)
class Library:
    """The tools of a library, by name, and its problems, in the order the file lists them."""

    tools: Mapping[str, Contract]
    problems: tuple[Problem, ...]
    #: Every policy and flow rule the library defines, by name, whether a task names it or not.
    policies: Mapping[str, Policy] = field(default_factory=dict)
    flows: Mapping[str, Flow] = field(default_factory=dict)
    #: The postconditions ``tools.json`` declares, in the order it lists them.
    postconditions: tuple[Postcondition, ...] = ()
    #: The sets ``sets.json`` names, each a program may test a value against. No tool takes one,
    #: so what reads the library's tools reads none of them.
    sets: Mapping[str, Slot] = field(default_factory=dict)
    #: Whether each schema its files write beside the tools' (`written`) asserts ``format``.
    asserted: bool = False
    #: The entries of those files, which `written` reads.
    _entries: _Entries = field(default=_NONE, repr=False)

    def written(self) -> Iterator[Written]:
        """Yield each schema the library's files write beside the tools', as written."""
        sets, postconditions, policies, flows, tasks = self._entries
        for name, schema in sets.items():
            yield Written(f"set {name}", (), schema)
        for spec in postconditions:
            where = f"postcondition of {spec['after']} on {spec['read']}"
            yield from _under(where, (), spec, ("when", "shows"))
        for spec in policies:
            where = f"policy {spec['name']}"
            for index, transition in enumerate(spec["transitions"]):
                yield from _under(where, ("transitions", index), transition, _GUARDS)
        for spec in flows:
            yield from _under(f"flow {spec['name']}", (), spec, ("endorsed",))
        for spec in tasks:
            where, inputs, stops = f"task {spec['name']}", spec["inputs"], spec.get("stops") or {}
            if by_name(inputs):
                yield from _under(where, ("inputs",), inputs, inputs)
            else:
                yield Written(where, ("inputs",), inputs)
            yield from _under(where, (), spec, ("goal",))
            for index, schema in enumerate(spec.get("goals", ())):
                yield Written(where, ("goals", index), schema)
            yield from _under(where, ("stops",), stops, stops)

    def problem(self, name: str) -> Problem:
        """Return the problem whose task is ``name``; raise `KeyError` naming it otherwise."""
        for problem in self.problems:
            if problem.task.name == name:
                return problem
        raise KeyError(name)


#: The keys a task reads.
_TASK_KEYS = frozenset(
    {
        "name",
        "inputs",
        "goal",
        "goals",
        "errors",
        "policies",
        "flows",
        "types",
        "depth",
        "stops",
        "constants",
        "fresh",
        "reads",
    }
)


_TEXT = {"type": "string"}
_TEXTS = {"type": "array", "items": _TEXT}
_TEXT_BY_NAME = {"type": "object", "additionalProperties": _TEXT}
_OBJECT = {"type": "object"}


def _file(key: str, item: dict[str, Any], **beside: Any) -> dict[str, Any]:
    """Return the shape of a file: an object whose list at ``key`` holds ``item``s."""
    return {"type": "object", "properties": {key: {"type": "array", "items": item}, **beside}}


#: The shape of each library file, by the key it lists under, as JSON Schema: each container a
#: reader reads into and each key a reader takes without checking that it is there. A reader
#: checks the rest with its own words: the keys it reads, a task's name and inputs, its goals,
#: its depth and its flags, and a listing's flags and lists of tools.
_SHAPES: dict[str, dict[str, Any]] = {
    "tools": _file(
        "tools",
        {
            "type": "object",
            "required": ["name", "inputSchema"],
            "properties": {
                "name": _TEXT,
                "inputSchema": _OBJECT,
                "outputSchema": _OBJECT,
                "annotations": _OBJECT,
            },
        },
        postconditions={"items": _OBJECT},
        mints={"type": "object", "additionalProperties": _TEXTS},
        idempotencyKeys=_TEXT_BY_NAME,
        echoes={"type": "object", "additionalProperties": _TEXT_BY_NAME},
        instructions=_TEXT,
    ),
    "tasks": _file(
        "tasks",
        {
            "type": "object",
            "properties": {
                "name": _TEXT,
                "inputs": _OBJECT,
                "stops": _OBJECT,
                "constants": {"type": "object", "additionalProperties": _OBJECT},
                "fresh": {"type": "object", "additionalProperties": _TEXTS},
                "reads": _TEXTS,
                "policies": _TEXTS,
                "flows": _TEXTS,
                "types": _TEXT,
            },
        },
    ),
    "policies": _file(
        "policies",
        {
            "type": "object",
            "required": ["name", "initial", "bad", "transitions"],
            "properties": {
                "name": _TEXT,
                "initial": _TEXT,
                "bad": _TEXTS,
                "pending": _TEXTS,
                "transitions": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["from", "to"],
                        "properties": {"from": _TEXT, "to": _TEXT, "tool": _TEXT, "hint": _TEXT},
                    },
                },
            },
        },
    ),
    "flows": _file(
        "flows",
        {
            "type": "object",
            "required": ["name", "sources", "sink"],
            "properties": {
                "name": _TEXT,
                "sources": _TEXTS,
                "sink": {
                    "type": "object",
                    "required": ["tool", "argument"],
                    "properties": {"tool": _TEXT, "argument": _TEXT},
                },
            },
        },
    ),
    "sets": {
        "type": "object",
        "properties": {
            "sets": {"type": "object", "additionalProperties": {"type": ["object", "boolean"]}}
        },
    },
    # An observation holds the inputs a run started with or names the tool it called; each is
    # typed apart from the choice, so a failure is named where it lies.
    "calls": _file(
        "calls",
        {
            "type": "object",
            "properties": {"inputs": _OBJECT, "tool": _TEXT},
            "anyOf": [{"required": ["inputs"]}, {"required": ["tool"]}],
        },
    ),
}


@functools.cache
def _shape(key: str) -> Validator[Any]:
    """Return the set of documents a library file listing under ``key`` may hold."""
    return compile_schema(_SHAPES[key])


def _once(members: list[tuple[str, Any]]) -> dict[str, Any]:
    """Return the object holding ``members``; a key two of them take is a `ValueError`."""
    held = dict(members)
    if len(held) < len(members):
        counts = Counter(key for key, _ in members)
        twice = ", ".join(repr(key) for key, count in counts.items() if count > 1)
        message = f"an object holds more than one {twice}"
        raise ValueError(message)
    return held


def _unnumbered(token: str) -> Any:
    """Refuse ``token``, `Infinity`, `-Infinity` or `NaN`, which Python's `json` reads.

    JSON has none of them (RFC 8259, §6), so a file holding one is no JSON text.
    """
    message = f"{token} is no JSON value"
    raise ValueError(message)


def _document(
    path: Path, keys: frozenset[str], shape: str, *, optional: bool = False
) -> dict[str, Any]:
    """Return the JSON object a library file holds, its keys held to ``keys``.

    An absent file lists nothing where it is ``optional``, and is a `ValueError` otherwise. So
    is one that is there and unread, a link to no file among them, that is no JSON text, as one
    holding `Infinity` or `NaN`, which Python reads, that nests deeper than Python reads, or that
    holds a key twice in one object, of which Python keeps the last: each would hold a call to
    less than the library says. One of another shape
    than the file listing under ``shape`` holds is refused naming the place it first fails, as
    valgebra names it: a `ValueError` where a key a reader takes is missing and a `TypeError`
    otherwise, as the readers refuse their own.
    """
    try:
        document = json.loads(
            path.read_text(encoding="utf-8"), object_pairs_hook=_once, parse_constant=_unnumbered
        )
    except (OSError, ValueError, RecursionError) as unread:
        if optional and isinstance(unread, FileNotFoundError) and not path.is_symlink():
            return {shape: []}
        message = f"{path.name}: {unread}"
        raise ValueError(message) from unread
    try:
        _shape(shape).validate(document, limit=1)
    except ValidationError as failed:
        message = f"{path.name}: {failed.message}"
        raise (ValueError if failed.code == "missing_key" else TypeError)(message) from None
    if shape == "tools":
        if document.get("nextCursor") is not None:
            message = f"{path.name}: 'nextCursor' names a page more: the listing holds a part"
            raise ValueError(message)
        document = {key: value for key, value in document.items() if key not in _LISTED_KEYS}
    keys_read(document, keys, path.name)
    return document


def _listed(path: Path, key: str, *, optional: bool = False) -> list[Any]:
    """Return what a file lists under ``key``; one without the list is a `ValueError` naming it."""
    document = _document(path, frozenset({key}), key, optional=optional)
    if key not in document:
        empty = "an empty object" if key == SETS else "an empty list"
        message = f"{path.name} holds no {key!r}, {empty} where there is none"
        raise ValueError(message)
    return document[key]


#: The keys of ``tools.json``: the listing, and how the library reads its server's tools.
_TOOLS_KEYS = frozenset(
    {
        "tools",
        "trusted",
        "assertFormat",
        "closedResults",
        "postconditions",
        "afterViolation",
        "preempts",
        "settles",
        "nonTextBlocks",
        "errorTexts",
        "forwardsElicitation",
        "refuses",
        "refusalTexts",
        "mints",
        "idempotencyKeys",
        "echoes",
        "instructions",
    }
)
#: The keys MCP gives a ``tools/list`` result beside ``tools`` (MCP 2026-07-28, `ListToolsResult`):
#: a server's own answer, saved as it came, is a listing, and says nothing of a rule.
_LISTED_KEYS = frozenset({"_meta", "cacheScope", "nextCursor", "resultType", "ttlMs"})


def asserts_format(directory: Path) -> bool:
    """Return whether a library reads ``format`` as an assertion: ``"assertFormat": true``.

    A caller reading a live server's tools for the library reads them with it, as
    `valgebra_planning.servers.read_server` takes it, so every set the library holds is read
    alike.
    """
    return flag(
        _document(directory / "tools.json", _TOOLS_KEYS, "tools"), "assertFormat", "tools.json"
    )


def reads_closed(directory: Path) -> bool:
    """Return whether a library reads each whole result closed: ``"closedResults": true``.

    A caller reading a live server's tools for the library reads them with it, as
    `valgebra_planning.servers.read_server` takes it.
    """
    return flag(
        _document(directory / "tools.json", _TOOLS_KEYS, "tools"), "closedResults", "tools.json"
    )


def tool_names(named: object, what: str) -> frozenset[str]:
    """Return the tools ``named`` lists for the rule ``what``; refuse anything but such a list."""
    return _names_in(named, f"{what} is a list of tool names, not {named!r}")


def _names_in(named: object, refusal: str) -> frozenset[str]:
    """Return the strings ``named`` lists; refuse anything but such a list in ``refusal``'s words.

    A string is an iterable of its letters and a mapping of its keys, and neither lists names.
    """
    listed = isinstance(named, Iterable) and not isinstance(named, (str, Mapping))
    names = tuple(named) if listed else ()
    if not listed or not all(isinstance(name, str) for name in names):
        raise TypeError(refusal)
    return frozenset(names)


def _named(directory: Path, key: str) -> frozenset[str]:
    """Return the tool names ``tools.json`` lists at ``key``, as `tool_names` reads them."""
    named = _document(directory / "tools.json", _TOOLS_KEYS, "tools").get(key, [])
    return tool_names(named, f"tools.json: {key!r}")


def after_violation(directory: Path) -> frozenset[str]:
    """Return the tools a proxy calls after a violation: ``"afterViolation": [...]``.

    Once a result takes a policy to a bad state the proxy refuses every later call but these,
    as a robot's stop; each is a tool no policy reads, which `valgebra_planning.proxy.Gate`
    holds when it is built.
    """
    return _named(directory, "afterViolation")


def preempts(directory: Path) -> frozenset[str]:
    """Return the tools a proxy sends at once, past the order: ``"preempts": [...]``.

    A call a policy reads holds the proxy's gate in order until it is answered, and a robot's
    stop must act while such a call is in flight; a proxy sends these at once, and a policy
    reading one holds every order it may take beside the call it overtook. Every tool of
    ``"afterViolation"`` is one too.
    """
    return _named(directory, "preempts")


def settles(directory: Path) -> dict[str, dict[str, frozenset[str]]]:
    """Return the tools whose lost calls each tool ends: ``"settles": {tool: [...]}``.

    Each stands with the arguments a call ends the calls agreeing on, which an object in place of
    the list names, as ``{"stop_arm": {"move_arm": ["arm"]}}`` of a robot whose arms stop apart: a
    stop that leaves the argument out ends the motion of each. A list names none, and a call ends
    every call of the tool.

    A call that timed out may act at any later time, so a policy and a fresh rule are held as if
    it may until a call to a tool named for it here, sent since, answers with a result. The claim
    is the library's: once such a call acts, no call lost before it was sent acts or ends. It is
    true of a stop that ends each walk and answers once the robot stands, and never of a read
    (`valgebra_planning.policy.check_settles`).
    """
    return _settled(_document(directory / "tools.json", _TOOLS_KEYS, "tools"))


def _settled(document: Mapping[str, Any]) -> dict[str, dict[str, frozenset[str]]]:
    """Return what `settles` reads of a library's ``tools.json``."""
    return settled_tools(document.get("settles", {}), "tools.json: 'settles'")


def settled_tools(named: object, what: str) -> dict[str, dict[str, frozenset[str]]]:
    """Return the tools ``named`` holds for each tool, for the rule ``what``; refuse any other.

    Each stands with the arguments the two calls agree on, none where a list names it.
    """
    refusal = (
        f"{what} maps a tool's name to a list of tool names, or to an object of each one's "
        f"arguments the two agree on, not {named!r}"
    )
    if not isinstance(named, Mapping):
        raise TypeError(refusal)
    held: dict[str, dict[str, frozenset[str]]] = {}
    for tool, ended in named.items():
        if isinstance(ended, Mapping):
            held[tool] = {name: _names_in(agreed, refusal) for name, agreed in ended.items()}
        else:
            held[tool] = dict.fromkeys(_names_in(ended, refusal), frozenset())
    return held


#: The blocks other than text a tool's result may hold (MCP 2026-07-28, Tool Result).
BLOCK_TYPES = frozenset({"image", "audio", "resource_link", "resource"})
#: The blocks a tool ``"nonTextBlocks"`` lists by name passes: media, never a resource's text.
MEDIA_BLOCKS = frozenset({"image", "audio"})


def instructions(directory: Path) -> str | None:
    """Return what a proxy tells an agent of its server: ``"instructions": "..."``, or None.

    A server's own, which its opening answer holds, are text it may change at any time, so a proxy
    passes none of them on. The library's are its author's, as a tool's words are.
    """
    return _document(directory / "tools.json", _TOOLS_KEYS, "tools").get("instructions")


def non_text_blocks(directory: Path) -> dict[str, frozenset[str]]:
    """Return the blocks other than text a proxy answers each tool with: ``"nonTextBlocks"``.

    A proxy answers a result with the checked value as its text, and keeps a block that is not
    text, as a camera's image no check reads, only for a tool named here and only of a type
    named for it. A list names tools whose image and audio pass; an object maps a tool to the
    block types it passes, an embedded resource or a resource link only where named, since
    either holds text no check reads. A type MCP names no such block is a `ValueError`.
    """
    named = _document(directory / "tools.json", _TOOLS_KEYS, "tools").get("nonTextBlocks", [])
    return passed_blocks(named, "tools.json: 'nonTextBlocks'")


def passed_blocks(named: object, what: str) -> dict[str, frozenset[str]]:
    """Return the block types each tool of ``named`` passes, as `non_text_blocks` reads them.

    A tool listed by name passes image and audio. ``what`` names the rule in a refusal.
    """
    refusal = f"{what} is a list of tool names or maps a tool's name to block types, not {named!r}"
    if not isinstance(named, Mapping):
        return dict.fromkeys(_names_in(named, refusal), MEDIA_BLOCKS)
    passed = {tool: _names_in(kinds, refusal) for tool, kinds in named.items()}
    for tool, kinds in passed.items():
        if unknown := sorted(kinds - BLOCK_TYPES):
            message = f"{what} names {unknown[0]!r} for {tool}, no block type"
            raise ValueError(message)
    return passed


def forwards_elicitation(directory: Path) -> dict[str, dict[str, Any]]:
    """Return what each tool's server may ask a person: ``"forwardsElicitation": {tool: ...}``.

    Each tool maps to the JSON Schema of the answers a form may ask for under ``"form"``, and of
    the URLs a person may be sent to under ``"url"``, one or both. A proxy forwards a request a
    call to such a tool is answered with, a form whose answers lie inside ``"form"`` or a URL
    inside ``"url"`` (`valgebra_planning.proxy.Asking`), and holds the answers that resume it to
    what was asked; any other request for input is refused. A tool mapped to anything else, to
    no key, or to a key other than those, is a `TypeError`, and a schema valgebra does not read,
    as one naming a ``format`` it does not assert, is `Unsupported` (`asked_sets`).
    """
    named = _document(directory / "tools.json", _TOOLS_KEYS, "tools").get("forwardsElicitation", {})
    asked = askings(named, "tools.json: 'forwardsElicitation'")
    for asking in asked.values():
        asked_sets(asking)
    return asked


def askings(named: object, what: str) -> dict[str, dict[str, Any]]:
    """Return what ``named`` lets each tool's server ask, as `forwards_elicitation` reads it.

    ``what`` names the rule in a refusal.
    """
    if not isinstance(named, Mapping) or not all(
        isinstance(asking, Mapping)
        and asking
        and _ASKED.issuperset(asking)
        and all(isinstance(schema, (dict, bool)) for schema in asking.values())
        for asking in named.values()
    ):
        message = (
            f"{what} maps a tool's name to the JSON Schema of its 'form', its 'url' or both, "
            f"not {named!r}"
        )
        raise TypeError(message)
    return {tool: dict(asking) for tool, asking in named.items()}


def asked_sets(named: Mapping[str, object]) -> tuple[Validator[Any] | None, Validator[Any] | None]:
    """Return the answers a form may ask for and the URLs a person may be sent to, as named.

    A form's answers are read closed, as a form asks only the fields it names, and each set with
    its ``format`` asserted, so a ``format`` valgebra does not assert is `Unsupported` and not
    a word that bounds nothing. A mode ``named`` leaves out is None.
    """
    form, url = named.get("form"), named.get("url")
    return (
        None if form is None else compile_schema(closed(form), assert_format=True),
        None if url is None else compile_schema(url, assert_format=True),
    )


#: What a library names a tool's server may ask a person: a form's answers, and a URL.
_ASKED = frozenset({"form", "url"})


def error_texts(directory: Path) -> dict[str, Any]:
    """Return the set each tool's error text lies in: ``"errorTexts": {tool: schema}``.

    A proxy passes on an error a tool answers where its text lies in the JSON Schema named for
    the tool, as an enum of the failures it reports, and answers any other with a fixed text.
    """
    named = _document(directory / "tools.json", _TOOLS_KEYS, "tools").get("errorTexts", {})
    return tool_schemas(named, "tools.json: 'errorTexts'")


def tool_schemas(named: object, what: str) -> dict[str, Any]:
    """Return the JSON Schema ``named`` gives each tool for the rule ``what``; refuse any other."""
    if not isinstance(named, Mapping) or not all(
        isinstance(schema, (dict, bool)) for schema in named.values()
    ):
        message = f"{what} maps a tool's name to a JSON Schema, not {named!r}"
        raise TypeError(message)
    return dict(named)


def refusal_texts(directory: Path) -> dict[str, Any]:
    """Return the set each tool's refusal text lies in: ``"refusalTexts": {tool: schema}``.

    A run ends a retry's attempts at an error whose text lies in the JSON Schema named for the
    tool, which the same arguments answer again. Each tool named is one ``"refuses"`` lists, as
    `valgebra_planning.run.run` takes a refusal text for no other; a name there is otherwise a
    `ValueError`.
    """
    return _refused_texts(_document(directory / "tools.json", _TOOLS_KEYS, "tools"))


def _refused_texts(document: Mapping[str, Any]) -> dict[str, Any]:
    """Return what `refusal_texts` reads of a library's ``tools.json``."""
    texts = tool_schemas(document.get("refusalTexts", {}), "tools.json: 'refusalTexts'")
    refuses = tool_names(document.get("refuses", []), "tools.json: 'refuses'")
    if unknown := sorted(set(texts) - refuses):
        message = f"tools.json: 'refusalTexts' names a tool 'refuses' does not: {unknown}"
        raise ValueError(message)
    return texts


def _goals(spec: Mapping[str, Any]) -> list[Any]:
    """Return a task's goals in the order it prefers them: its `goal`, or its `goals`."""
    where = f"task {spec.get('name')!r}"
    if ("goal" in spec) == ("goals" in spec):
        msg = f"{where} names a `goal` or its `goals` in order, one of the two"
        raise ValueError(msg)
    if "goal" in spec:
        return [spec["goal"]]
    goals = spec["goals"]
    if not isinstance(goals, list) or not goals:
        msg = f"{where}: `goals` is a list of JSON Schemas, the first preferred"
        raise TypeError(msg)
    return goals


_Rule = TypeVar("_Rule", Policy, Flow)


def _by_name(kinds: str, rules: Iterable[_Rule]) -> dict[str, _Rule]:
    """Return rules by name; two of one name are a `ValueError` naming it.

    A task names its rules by name, and a proxy keeps what a fresh rule's sources returned by
    the rule's name, so two rules of one name would hold one task to the last alone and share
    one store between two rules: the second of two ``measured`` rules from two sources admitted
    a value the first's source never returned.
    """
    named: dict[str, _Rule] = {}
    for rule in rules:
        if rule.name in named:
            message = f"two {kinds} are named {rule.name!r}: a name is one rule's"
            raise ValueError(message)
        named[rule.name] = rule
    return named


def _named_by(
    task: Task, kinds: str, rules: Mapping[str, _Rule], names: list[str]
) -> tuple[_Rule, ...]:
    """Return the rules ``task`` names, in its order; one the library lacks is a `ValueError`."""
    if missing := [name for name in names if name not in rules]:
        message = (
            f"task {task.name!r} names {', '.join(map(repr, missing))}, which {kinds}.json lacks"
        )
        raise ValueError(message)
    return tuple(rules[name] for name in names)


def _held_tasks(specs: list[Any]) -> list[Any]:
    """Return the tasks ``tasks.json`` lists, each held to the keys a task is read by.

    A key no reader reads is a `ValueError`, and so are a task lacking its name or its inputs,
    which it is read by, and a depth that is no positive integer; two tasks of one name are one
    too, since a program is held to the rules of the task it is named for.
    """
    counts = Counter(spec.get("name") for spec in specs)
    if twice := sorted(name for name, count in counts.items() if name is not None and count > 1):
        message = f"tasks.json lists two tasks named {', '.join(map(repr, twice))}"
        raise ValueError(message)
    for spec in specs:
        where = f"task {spec.get('name')!r}"
        keys_read(spec, _TASK_KEYS, where)
        if missing := [key for key in ("name", "inputs") if key not in spec]:
            message = f"{where} names no {missing[0]!r}"
            raise ValueError(message)
        depth = spec.get("depth")
        if depth is not None and (type(depth) is not int or depth < 1):
            message = f"{where}: 'depth' is a positive integer, not {depth!r}"
            raise ValueError(message)
    return specs


def digest(directory: Path) -> str:
    """Return what tells a library's rules from others: 16 hexadecimal digits of their SHA-256.

    It is of the documents a proxy's rules are read from, `tools.json`, `policies.json`,
    `flows.json`, `sets.json` and each log of observed calls a task names, each as JSON writes it
    with its keys sorted, so a file laid out anew has the digest it had.
    """
    held = {
        "tools": _document(directory / "tools.json", _TOOLS_KEYS, "tools"),
        "policies": _listed(directory / "policies.json", "policies", optional=True),
        "flows": _listed(directory / "flows.json", "flows", optional=True),
        "sets": _listed(directory / "sets.json", SETS, optional=True),
        "observed": [
            _listed(directory / log, "calls")
            for log in _logs(_held_tasks(_listed(directory / "tasks.json", "tasks", optional=True)))
        ],
    }
    written = json.dumps(held, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(written.encode()).hexdigest()[:16]


def _logs(specs: Iterable[Mapping[str, Any]]) -> list[str]:
    """Return the name of each file of observed calls the tasks read their types from."""
    return sorted({spec["types"] for spec in specs if "types" in spec})


def own_tools(directory: Path) -> dict[str, Contract]:
    """Return the contracts of the tools ``tools.json`` lists itself, by name, claims unread.

    A command that reads a live server's in their place compares the two
    (`valgebra_planning.meaning.drifts`).
    """
    document = _document(directory / "tools.json", _TOOLS_KEYS, "tools")
    specs = _held_tasks(_listed(directory / "tasks.json", "tasks", optional=True))
    return _own_tools(directory, document, specs)


def _own_tools(
    directory: Path, document: Mapping[str, Any], specs: Iterable[Mapping[str, Any]]
) -> dict[str, Contract]:
    """Return each tool ``document`` lists, a result none declares shaped by the tasks' logs.

    A call names a tool by its name alone: two tools of one name would read as one, the later's
    contract held to the earlier's calls, so the library is refused naming it.
    """
    listing = document.get("tools", [])
    listed = Counter(spec["name"] for spec in listing)
    if twice := sorted(name for name, count in listed.items() if count > 1):
        message = f"tools.json lists two tools named {', '.join(map(repr, twice))}"
        raise ValueError(message)
    observed = [call for log in _logs(specs) for call in _listed(directory / log, "calls")]
    shaped: dict[str, dict[str, Any]] = {}
    if observed:
        from valgebra_planning.mining import infer_outputs  # noqa: PLC0415 - calls were observed

        shaped = infer_outputs(observed, listing)
    asserted = flag(document, "assertFormat", "tools.json")
    closing = flag(document, "closedResults", "tools.json")
    return {
        spec["name"]: replace(
            read_contract(
                {**spec, "outputSchema": shaped[spec["name"]]} if spec["name"] in shaped else spec,
                assert_format=asserted,
                closed_results=closing,
            ),
            inferred=spec["name"] in shaped,
        )
        for spec in listing
    }


def _mined(observed: Iterable[Mapping[str, Any]], tools: Mapping[str, Contract]) -> Types:
    """Return the types ``observed`` shows, read by the module a library of no calls never loads."""
    from valgebra_planning.mining import mine  # noqa: PLC0415 - calls were observed

    return mine(observed, tools)


def read_library(
    directory: Path, tools: Mapping[str, Contract] | None = None, *, every_rule: bool = False
) -> Library:
    """Read a library directory; a rule a task names and the directory lacks is a `ValueError`.

    So are a directory with no ``tools.json`` and a file of observed calls a task's ``types``
    names and the directory lacks. An absent ``tasks.json``, ``policies.json``, ``flows.json`` or
    ``sets.json`` reads as empty, since a program is held to the rules its task names. Pass
    ``every_rule`` where a call is held to every rule the library defines, as a proxy holds it: an
    absent ``policies.json`` or ``flows.json`` is then a `ValueError`, and a library with no rule
    of a kind says so with an empty list.

    ``tools``, read from a live server, replaces the listing of the directory's ``tools.json``,
    whose ``trusted`` still marks them trusted; read them with `asserts_format` and
    `reads_closed`, and a tool given read open where the library reads results closed is a
    `ValueError`. With
    ``"assertFormat": true`` there, ``format`` is read as an assertion in every contract, task,
    policy guard, endorsed set and named set the library reads. A tool named ``sets`` beside sets
    ``sets.json`` names is a `ValueError`. A task naming
    an input as a tool is a `ValueError`, and so is a name ``tools.json`` gives two tools, and a
    key a reader does not read, in a file, a task, a policy, a transition or a flow rule; a flag
    that is no boolean is a `TypeError`. A file that is no JSON text is a `ValueError` naming it,
    and one of another shape than its readers take, a list where they read an object or a
    policy lacking its ``transitions``, is refused naming the place it first fails, a
    `ValueError` where a key is missing and a `TypeError` otherwise. A flow rule's source may be
    an input a task holds, as
    `valgebra_planning.contracts.read_task` reads the task's inputs, in either form.
    ``tools.json``'s ``postconditions`` are read by
    `valgebra_planning.contracts.read_postcondition` over the tools read; a tool its
    ``refuses`` lists is read with its contract's `refuses` set, and one its ``mints`` names with
    the fields it mints, and one its ``idempotencyKeys`` names with the argument naming the
    operation a call asks for, and one its ``echoes`` names with the fields that repeat an
    argument; a name in any that is no tool is a `ValueError`, and so is a field
    no result is shown to hold, one of a tool its annotations say is idempotent, an argument the
    tool does not require and a key of a tool its annotations do not say is idempotent.
    """
    document = _document(directory / "tools.json", _TOOLS_KEYS, "tools")
    specs = _held_tasks(_listed(directory / "tasks.json", "tasks", optional=True))
    trusted = flag(document, "trusted", "tools.json")
    asserted = flag(document, "assertFormat", "tools.json")
    closing = flag(document, "closedResults", "tools.json")
    if tools is None:
        tools = _own_tools(directory, document, specs)
    elif closing and (
        opened := sorted(
            n for n, c in tools.items() if c.returns is not None and c.declared is None
        )
    ):
        msg = (
            f"tools.json reads results closed, and these tools were read open: {', '.join(opened)}"
        )
        raise ValueError(msg)
    tools = _claimed(tools, _named(directory, "refuses"), document, trusted=trusted)
    check_settles(_settled(document), tools)
    # A program calls a tool Python does not spell by its alias; two tools one alias spells
    # would read as one, so the library is refused naming both.
    aliases(tools)
    # An absent file lists nothing, which is no set by any name.
    named = dict(_listed(directory / "sets.json", SETS, optional=True))
    sets = read_sets(named, assert_format=asserted)
    unshadowed(tools, sets)
    declared = document.get("postconditions", [])
    if not isinstance(declared, list):
        msg = f"tools.json: 'postconditions' is a list, not {type(declared).__name__}"
        raise TypeError(msg)
    postconditions = tuple(
        read_postcondition(spec, tools, assert_format=asserted) for spec in declared
    )
    held = _listed(directory / "policies.json", "policies", optional=not every_rule)
    policies = _by_name("policies", (read_policy(spec, assert_format=asserted) for spec in held))
    guarded = _listed(directory / "flows.json", "flows", optional=not every_rule)
    flows = _by_name("flows", (read_flow(spec, assert_format=asserted) for spec in guarded))
    tasks = []
    for spec in specs:
        goals = _goals(spec)
        tasks.append(
            read_task(
                spec["name"],
                spec["inputs"],
                goals[0],
                stops=spec.get("stops"),
                fallbacks=goals[1:],
                constants=spec.get("constants"),
                fresh=spec.get("fresh"),
                reads=spec.get("reads", ()),
                assert_format=asserted,
            )
        )
    # A rule naming a tool, a hint or an argument the library lacks reads no call; a flow's
    # source may also be an input a task holds, as `read_task` reads its inputs, in either form.
    inputs = frozenset(name for task in tasks for name in task.held)
    for policy in policies.values():
        check_policy(policy, tools)
    for flow in flows.values():
        check_flow(flow, tools, inputs)
    _check_answering(document, tools, policies.values())
    problems = []
    for spec, task in zip(specs, tasks, strict=True):
        log = spec.get("types")
        fixes(task, tools)
        if unknown := sorted({origin for origin, _ in task.stops} - set(tools) - set(task.held)):
            # It tolerates nothing, so a right program is read as leaving values uncovered.
            msg = f"task {task.name!r} stops on {', '.join(unknown)}, neither a tool nor an input"
            raise ValueError(msg)
        problems.append(
            Problem(
                task=task,
                errors=flag(spec, "errors", f"task {spec['name']!r}"),
                policies=_named_by(task, "policies", policies, spec.get("policies", [])),
                flows=_named_by(task, "flows", flows, spec.get("flows", [])),
                types=None if log is None else _mined(_listed(directory / log, "calls"), tools),
                depth=spec.get("depth"),
                postconditions=postconditions,
            )
        )
    entries = named, tuple(declared), tuple(held), tuple(guarded), tuple(specs)
    return Library(tools, tuple(problems), policies, flows, postconditions, sets, asserted, entries)


def _known(key: str, names: Iterable[str], tools: Mapping[str, Contract]) -> None:
    """Refuse a name ``tools.json`` lists under ``key`` that is no tool."""
    if unknown := sorted(set(names) - tools.keys()):
        message = f"tools.json: {key!r} names no tool: {', '.join(map(repr, unknown))}"
        raise ValueError(message)


def _check_answering(
    document: Mapping[str, Any], tools: Mapping[str, Contract], policies: Iterable[Policy]
) -> None:
    """Refuse what a proxy or a run over the library would of how it answers and orders calls.

    Either refuses a name that is no tool, a schema valgebra does not read and a tool called after
    a violation that a policy reads, where the robot starts; the library is refused so as it is
    read, where its author reads it.
    """

    def names(key: str) -> frozenset[str]:
        return tool_names(document.get(key, []), f"tools.json: {key!r}")

    texts = tool_schemas(document.get("errorTexts", {}), "tools.json: 'errorTexts'")
    asked = askings(document.get("forwardsElicitation", {}), "tools.json: 'forwardsElicitation'")
    passed = passed_blocks(document.get("nonTextBlocks", []), "tools.json: 'nonTextBlocks'")
    after = names("afterViolation")
    for key, named in (
        ("afterViolation", after),
        ("preempts", names("preempts")),
        ("nonTextBlocks", passed),
        ("errorTexts", texts),
        ("forwardsElicitation", asked),
    ):
        _known(key, named, tools)
    reading: tuple[tuple[str, Mapping[str, Any], Callable[[Any], object]], ...] = (
        ("errorTexts", texts, compile_schema),
        ("refusalTexts", _refused_texts(document), compile_schema),
        ("forwardsElicitation", asked, asked_sets),
    )
    for key, schemas, read in reading:
        for tool, schema in schemas.items():
            try:
                read(schema)
            except Unsupported as refused:
                refused_at(refused, f"tools.json: {key!r}: {tool}")
                raise
    check_after_violation(after, policies, tools)


#: The keys of ``tools.json`` that say of a tool what no schema states, each with the field of its
#: contract that keeps it and what reads it.
_CLAIMS: dict[str, tuple[str, Callable[[Contract, Any], object]]] = {
    "mints": ("mints", minting),
    "idempotencyKeys": ("idempotency_key", keying),
    "echoes": ("echoes", echoing),
}


def _claimed(
    tools: Mapping[str, Contract],
    refuses: frozenset[str],
    document: Mapping[str, Any],
    *,
    trusted: bool,
) -> dict[str, Contract]:
    """Return ``tools`` holding what ``document``, ``tools.json``, says that no schema states."""
    _known("refuses", refuses, tools)
    for key in _CLAIMS:
        _known(key, document.get(key, {}).keys(), tools)
    found = {}
    for name, contract in tools.items():
        said: dict[str, Any] = {}
        for key, (kept, read) in _CLAIMS.items():
            if name not in document.get(key, {}):
                continue
            try:
                said[kept] = read(contract, document[key][name])
            except ValueError as error:
                message = f"tools.json: {key!r}: {error}"
                raise ValueError(message) from error
        found[name] = replace(contract, trusted=trusted, refuses=name in refuses, **said)
    return found


def _under(
    where: str, path: tuple[str | int, ...], entry: Mapping[str, Any], keys: Iterable[str]
) -> Iterator[Written]:
    """Yield the schema ``entry``, itself at ``path``, holds under each of ``keys`` it has."""
    for key in keys:
        if key in entry:
            yield Written(where, (*path, key), entry[key])
