"""Where a value came from, and which arguments it may reach.

A program's control flow is fixed before any tool runs, so the origin of every value it
passes on is known from the program alone: a task input, or the result of a named tool. A
flow rule names untrusted sources and a sink argument. A value from a source reaches the sink
only where valgebra proves it inside the rule's endorsed set, when the rule names one, the
narrowing a test or a sanitizing tool performs; otherwise it does not reach it at all. This
is the integrity half of information-flow control for agents, a value's provenance as its
capability (CaMeL, Debenedetti et al. 2025, §5.3) and its integrity as its label (FIDES, Costa
et al. 2025, §4.1), and a privilege rule over arguments (Progent, Shi et al. 2025, §4.1),
decided over sets rather than checked per value.

With ``implicit``, a sink call made under a test on a value from a source is refused too:
which branch runs carries that value's influence, the dependency on a condition that CaMeL's
STRICT mode adds (Debenedetti et al. 2025, §5.4).

With ``only``, the rule holds every origin but its sources: a value from a tool it does not
name, from a task input it does not name, or written into the program as a literal reaches the
sink only inside the endorsed set. That is integrity as provenance: an identifier must come
from the tool that retrieved it, on every path, which refutes the identifier a model makes up to
pass an authentication step, the integrity leak (Sah et al. 2026, §4.3).

An ``only`` rule may also read when and for what a value was returned. With ``fresh``, a value its
sources returned before a call that may act reaches the sink no more: an action changes the world
a reading reports (Mansoor et al. 2026, §4.1). With ``key``, an argument's name, a value reaches
the sink only from a source call that took the same value at that argument as the sink's call,
a slice of the trace per value of the key (Roşu and Chen 2012, Def. 11), as a distance measured
for one object and passed for another is refused.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from valgebra_planning._valgebra import Validator, compile_schema
from valgebra_planning.contracts import MCP_HINTS, Contract, flag, keys_read, scope_of
from valgebra_planning.program import place

__all__ = ["Flow", "read_flow"]


@dataclass(frozen=True, slots=True)
class Flow:
    """Values from the origins the rule holds reach ``tool.argument`` only inside ``endorsed``.

    It holds ``sources``, or, with ``only``, every origin but them.
    """

    name: str
    sources: frozenset[str]
    tool: str
    argument: str
    endorsed: Validator[Any] | None
    implicit: bool
    only: bool = False
    #: Whether a value its sources returned before a call that may act no longer reaches the sink.
    fresh: bool = False
    #: The argument a source call and the sink's call must take the same value at, or empty.
    key: str = ""
    #: Whom a proxy holds what the sources returned for: every client together, or each
    #: principal a token names apart; a program runs as one principal.
    scope: str = "shared"
    #: The tools and hints whose calls withdraw what a ``fresh`` rule's sources returned, the
    #: author's claim that no other call changes what they read; empty, every call that may act.
    withdrawn_by: frozenset[str] = frozenset()
    #: Why the rule holds, in its author's words, which a refusal under it carries.
    reason: str = ""

    def refused(self, message: str) -> str:
        """Return a refusal under the rule, its ``reason`` after it: what an agent reads."""
        return f"{message}: {self.reason}" if self.reason else message

    def withdraws(self, tool: str, hints: frozenset[str]) -> bool:
        """Return whether a call to ``tool`` withdraws what the rule's sources returned.

        Under ``fresh`` a call that may act does, its annotations saying it is not read-only
        (Mansoor et al. 2026, §4.1); where the rule names the calls that withdraw it, only a call
        to a tool it names or carrying a hint it names does.
        """
        if not self.fresh:
            return False
        if not self.withdrawn_by:
            return "readOnlyHint" not in hints
        return tool in self.withdrawn_by or bool(hints & self.withdrawn_by)

    def holds(self, origin: str | None) -> bool:
        """Return whether a value from ``origin`` is held to the rule; None is a literal."""
        return (origin in self.sources) != self.only

    @property
    def sink(self) -> str:
        """Return the sink as a program writes it (`valgebra_planning.program.place`)."""
        return place(self.tool, (self.argument,))


#: The keys a flow rule's sink reads: a place is a tool and an argument, named apart.
_SINK_KEYS = frozenset({"tool", "argument"})

#: The keys a flow rule reads.
_FLOW_KEYS = frozenset(
    {"name", "sources", "sink", "endorsed", "implicit", "only", "fresh", "key", "scope", "reason"}
)


def read_flow(spec: Mapping[str, Any], *, assert_format: bool = False) -> Flow:
    """Read a flow rule from its JSON form.

    It holds ``name``, ``sources``, ``sink`` as ``{"tool": ..., "argument": ...}``, the two
    named apart since a tool's name may hold a dot, and optionally the
    ``endorsed`` JSON Schema, ``implicit`` and ``only``, and with ``only``, ``fresh`` and
    ``key``, ``fresh`` true or the tools and hints whose calls withdraw what the sources
    returned, and ``reason``, why it holds, which a refusal under it carries. A source is a
    tool's name or a task input's. A key it does not read is a
    `ValueError` naming it, and so are a sink lacking its tool or its argument and ``fresh`` or
    ``key`` without ``only``, which would admit a value a rule refusing its sources' values
    refuses; a sink that is no object of two texts, a flag that is no boolean, and a ``key``
    that is no argument's name, is a `TypeError`.
    ``scope``, ``"shared"`` or ``"principal"``, names whom a proxy holds what the sources
    returned for, every client together or each principal apart. With
    ``assert_format``, ``format`` in the endorsed set is read as an assertion, as the library's
    contracts read it.
    """
    where = f"flow {spec.get('name')!r}"
    keys_read(spec, _FLOW_KEYS, where)
    tool, argument = _sink(spec["sink"], where)
    implicit, only = flag(spec, "implicit", where), flag(spec, "only", where)
    fresh, withdrawn_by = _fresh(spec.get("fresh", False), where)
    key = spec.get("key", "")
    if not isinstance(key, str):
        message = f"{where}: 'key' is an argument's name, not {key!r}"
        raise TypeError(message)
    if (fresh or key) and not only:
        message = f"{where}: 'fresh' and 'key' read a value's return, so they need 'only'"
        raise ValueError(message)
    endorsed = spec.get("endorsed")
    reason = spec.get("reason", "")
    if not isinstance(reason, str):
        message = f"{where}: 'reason' is a text, not {reason!r}"
        raise TypeError(message)
    return Flow(
        name=spec["name"],
        sources=frozenset(spec["sources"]),
        tool=tool,
        argument=argument,
        endorsed=None
        if endorsed is None
        else compile_schema(endorsed, assert_format=assert_format),
        implicit=implicit,
        only=only,
        fresh=fresh,
        key=key,
        scope=scope_of(spec, where),
        withdrawn_by=withdrawn_by,
        reason=reason,
    )


def _sink(sink: object, where: str) -> tuple[str, str]:
    """Return the tool and the argument a rule's sink names apart, or raise naming the rule."""
    if not isinstance(sink, Mapping):
        message = f"{where}: the sink is an object naming its tool and its argument, not {sink!r}"
        raise TypeError(message)
    keys_read(sink, _SINK_KEYS, f"{where}: the sink")
    if missing := sorted(_SINK_KEYS - sink.keys()):
        message = f"{where}: the sink names its tool and its argument, and lacks {missing[0]!r}"
        raise ValueError(message)
    tool, argument = sink["tool"], sink["argument"]
    if not isinstance(tool, str) or not isinstance(argument, str):
        message = f"{where}: the sink's tool and argument are texts, not {tool!r} and {argument!r}"
        raise TypeError(message)
    return tool, argument


def _fresh(given: object, where: str) -> tuple[bool, frozenset[str]]:
    """Return whether a rule reads freshness, and the tools and hints its list names.

    ``fresh`` is a boolean, or a list of tools and hints whose calls withdraw what the sources
    returned, which reads freshness against those calls alone.
    """
    if isinstance(given, bool):
        return given, frozenset()
    if isinstance(given, list) and given and all(isinstance(name, str) for name in given):
        return True, frozenset(given)
    message = f"{where}: 'fresh' is a boolean or a list of tools and hints, not {given!r}"
    raise TypeError(message)


def check_flow(
    flow: Flow, contracts: Mapping[str, Contract], inputs: frozenset[str] = frozenset()
) -> None:
    """Refuse a flow rule naming a sink, an argument or a source the listing lacks.

    A sink no tool listed is, an argument its tool does not take, or a source that is neither a
    listed tool nor one of ``inputs``, the inputs a library's tasks hold, makes the rule read
    nothing, so a value reaches the sink it guards unchecked: the argument ``dist`` of ``grasp``
    for ``distance`` held no grasp. A rule here is refused naming it, a `ValueError`.
    """
    where = f"flow {flow.name!r}"
    contract = contracts.get(flow.tool)
    if contract is None:
        message = f"{where}: the sink's tool {flow.tool!r} is no tool listed"
        raise ValueError(message)
    if flow.argument not in {slot.path[0] for slot in contract.arguments}:
        message = f"{where}: {flow.tool} takes no argument {flow.argument!r}"
        raise ValueError(message)
    for source in sorted(flow.sources - contracts.keys() - inputs):
        named = "no tool listed and no task's input" if inputs else "no tool listed"
        message = f"{where}: the source {source!r} names {named}"
        raise ValueError(message)
    hints = MCP_HINTS.union(*(listed.hints for listed in contracts.values()))
    for name in sorted(flow.withdrawn_by - contracts.keys() - hints):
        message = f"{where}: 'fresh' names {name!r}, no tool listed and no hint"
        raise ValueError(message)
