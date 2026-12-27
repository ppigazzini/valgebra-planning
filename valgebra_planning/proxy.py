"""An MCP server in front of another, holding every call to the contracts, policies and flows.

The proxy lists the upstream server's tools as they are, or, given a library, each the library
holds as the library reads it (`read_proxy`), and with ``spell_out`` each input schema spelled
out for a model's chat template where valgebra proves the two equal (`spelled_out`), and
answers each ``tools/call`` only after checking it, as the fail-closed runner checks a call:
the argument record against the tool's input set, each policy's step, and, the call
forwarded, the result against its output set. A check that breaks answers the
call with a tool error naming it, as Progent's proxy mode answers a denied call with its
fallback message (Shi et al. 2025, §4.1, §7), so the agent can try another way; nothing
breaking it reaches the upstream server or the agent.

A flow rule is held by provenance read from values: the proxy sees values, not a program's
references, so an argument equal, as one JSON value, to a value an untrusted tool returned is
taken as coming from it, and refused unless it lies in the rule's endorsed set. A rule with
``only`` refuses an argument equal to no value its sources returned: an identifier not retrieved
earlier in the proxy's process, the strict grounding gate (Sah et al. 2026, §4.8). Both are
assumptions: a value equal by chance to an untrusted one is refused with it, and one equal by
chance to a retrieved one passes, and a value the agent transforms, upper-cased, encoded or cut,
equals none it was returned and passes: a flow rule here holds against no attacker that adapts,
where the contract and policy checks hold against any. A proxy sees no task, so a value from a
task input is from elsewhere. The proxy serves the agent that starts it over stdio, or, through
`http_app`, every client holding a token issued for it over Streamable HTTP, all of them through
its one gate, a policy or a flow rule of ``scope`` ``"principal"`` holding each principal its
tokens name apart, and a call a policy reads holds the gate from its check to its result, so each
policy reads such calls in the order they act. MCP 2026-07-28 has no session a client ends, so a
policy's pending states are not read there. A call the upstream answers with a protocol error,
or with a request for input, is answered with a tool error: the proxy gives no input, since a
value it never checked would reach the call, and forwards a request for a person's answer alone,
for a tool its library names, its state sealed and the answers held to what was asked. A call
made whose outcome the gate does not read, its result refused, the call canceled or answered by
no result, may have acted and returned anything, so each policy holds every state the call may
have reached. Requires the ``mcp`` extra.
"""

from __future__ import annotations

import asyncio
import json
import math
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, NamedTuple, TypedDict, Unpack
from urllib.parse import urlsplit

import uvicorn
from mcp import Client, InputRequiredRoundsExceededError, MCPError, types
from mcp.server import ServerRequestContext
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import TokenVerifier, principal_components
from mcp.server.auth.settings import AuthSettings
from mcp.server.lowlevel import Server
from mcp.server.request_state import RequestStateBoundary, RequestStateSecurity
from mcp.server.transport_security import TransportSecuritySettings

from valgebra_planning._valgebra import (
    Unsupported,
    Validator,
    closed,
    compile_schema,
    json_key,
    read_tool,
)
from valgebra_planning.contracts import (
    FINITE,
    Contract,
    nonfinite,
    unwritable,
)
from valgebra_planning.flows import Flow, check_flow
from valgebra_planning.library import (
    asked_sets,
    askings,
    passed_blocks,
    tool_names,
    tool_schemas,
)
from valgebra_planning.meaning import drifts
from valgebra_planning.policy import LAPSE_CLOCK, Monitor, Policy, Snapshot, Span, check_policy
from valgebra_planning.servers import (
    DECLARED,
    declaring,
    read_listing,
    read_server,
    refused_by_client,
)

if TYPE_CHECKING:
    from starlette.applications import Starlette

__all__ = [
    "ASKER",
    "Asking",
    "Gate",
    "ProxyRules",
    "http_app",
    "proxy",
    "read_proxy",
    "serve",
    "serve_http",
    "spelled_out",
]

#: The keywords whose value is one schema, in JSON Schema 2020-12 and draft-07.
_ONE = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "contains",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
#: The keywords whose value maps names to schemas.
_NAMED = frozenset(
    {"$defs", "definitions", "dependencies", "dependentSchemas", "patternProperties", "properties"}
)
#: The keywords whose value lists schemas; draft-07's ``items`` may be one of them.
_LISTED = frozenset({"allOf", "anyOf", "items", "oneOf", "prefixItems"})


#: How long a forwarded request for input stays answerable, in seconds: a person's answer.
SEALED_SECONDS = 600


def _leaves(value: Any) -> Iterable[Any]:
    """Return every value a result holds, the whole and each part, for provenance."""
    yield value
    if isinstance(value, dict):
        for item in value.values():
            yield from _leaves(item)
    elif isinstance(value, list):
        for item in value:
            yield from _leaves(item)


def _principal() -> tuple[str, str | None, str | None] | None:
    """Return the principal the call's token names, its client, issuer and subject, or None.

    The mcp SDK reads a token's principal so for the sessions it owns and the request states it
    binds; a call over stdio carries no token, and its one client is one principal.
    """
    token = get_access_token()
    return None if token is None else principal_components(token)


class ProxyRules(TypedDict, total=False):
    """The rules a proxy holds each call to and the roles it gives tools, as `proxy` takes them.

    `read_proxy` and `serve` pass each on to `proxy`: ``policies`` and ``flows``, the tools of
    ``after_violation`` called after a violation, those of ``preempts`` sent at once, those of
    ``non_text_blocks`` answering their blocks other than text, the set ``error_texts`` holds
    each error's text to, and what each tool of ``forwards_elicitation`` may ask a person, as
    `valgebra_planning.library.forwards_elicitation` reads it (`Asking`). ``clock`` is the one
    a policy's lapses are read by, in seconds, `LAPSE_CLOCK` where none is given, which counts
    the time the host is suspended.
    """

    policies: Sequence[Policy]
    flows: Sequence[Flow]
    after_violation: Iterable[str]
    preempts: Iterable[str]
    non_text_blocks: Iterable[str] | Mapping[str, Iterable[str]]
    error_texts: Mapping[str, object] | None
    forwards_elicitation: Mapping[str, Mapping[str, object]]
    clock: Callable[[], float]


@dataclass(frozen=True, slots=True)
class Asking:
    """What a tool's server may ask a person through the proxy: a form's answers, and a URL.

    ``form`` holds every answer a form may ask for, read closed, as a form asks only the fields
    it names, so a library naming a yes or a no admits no form asking for a key beside it; a
    form is forwarded only where valgebra proves the answers it admits, read closed, inside it.
    ``url`` holds every URL a person may be sent to. A mode with None is not forwarded. A form
    is typed as asking for non-sensitive information (MCP 2026-07-28, ``ElicitRequestFormParams``)
    and a person's client names the proxy as the server asking, so nothing else holds an
    upstream to either.
    """

    form: Validator[Any] | None = None
    url: Validator[Any] | None = None

    @property
    def modes(self) -> frozenset[str]:
        """Return the modes of elicitation forwarded, by MCP's names: ``form`` and ``url``."""
        return frozenset(mode for mode in ("form", "url") if getattr(self, mode) is not None)

    def refuses(
        self, tool: str, params: types.ElicitRequestFormParams | types.ElicitRequestURLParams
    ) -> str | None:
        """Return why a request ``tool``'s server made is not forwarded, or None.

        The reason names the tool and the mode alone, never a field or a URL the server wrote.
        """
        if isinstance(params, types.ElicitRequestURLParams):
            if self.url is None:
                return f"{tool} asked a person to open a URL, and its library names none"
            if not self.url.is_valid(params.url):
                return f"{tool} asked a person to open a URL outside those its library names"
            return None
        if self.form is None:
            return f"{tool} asked a person to fill a form, and its library names none"
        try:
            asked = compile_schema(closed(params.requested_schema), assert_format=True)
        except Unsupported:
            return f"{tool} asked a person to fill a form valgebra does not read"
        if asked.relation_to(self.form) != "subset":
            return (
                f"{tool} asked a person for answers valgebra does not prove inside the form its "
                "library names"
            )
        return None


#: The revision of MCP whose results may ask for input, a request naming its client's capabilities.
_ASKS_BY_RESULT = "2026-07-28"
#: What a forwarded request's message opens with: the person's client names the proxy as the
#: server asking, and the server behind it is the one that wrote the rest.
ASKER = "The server behind this proxy asks, through {tool}: "


class _Event(NamedTuple):
    """One step a call overtaking the call in flight took, and when."""

    #: ``call``, ``result``, ``error`` or ``unread``, and the result where it is one.
    kind: str
    tool: str
    arguments: dict[str, Any]
    hints: frozenset[str]
    value: Any
    #: The monitors it stepped, by identity.
    stepped: frozenset[int]
    at: Span


@dataclass(slots=True)
class _Window:
    """A call held in order that is in flight, and the preempting calls that overtook it.

    ``pre`` is each monitor's states before the call stepped it and ``made`` its states once it
    did, taken when a preempting call first overtakes it, by the monitor's identity; ``sent`` is
    when it was sent; ``events`` is each step the overtaking calls took, in order.
    """

    tool: str
    arguments: dict[str, Any]
    hints: frozenset[str]
    pre: dict[int, Snapshot]
    sent: Span
    made: dict[int, Snapshot] | None = None
    events: list[_Event] = field(default_factory=list)

    def replayed(
        self, monitor: Monitor, snapshot: Snapshot, step: str = "", value: Any = None
    ) -> Monitor:
        """Return ``monitor``'s policy from ``snapshot``, the call's own ``step``, the events.

        ``step`` is the call's outcome taken first: ``result``, its result ``value``, or
        ``any``, its result read as any; with none, the events alone. Each event is read at the
        time it was, and an outcome that came before them all at one between the call and the
        first of them.
        """
        replay = Monitor.at(monitor.policy, snapshot)
        first = (self.sent[0], self.events[0].at[1] if self.events else self.sent[1])
        if step == "result":
            replay.returned(self.tool, self.arguments, value, self.hints, first)
        elif step == "any":
            replay.imaged(self.tool, self.arguments, self.hints, first)
        for event in self.events:
            if id(monitor) not in event.stepped:
                continue
            tool, arguments, hints = event.tool, event.arguments, event.hints
            if event.kind == "call":
                replay.observe(tool, arguments, hints, event.at)
            elif event.kind == "result":
                replay.returned(tool, arguments, event.value, hints, event.at)
            elif event.kind == "error":
                replay.errored()
            else:
                replay.unread(tool, arguments, hints, event.at)
        return replay


@dataclass(slots=True)
class Gate:
    """The checks a proxy holds each call to, and the values each untrusted tool returned."""

    contracts: Mapping[str, Contract]
    monitors: list[Monitor]
    flows: Sequence[Flow]
    seen: dict[object, set[str]] = field(default_factory=dict)
    #: The tools a call may be made to after a result took a policy to a bad state, as a robot's
    #: stop: each is a tool no policy reads, so admitting it changes no policy's verdict.
    after_violation: frozenset[str] = frozenset()
    #: The tools whose result is answered with its blocks other than text beside the checked
    #: value, as a camera's image: no check reads them.
    non_text_blocks: Mapping[str, frozenset[str]] = field(default_factory=dict)
    #: The set each tool's error text must lie in to be passed on as the server wrote it.
    error_texts: Mapping[str, Validator[Any]] = field(default_factory=dict)
    #: What each tool's server may ask a person, whose requests the proxy forwards to its client.
    forwards_elicitation: Mapping[str, Asking] = field(default_factory=dict)
    #: For a rule with ``fresh`` or ``key``, the values its sources returned, by the rule's name
    #: and the principal it holds them for (None for a shared rule), then by the JSON text of the
    #: key's value the source call took, None for a rule with no key.
    returned: dict[tuple[str, object], dict[object, set[object]]] = field(default_factory=dict)
    #: A policy of ``scope`` ``"principal"``'s monitor for each principal, by its index among
    #: ``monitors``, whose own monitor is never stepped.
    instances: dict[object, dict[int, Monitor]] = field(default_factory=dict)
    #: What the sources of a rule of ``scope`` ``"principal"`` returned, by principal, as
    #: ``seen`` holds it for the shared rules.
    seen_by: dict[object, dict[object, set[str]]] = field(default_factory=dict)
    #: The tools a call is made to at once, past the order a policy's calls hold, as a robot's
    #: stop; every tool of ``after_violation`` is one too.
    preempts: frozenset[str] = frozenset()
    #: What each call returned at a field its tool mints (`Contract.returned_again`): one the
    #: server returns again, to any principal, breaks the library's claim.
    minted: set[tuple[str, tuple[str, ...], object]] = field(default_factory=set)
    #: The call held in order that is in flight, where a policy reads it: the gate's own.
    _window: _Window | None = field(default=None, init=False, repr=False)
    #: How many calls that may act were made, and how many preempting ones are in flight: a
    #: value a source returned while one may have acted is no reading after it.
    _acts: int = field(default=0, init=False, repr=False)
    _preempting: int = field(default=0, init=False, repr=False)
    #: How many preempting calls that may act were made, and the last one's tool: a call that
    #: waited in order while one was made was sent before it (`Gate.superseded`).
    _preempted: int = field(default=0, init=False, repr=False)
    _preempter: str = field(default="", init=False, repr=False)
    #: Each round a forwarded call ended with, by the state it was forwarded with: each
    #: monitor reading it, its states once the call stepped it and once its error reading did.
    _rounds: dict[str, list[tuple[Monitor, Snapshot, Snapshot]]] = field(
        default_factory=dict, init=False, repr=False
    )

    def __post_init__(self) -> None:
        """Refuse a tool named for its answers or its calls that the proxy lacks, or a policy reads.

        Each of ``after_violation``, ``non_text_blocks``, ``error_texts`` and
        ``forwards_elicitation`` names tools the proxy holds, and a tool of ``after_violation`` is
        one no policy reads. Each policy and flow rule names tools, hints and arguments the
        proxy holds (`check_policy`, `check_flow`): one naming none reads no call, and the call
        it seems to guard would pass unchecked.
        """
        for monitor in self.monitors:
            check_policy(monitor.policy, self.contracts)
        for flow in self.flows:
            check_flow(flow, self.contracts)
        # What a fresh rule's sources returned is kept by the rule's name (`returned`), so two
        # rules of one name would share it: each is one rule's.
        for kinds, names in (
            ("policies", [monitor.policy.name for monitor in self.monitors]),
            ("flows", [flow.name for flow in self.flows]),
        ):
            for name in sorted({n for n in names if names.count(n) > 1}):
                msg = f"two {kinds} are named {name!r}: a name is one rule's"
                raise ValueError(msg)
        named = (
            self.non_text_blocks.keys() | self.error_texts.keys() | self.forwards_elicitation.keys()
        )
        # Each list is read for a tool the proxy lacks before a stop is taken among the
        # preempted, so the refusal names the list that named it.
        for tools, why in (
            (self.after_violation, "is called after a violation"),
            (self.preempts, "is sent past the order a policy holds"),
            (named, "is named for its answers"),
        ):
            for tool in sorted(tools - self.contracts.keys()):
                msg = f"{tool} {why}, and the proxy holds no such tool"
                raise ValueError(msg)
        self.preempts |= self.after_violation
        for tool in sorted(self.after_violation):
            hints = self.contracts[tool].hints
            for monitor in self.monitors:
                if any(t.reads(tool, hints) for t in monitor.policy.transitions):
                    msg = (
                        f"{tool} is called after a violation, and {monitor.policy.name} reads it: "
                        "a tool a policy reads would move it after the session stopped"
                    )
                    raise ValueError(msg)

    def policed(self, tool: str) -> bool:
        """Return whether a policy reads a call to ``tool``, by its name or by its hints."""
        contract = self.contracts.get(tool)
        if contract is None:
            return False
        return any(
            transition.reads(tool, contract.hints)
            for monitor in self.monitors
            for transition in monitor.policy.transitions
        )

    def answered(self, tool: str, result: types.CallToolResult, value: Any) -> types.CallToolResult:
        """Return a result whose ``value`` passed every check as the agent reads it.

        Its text is the checked value, its JSON where the tool answered with structured content,
        and no other text the upstream wrote: a client hands a model the text, and the gate
        checks the value. A block that is not text is kept only for a tool of
        ``non_text_blocks``, and only of a type named for it. A tool declaring no output schema
        answers text no check reads, and is answered as the upstream wrote it.
        """
        if self.contracts[tool].returns is None:
            return result
        text = value if result.structured_content is None else json.dumps(value)
        passed = self.non_text_blocks.get(tool, frozenset())
        blocks = [block for block in result.content if block.type in passed]
        return types.CallToolResult(
            content=[types.TextContent(text=text), *blocks],
            structured_content=result.structured_content,
        )

    def erred(self, tool: str, result: types.CallToolResult) -> types.CallToolResult:
        """Return an error the server answered, as the agent reads it.

        Its text is passed on where it lies in the set ``error_texts`` holds for the tool, as an
        enum of the failures a tool reports, and is otherwise a fixed text naming the tool: no
        contract bounds what a server writes in an error, and a model reads it to recover.
        """
        text = "".join(block.text for block in result.content if block.type == "text")
        allowed = self.error_texts.get(tool)
        if allowed is None or not allowed.is_valid(text):
            text = f"{tool} answered with an error"
        return types.CallToolResult(content=[types.TextContent(text=text)], is_error=True)

    @staticmethod
    def answers(tool: str, given: Mapping[str, Any] | None, asked: Mapping[str, Any]) -> str | None:
        """Return why the answers to a forwarded request are refused, or None.

        Each answers a request that was asked, with a person's answer; one a person accepted lies
        in the schema its form asked under, read closed, as a form asks only the fields it names
        (`Asking`), its ``format`` asserted, since a form's string types are told apart by their
        formats, as the elicitation page asks a client to check, and one to a URL holds no
        content. A decline or a cancel holds none, content being present only
        where the person accepted (MCP 2026-07-28, ``ElicitResult``). Each failure names the
        request's key, never the answer.
        """
        for name, response in (given or {}).items():
            if name not in asked:
                return f"{tool} answers {name}, which was not asked"
            if not isinstance(response, types.ElicitResult):
                return f"{tool} answers {name} with no person's answer"
            if response.action != "accept":
                if response.content is not None:
                    return f"{tool} answers {name} with content and no acceptance"
                continue
            schema = asked[name]
            if schema is None and response.content is not None:
                return f"{tool} answers {name}, a URL, with content"
            form = None if schema is None else compile_schema(closed(schema), assert_format=True)
            if form is not None and not form.is_valid(response.content):
                return f"{tool} answers {name} outside the schema it was asked under"
            if not FINITE.is_valid(response.content):
                return f"{tool} answers {name} with a value its server reads as another"
        return None

    def asking(self, tool: str) -> Asking:
        """Return what the server of ``tool`` may ask a person: nothing, where no rule names it."""
        return self.forwards_elicitation.get(tool, Asking())

    def forwarded(
        self,
        tool: str,
        result: types.InputRequiredResult,
        modes: frozenset[str],
        resumed: str | None = None,
    ) -> types.CallToolResult | types.InputRequiredResult | MCPError:
        """Return the upstream's request for input as the proxy forwards it, or a tool error.

        The round ends with the request, and the call may have acted, so each policy reading it
        holds the states before it too, as after an error. A request for a person's answer, a
        form or a URL the tool's `Asking` holds, is forwarded, its message opened by `ASKER`,
        with a state holding the upstream's own and the schema each form asked an answer under
        (None for a URL), which the server's request-state boundary seals (`proxy`); a sampling
        or a request for roots is not forwarded, a model's text or the client's files reaching
        the call held to no contract, and neither is a request its `Asking` refuses. One of a mode
        outside ``modes``, those the agent's client declares, is answered with the error naming
        what the client lacks (`_undeclared`), as no server relies on what a client does not
        declare. The states
        the call's step reached are kept under the state it is forwarded with, a round it
        ``resumed`` carrying the first round's on, for `Gate.completed`.
        """
        earlier = (
            {}
            if resumed is None
            else {id(m): (m, s, e) for m, s, e in self._rounds.pop(resumed, [])}
        )
        made: list[tuple[Monitor, Snapshot]] = []
        if self.policed(tool):
            for monitor in self.watching():
                kept = earlier.get(id(monitor))
                # A monitor no other call stepped since the round before holds the same call.
                stepped = kept[1] if kept and monitor.holds(kept[2]) else monitor.snapshot()
                made.append((monitor, stepped))
            self.errored(tool)
        asked: dict[str, Any] = {}
        sent: dict[str, types.InputRequest] = {}
        lacked: set[str] = set()
        asking = self.asking(tool)
        for name, request in (result.input_requests or {}).items():
            if not isinstance(request, types.ElicitRequest):
                text = f"{tool} asked for input other than a person's answer"
                return types.CallToolResult(content=[types.TextContent(text=text)], is_error=True)
            form = request.params
            refused = asking.refuses(tool, form)
            if refused is not None:
                return types.CallToolResult(
                    content=[types.TextContent(text=refused)], is_error=True
                )
            if form.mode not in modes:
                lacked.add(form.mode)
            asked[name] = (
                dict(form.requested_schema)
                if isinstance(form, types.ElicitRequestFormParams)
                else None
            )
            opened = form.model_copy(update={"message": ASKER.format(tool=tool) + form.message})
            sent[name] = request.model_copy(update={"params": opened})
        if lacked:
            return _undeclared(tool, lacked)
        # Minted once and read back byte for byte, the state is parsed alone (`_answered_input`).
        state = json.dumps({"state": result.request_state, "asked": asked})
        self._rounds[state] = [(m, stepped, m.snapshot()) for m, stepped in made]
        return types.InputRequiredResult(input_requests=sent, request_state=state)

    def completed(self, resumed: str) -> None:
        """Read a resumed call answered with a result: the one call it is was made.

        A resumed call is a retry of the request its first round made (MCP 2026-07-28), so each
        policy reading it was stepped by that round alone, and the states before the call its
        error reading held while the call might be abandoned are left now: each monitor no
        other call stepped since returns to the states the call's step reached, and the result
        then steps it. A monitor another call stepped keeps the states it holds, every one.
        """
        for monitor, stepped, ended in self._rounds.pop(resumed, []):
            if monitor.holds(ended):
                monitor.restore(stepped)

    def returned_for(self, flow: Flow, arguments: Mapping[str, Any], value: Any) -> str | None:
        """Return why a rule with ``fresh`` or ``key`` refuses ``value`` at its sink, or None.

        The value is one a source returned since the last call that may act, where the rule is
        ``fresh``, and in the latest answer of a source call that took the sink's call's value at
        the rule's ``key``, where it has one; a value inside the endorsed set passes too.
        """
        if flow.endorsed is not None and flow.endorsed.is_valid(value):
            return None
        kept = self.returned.get(self.holder(flow), {})
        held = (
            kept.get(json_key(arguments.get(flow.key)), set())
            if flow.key
            else set().union(*kept.values())
        )
        if json_key(value) in held:
            return None
        named = ", ".join(sorted(flow.sources))
        when = [
            *([_since(flow)] if flow.fresh else []),
            *([f"for this {flow.key}"] if flow.key else []),
        ]
        said = " and ".join(when)
        return flow.refused(
            f"flow {flow.name}: {flow.sink} holds a value none of {named} returned {said}"
        )

    def made(self, tool: str) -> tuple[int, bool]:
        """Withdraw every value a ``fresh`` rule's sources returned: ``tool`` may act.

        A call whose annotations do not say it is read-only may change what a reading reported
        (Mansoor et al. 2026, §4.1), so a value read before it reaches a fresh rule's sink no more.
        Every principal's calls reach the one server, so each principal's values are withdrawn.
        Return the call's ticket: how many calls that may act were made, and whether a preempting
        one is in flight, which `Gate.after` reads when the call's result arrives.
        """
        contract = self.contracts.get(tool)
        hints = frozenset() if contract is None else contract.hints
        if "readOnlyHint" not in hints:
            self._acts += 1
            self._preempting += tool in self.preempts
            if tool in self.preempts:
                self._preempted, self._preempter = self._preempted + 1, tool
        # A rule naming the calls that withdraw it is withdrawn by those alone.
        fresh = {flow.name for flow in self.flows if flow.withdraws(tool, hints)}
        for held in [held for held in self.returned if held[0] in fresh]:
            del self.returned[held]
        return self._acts, self._preempting > 0

    def arrived(self) -> int:
        """Return the stamp a call held in order arrives with: the preempting calls made so far."""
        return self._preempted

    def superseded(self, tool: str, arrived: int) -> str | None:
        """Return why a call that waited in order is not made, or None where it is made.

        A preempting call, as a robot's stop, is the later word on every call sent before it, as
        a robot's action server cancels every goal accepted at or before a cancel's stamp. A
        policy reads calls in the order they act, never the order they were sent in, so the
        rule is the gate's: a call that may act and arrived before a preempting call that was
        made while it waited is refused, naming that call; a read-only call is made.
        """
        if arrived == self._preempted:
            return None
        contract = self.contracts.get(tool)
        if contract is not None and "readOnlyHint" in contract.hints:
            return None
        return (
            f"{tool} was sent before {self._preempter}, which was made while it waited: "
            "send it again if it is still wanted"
        )

    def landed(self, tool: str) -> None:
        """Read that a preempting call that may act is in flight no more."""
        contract = self.contracts.get(tool)
        if tool in self.preempts and (contract is None or "readOnlyHint" not in contract.hints):
            self._preempting -= 1

    def current(self, ticket: tuple[int, bool] | None) -> bool:
        """Return whether no call that may act overlapped the call holding ``ticket``.

        Calls a fresh rule reads hold the order, so only a preempting call overlaps one: one in
        flight when it was sent, or one made since, may have acted after its source read.
        """
        return ticket is None or (ticket == (self._acts, False) and not self._preempting)

    @staticmethod
    def holder(flow: Flow) -> tuple[str, object]:
        """Return whom a rule's returned values are held for: its name and the call's principal."""
        return flow.name, _principal() if flow.scope == "principal" else None

    def ordered(self, tool: str) -> bool:
        """Return whether a call to ``tool`` is held in order: a policy or an ordered rule reads it.

        A rule with ``fresh`` or ``key`` reads which call came last, so its sources, its sink and,
        for a fresh rule, a call that may act take their place in the order beside a policy's.
        """
        if self.policed(tool):
            return True
        contract = self.contracts.get(tool)
        hints = frozenset({"readOnlyHint"}) if contract is None else contract.hints
        return any(
            ((flow.fresh or flow.key) and (tool in flow.sources or tool == flow.tool))
            or flow.withdraws(tool, hints)
            for flow in self.flows
        )

    def watching(self) -> list[Monitor]:
        """Return the monitor of each policy a call is read by: its principal's, for a scoped one.

        A policy of ``scope`` ``"principal"`` is a parametric property whose parameter is the
        principal the call's token names: each principal's calls are one instance's trace (Roşu
        and Chen 2012, Def. 12), so a yes one principal relays admits no call of another's. A
        shared policy reads every client's calls as one trace.
        """
        principal = _principal()
        mine = self.instances.setdefault(principal, {})
        return [
            mine.get(at) or mine.setdefault(at, Monitor(monitor.policy, clock=monitor.clock))
            if monitor.policy.scope == "principal"
            else monitor
            for at, monitor in enumerate(self.monitors)
        ]

    def now(self) -> Span:
        """Return the time, by the clock of the monitors that read one."""
        return next((m.now() for m in self.monitors if m.policy.lapses), (0.0, 0.0))

    def everyone(self) -> list[Monitor]:
        """Return every monitor stepped: each shared policy's, and every principal's instance."""
        shared = [m for m in self.monitors if m.policy.scope != "principal"]
        return shared + [m for mine in self.instances.values() for m in mine.values()]

    def stopped(self, tool: str) -> str | None:
        """Return the bad state a result took a policy to, which refuses a call to ``tool``.

        A result reaches a bad state after its call was made, so no call follows it but one to
        a tool of ``after_violation``, which no policy reads. Every principal's calls reach the
        one server, so a bad state any principal's instance holds stops each of them.
        """
        if tool in self.after_violation:
            return None
        for monitor in self.everyone():
            if held := sorted(monitor.held() & monitor.policy.bad):
                return f"{monitor.policy.name} holds {held[0]}: no call is made after it"
        return None

    def before(self, tool: str, arguments: dict[str, Any], *, resumed: bool = False) -> str | None:
        """Return why a call may not be made, or None.

        A ``resumed`` round is held to the contract and the flow rules and steps no policy:
        the one call it retries was stepped by its first round.
        """
        contract = self.contracts.get(tool)
        if contract is None:
            return f"{tool} is no tool the proxy holds"
        stopped = self.stopped(tool)
        if stopped is not None:
            return stopped
        if not contract.accepts.is_valid(arguments):
            return f"{tool} refuses its arguments ({contract.refused(arguments)})"
        if not FINITE.is_valid(arguments):
            where = unwritable(arguments, contract.names())
            return f"{tool} refuses its arguments ({where}a number its server reads as null)"
        flowing = self.flowing(tool, arguments)
        if flowing is not None:
            return flowing
        if resumed or not self.policed(tool):
            # No policy reads the call, so it steps none and leaves the states each held before
            # the last call a policy reads, which that call's error reads.
            return None
        return self.stepped(tool, arguments, contract.hints)

    def stepped(self, tool: str, arguments: dict[str, Any], hints: frozenset[str]) -> str | None:
        """Step each policy on a call it reads; return why it is refused, or None.

        A refused call is never made, so no policy steps on it: the session goes on as before.
        A preempting call overtaking the call in flight is also read where it acts before that
        call (`Gate.ahead`).
        """
        # Keep every instance's states where a call may overtake this one: it may step any.
        moving = None if self.preempts else arguments
        before = [(monitor, monitor.snapshot(moving)) for monitor in self.watching()]
        # With no call in flight `Gate.ahead` reads none, and a preempting call steps as any.
        overtaking = tool in self.preempts
        orders: list[tuple[Monitor, Snapshot]] = []
        for monitor, _ in before:
            refused = monitor.observe(tool, arguments, hints)
            if not refused and overtaking:
                refused, order = self.ahead(monitor, tool, arguments, hints)
                orders += [] if order is None else [(monitor, order)]
            if refused:
                for kept, snapshot in before:
                    kept.undo(moving, snapshot)
                # Name the calls that move the policy on from where the refusal leaves it, so an
                # agent reads what admits the call, not the state alone.
                ways = monitor.ways_out(tool, hints, arguments)
                return "; ".join([monitor.violations[-1], *ways])
        self.opened(tool, arguments, hints, before)
        for monitor, order in orders:
            monitor.join(order)
        return None

    def opened(
        self,
        tool: str,
        arguments: dict[str, Any],
        hints: frozenset[str],
        before: list[tuple[Monitor, Snapshot]],
    ) -> None:
        """Keep a call a policy read in its window: the call in flight, or one overtaking it.

        A call held in order opens the window, its monitors' states before it kept; a
        preempting call overtaking it is one of its events, the states after the call in flight
        kept at the first. Where no tool preempts, no call overtakes one, and none is kept: each
        monitor holds the states before the call it read last (`Monitor.errored`).
        """
        if not self.preempts:
            return
        if tool not in self.preempts:
            pre = {id(m): s for m, s in before}
            self._window = _Window(tool, arguments, hints, pre, self.now())
            return
        if self._window is None:
            return
        if self._window.made is None:
            self._window.made = {id(m): s for m, s in before}
        stepped = frozenset(id(monitor) for monitor, _ in before)
        event = _Event("call", tool, arguments, hints, None, stepped, self.now())
        self._window.events.append(event)

    def overtaken(self, tool: str, kind: str, arguments: Mapping[str, Any], value: Any) -> bool:
        """Read an outcome of a call in the window; return whether the window closed on it.

        An outcome of a preempting call is one of the window's events. The call in flight's own
        closes the window: beside the order the gate took, each overtaking call before its
        outcome, the gate holds the order where it came first (Bertoli et al. 2006, §3): from
        the states after it was sent, its outcome, then each overtaking call. A call that may
        not have acted, its outcome an error or unread, is also read from the states before it,
        and its result read as any where unread; the monitor's own error reading, which reads
        the last call it stepped, is not taken for it.
        """
        window = self._window
        if window is None or (tool != window.tool and tool not in self.preempts):
            return False
        hints, now = self.contracts[tool].hints, self.now()
        if tool != window.tool:
            stepped = frozenset(id(monitor) for monitor in self.watching())
            window.events.append(_Event(kind, tool, dict(arguments), hints, value, stepped, now))
            return False
        self._window = None
        for monitor in self.watching():
            pre, made = window.pre.get(id(monitor)), (window.made or {}).get(id(monitor))
            if pre is None:
                continue
            if kind != "result":
                monitor.join(window.replayed(monitor, pre).snapshot())
            if kind == "unread":
                # Since the last call stepped; the order replayed below reads what came before.
                monitor.imaged(tool, arguments, hints, now)
            if made is not None and kind in ("result", "unread"):
                step = "result" if kind == "result" else "any"
                monitor.join(window.replayed(monitor, made, step, value).snapshot())
            # The call in flight acted by now, if it did.
            monitor.settle(now)
        return True

    def ahead(
        self, monitor: Monitor, tool: str, arguments: dict[str, Any], hints: frozenset[str]
    ) -> tuple[bool, Snapshot | None]:
        """Return whether a preempting call is refused where it acts before the call in flight.

        The call in flight was stepped when it was sent, and a call overtaking it may act before
        its effect: from the states before it, each overtaking call is stepped, then it (Bertoli
        et al. 2006, §3). The states that order leaves are returned beside the verdict, None
        where ``monitor`` read no call in flight; the call reaching a bad state there is refused
        as any other step into one, and the call in flight reaching one is held, since it was
        sent. It acts after the overtaking call, at no time read yet (`Monitor.settle`).
        """
        window = self._window
        pre = None if window is None else window.pre.get(id(monitor))
        if window is None or pre is None:
            return False, None
        replay, now = window.replayed(monitor, pre), monitor.now()
        if replay.observe(tool, arguments, hints, now):
            monitor.violations.append(replay.violations[-1])
            return True, None
        later = (now[0], math.inf)
        replay.observe(window.tool, window.arguments, window.hints, now, later)
        return False, replay.snapshot()

    def flowing(self, tool: str, arguments: dict[str, Any]) -> str | None:
        """Return the flow rule a call breaks, or None."""
        for flow in self.flows:
            if flow.tool != tool or flow.argument not in arguments:
                continue
            value = arguments[flow.argument]
            if flow.fresh or flow.key:
                refused = self.returned_for(flow, arguments, value)
                if refused is not None:
                    return refused
                continue
            seen = self.seen if flow.scope != "principal" else self.seen_by.get(_principal(), {})
            sources = seen.get(json_key(value), set()) & flow.sources
            # A value equal to one a source returned is taken as that source's, and any other
            # as from elsewhere: the rule holds the first, or with ``only`` the second.
            if bool(sources) == flow.only or (
                flow.endorsed is not None and flow.endorsed.is_valid(value)
            ):
                continue
            if flow.only:
                named = ", ".join(sorted(flow.sources))
                return flow.refused(
                    f"flow {flow.name}: {flow.sink} holds a value none of {named} returned"
                )
            named = ", ".join(sorted(sources))
            return flow.refused(f"flow {flow.name}: {flow.sink} holds a value {named} returned")
        return None

    def stepped_on(
        self, tool: str, arguments: dict[str, Any], value: Any, hints: frozenset[str]
    ) -> str | None:
        """Step each policy on a call's result; return the bad state one may reach, or None.

        Where the result closes the window of a call preempting calls overtook, the order where
        it came first is held too (`Gate.overtaken`), and a bad state only that order reaches
        refuses the result as one the result steps into does.
        """
        if tool in self.after_violation:
            # No policy reads the tool, so its result steps none. Step them here, and a lapse into
            # a bad state would refuse the stop's result and not that of the call it overtook.
            return None
        monitors = self.watching()
        # Only a call in a window is read in another order than the one it is stepped in here.
        held = [(m, m.held()) for m in monitors] if self._window is not None else []
        stepped_bad = next((m for m in monitors if m.returned(tool, arguments, value, hints)), None)
        closed = self.overtaken(tool, "result", arguments, value)
        if stepped_bad is not None:
            return stepped_bad.violations[-1]
        if not closed:
            return None
        for monitor, before in held:
            if bad := sorted((monitor.held() - before) & monitor.policy.bad):
                message = f"{monitor.policy.name}: {tool} may have returned into {bad[0]}"
                message = monitor.policy.refused(message)
                monitor.violations.append(message)
                return message
        return None

    def errored(self, tool: str) -> None:
        """Hold each policy in the states before the call too: it answered with an error."""
        if self.overtaken(tool, "error", {}, None):
            return
        for monitor in self.watching():
            monitor.errored()

    def unread(self, tool: str, arguments: Mapping[str, Any]) -> None:
        """Hold each policy in every state the last call may have reached: no result of it is read.

        The call was made and its outcome is not known: its result was refused, it was canceled,
        or no result answered it. Every later call is refused where any such state reaches a bad
        one, and none is made once one is bad.
        """
        if not self.policed(tool) or self.overtaken(tool, "unread", arguments, None):
            return
        hints = self.contracts[tool].hints
        for monitor in self.watching():
            monitor.unread(tool, arguments, hints)

    def outside(self, contract: Contract, value: Any) -> str | None:
        """Return why ``value`` is no result ``contract`` lets a tool return, or None."""
        tool = contract.name
        if contract.returns is not None and not contract.returns.is_valid(value):
            if contract.declared is not None and contract.declared.is_valid(value):
                return f"{tool} returned a key its output schema does not declare, read closed"
            detail = contract.refused(value, result=True)
            return f"{tool} returned a value outside its contract ({detail})"
        if not FINITE.is_valid(value):
            where = unwritable(value, contract.names())
            read = f"{where}a number read as null"
            return f"{tool} returned a value its client reads as another ({read})"
        return contract.returned_again(value, self.minted) if contract.mints else None

    def after(
        self,
        tool: str,
        value: Any,
        arguments: Mapping[str, Any] | None = None,
        ticket: tuple[int, bool] | None = None,
    ) -> str | None:
        """Return why a result may not be passed on, or None; remember untrusted tools' values.

        Each policy steps on the result with the call's ``arguments``. A result refused is not
        read: each policy then holds every state a result of the call may reach (`unread`). A
        fresh rule keeps no value its source returned while a preempting call may have acted
        (`Gate.current`, from the call's ``ticket``). A value a tool returns again at a field it
        mints is refused: every proof over the library reads the two as two values.
        """
        contract = self.contracts[tool]
        refused = self.outside(contract, value)
        if refused is not None:
            self.unread(tool, arguments or {})
            return refused
        refused = self.stepped_on(tool, dict(arguments or {}), value, contract.hints)
        if refused is not None:
            return refused
        principal = _principal()
        for scope in sorted({flow.scope for flow in self.flows if tool in flow.sources}):
            seen = self.seen if scope != "principal" else self.seen_by.setdefault(principal, {})
            for leaf in _leaves(value):
                seen.setdefault(json_key(leaf), set()).add(tool)
        leaves = {json_key(leaf) for leaf in _leaves(value)}
        current = self.current(ticket)
        for flow in self.flows:
            if tool in flow.sources and (flow.fresh or flow.key) and (current or not flow.fresh):
                kept = self.returned.setdefault(self.holder(flow), {})
                # A keyed rule holds the latest value a source returned for each key, a rule with
                # none every value its sources returned.
                if flow.key:
                    kept[json_key((arguments or {}).get(flow.key))] = leaves
                else:
                    kept.setdefault(None, set()).update(leaves)
        return None


def _kind(value: Any) -> str:
    """Return the JSON Schema type whose instances include ``value``."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    return "array" if isinstance(value, list) else "object"


def _noted(schema: Mapping[str, Any], note: str) -> str:
    """Return the schema's description with ``note`` after it, or ``note`` where it has none."""
    described = schema.get("description")
    return f"{described}; {note}" if isinstance(described, str) and described else note


def _below(keyword: str, value: Any) -> Any:
    """Return the value of ``keyword`` with every schema it holds spelled out."""
    if keyword in _NAMED and isinstance(value, dict):
        return {name: _spelled(item) for name, item in value.items()}
    if keyword in _LISTED and isinstance(value, list):
        return [_spelled(item) for item in value]
    return _spelled(value) if keyword in _ONE else value


def _spelled(schema: Any) -> Any:
    """Return ``schema`` with each ``const`` spelled out and each ``pattern`` described.

    A ``const`` becomes its value's ``type`` and a one-value ``enum``, which the specification
    states equivalent (JSON Schema 2020-12 Validation, §6.1.3), and a ``description`` naming the
    value; a ``pattern`` stays and is named in the ``description``, an annotation. A ``const``
    beside an ``enum`` stays as written, since one schema holds one ``enum``.
    """
    if not isinstance(schema, dict):
        return schema
    spelled = {keyword: _below(keyword, value) for keyword, value in schema.items()}
    if "const" in spelled and "enum" not in spelled:
        value = spelled.pop("const")
        spelled.setdefault("type", _kind(value))
        spelled["enum"] = [value]
        spelled["description"] = _noted(spelled, f"always {json.dumps(value, sort_keys=True)}")
    if isinstance(pattern := spelled.get("pattern"), str):
        spelled["description"] = _noted(spelled, f"matches {pattern}")
    return spelled


def spelled_out(tool: types.Tool, *, assert_format: bool = False) -> types.Tool | None:
    """Return ``tool`` with its input schema spelled out for a model's template, or None.

    A chat template that renders a tool's parameters may drop a ``const`` or a ``pattern``, so
    the model never reads the value a call needs. The tool returned writes each ``const`` as
    its value's ``type``, a one-value ``enum`` and a ``description``, and names each
    ``pattern`` in a ``description``, an upstream description kept before it. It is returned
    only where valgebra proves the arguments it admits equal, both ways, to the published
    ones, read as `valgebra_planning.contracts.read_contract` reads them with
    ``assert_format``; None where it does not, and for a tool pydantic cannot write out, nested
    past its serializer's depth. A tool holding neither keyword is returned as it is. The output
    schema stays as published.
    """
    try:
        published = tool.model_dump(by_alias=True, exclude_none=True, mode="json")
    except ValueError:
        # pydantic writes a value only so deep, on Windows no deeper than the deepest constant
        # valgebra reads: a tool it cannot write out is not spelled out.
        return None
    spelled = _spelled(published["inputSchema"])
    if spelled == published["inputSchema"]:
        return tool
    before = read_tool(published, assert_format=assert_format).arguments
    after = read_tool(published | {"inputSchema": spelled}, assert_format=assert_format).arguments
    if before.relation_to(after) != "subset" or after.relation_to(before) != "subset":
        return None
    return tool.model_copy(update={"input_schema": spelled})


def _listed(tool: types.Tool, *, assert_format: bool) -> types.Tool:
    """Return the tool spelled out, or as published, with a warning naming it, where unproven."""
    spelled = spelled_out(tool, assert_format=assert_format)
    if spelled is not None:
        return spelled
    message = (
        f"{tool.name} is listed as published: valgebra does not prove its input schema "
        "spelled out equal to it"
    )
    # In a coroutine no caller's frame is on the stack: name `read_proxy`, which lists.
    warnings.warn(message, stacklevel=2)
    return tool


def _refusal(reason: str) -> types.CallToolResult:
    text = types.TextContent(text=f"refused: {reason}")
    return types.CallToolResult(content=[text], is_error=True)


def _modes(declared: types.ElicitationCapability | None) -> frozenset[str]:
    """Return the modes an elicitation capability names; one naming none is of forms alone.

    The capability is older than its modes, so one written with none declares forms, and one
    naming URLs alone declares no form (MCP 2026-07-28, ``ClientCapabilities``).
    """
    if declared is None:
        return frozenset()
    named = {"form": declared.form, "url": declared.url}
    return frozenset(mode for mode, held in named.items() if held is not None) or frozenset(
        {"form"}
    )


def _askable(context: ServerRequestContext[Any, Any]) -> frozenset[str]:
    """Return the modes the client a request came from can be asked by, through a call's result.

    A client of an older protocol reads no result that asks for input, whatever it declares.
    """
    stated = context.session.client_capabilities
    # A revision's name is its date, so the later of two is the greater text.
    if stated is None or context.protocol_version < _ASKS_BY_RESULT:
        return frozenset()
    return _modes(stated.elicitation)


def _undeclared(tool: str, modes: Iterable[str]) -> MCPError:
    """Return the error a call is answered with whose request the agent's client does not declare.

    A server returns it naming each capability it needs and the client left out (MCP 2026-07-28,
    ``MissingRequiredClientCapabilityError``): the client may declare it and call again.
    """
    needed = types.ElicitationCapability.model_validate({mode: {} for mode in modes})
    data = types.MissingRequiredClientCapabilityErrorData(
        required_capabilities=types.ClientCapabilities(elicitation=needed)
    )
    named = " and ".join(f"elicitation.{mode}" for mode in sorted(modes))
    return MCPError(
        types.MISSING_REQUIRED_CLIENT_CAPABILITY,
        f"{tool} asks a person, through a client declaring {named} by MCP {_ASKS_BY_RESULT}",
        data.model_dump(by_alias=True, exclude_none=True),
    )


def _required(error: Exception) -> frozenset[str]:
    """Return the modes an upstream's error says a client lacks, where it names nothing else."""
    if (
        not isinstance(error, MCPError)
        or error.error.code != types.MISSING_REQUIRED_CLIENT_CAPABILITY
    ):
        return frozenset()
    try:
        data = types.MissingRequiredClientCapabilityErrorData.model_validate(error.error.data)
    except ValueError:
        return frozenset()
    needed = data.required_capabilities
    if needed.model_dump(exclude_none=True).keys() != {"elicitation"}:
        return frozenset()
    return _modes(needed.elicitation)


def _answered_input(
    gate: Gate, params: types.CallToolRequestParams
) -> types.CallToolResult | tuple[str | None] | None:
    """Return the upstream's state a call's answers resume, or why they are refused.

    A call carrying answers resumes a request the proxy forwarded for its tool, and its answers
    are held to the schemas the request asked under. Its state is the one `Gate.forwarded`
    minted: the request-state boundary verified the client's echo before the call reached here
    and refused one it did not seal, for another call or another principal, or past its expiry.
    A call carrying none resumes nothing, and None is returned.
    """
    if params.request_state is None and params.input_responses is None:
        return None
    if params.name not in gate.forwards_elicitation or params.request_state is None:
        return _refusal(f"{params.name} answers no request the proxy forwarded")
    minted = json.loads(params.request_state)
    refused = gate.answers(params.name, params.input_responses, minted["asked"])
    return _refusal(refused) if refused is not None else (minted["state"],)


async def _made(
    gate: Gate,
    upstream: Client,
    params: types.CallToolRequestParams,
    resumed: tuple[str | None] | None,
    modes: frozenset[str],
) -> types.CallToolResult | types.InputRequiredResult:
    """Make a checked call through ``upstream``, the rounds driven here for a forwarding tool.

    Such a call declares the modes its library forwards among ``modes``, those the agent's client
    declares, so a server that asks no client it may not learns so before it acts.
    """
    arguments = dict(params.arguments or {})
    if params.name not in gate.forwards_elicitation:
        return await upstream.call_tool(params.name, arguments)
    # Drive the rounds here, so a request for a person's answer reaches the proxy's client.
    declared = DECLARED.set(gate.forwards_elicitation[params.name].modes & modes)
    try:
        result = await upstream.session.call_tool(
            params.name,
            arguments,
            input_responses=params.input_responses,
            request_state=None if resumed is None else resumed[0],
            allow_input_required=True,
        )
    finally:
        DECLARED.reset(declared)
    if not isinstance(result, (types.CallToolResult, types.InputRequiredResult)):
        msg = f"{params.name} answered a result of no kind the proxy reads"
        raise MCPError(-32603, msg)
    return result


def _read(
    gate: Gate,
    tool: str,
    arguments: dict[str, Any],
    result: types.CallToolResult | types.InputRequiredResult,
    modes: frozenset[str],
    ticket: tuple[int, bool] | None = None,
    resumed: str | None = None,
) -> types.CallToolResult | types.InputRequiredResult | MCPError:
    """Return what the agent is answered with, the upstream's answer checked.

    ``modes`` are those of the elicitation the agent's client declares (`Gate.forwarded`).
    ``resumed`` is the state a resumed round was forwarded with: answered with a result, the
    one call it retries was made (`Gate.completed`).
    """
    if isinstance(result, types.InputRequiredResult):
        return gate.forwarded(tool, result, modes, resumed)
    if result.is_error:
        if gate.policed(tool):
            gate.errored(tool)
        return gate.erred(tool, result)
    value = result.structured_content
    if value is None:
        value = "".join(getattr(block, "text", "") for block in result.content)
    if resumed is not None:
        gate.completed(resumed)
    refused = gate.after(tool, value, arguments, ticket)
    if refused is not None:
        return _refusal(refused)
    return gate.answered(tool, result, value)


async def _checked(
    gate: Gate, upstream: Client, params: types.CallToolRequestParams, modes: frozenset[str]
) -> types.CallToolResult | types.InputRequiredResult | MCPError:
    """Check a call, make it through ``upstream`` and check its result: the proxy's answer.

    ``modes`` are those of the elicitation the agent's client declares. An error is one the
    server raises, a mode a request needs and that client does not declare (`_undeclared`).
    A fault of the gate itself gives no verdict, and blocks (Xiao 2026, Def. 3): one before the
    call is sent makes none, and one while its result is read leaves an outcome unread, the call's
    whole image held (Bertoli et al. 2006, Def. 3.4).
    """
    arguments = dict(params.arguments or {})
    resumed = _answered_input(gate, params)
    if isinstance(resumed, types.CallToolResult):
        return resumed
    refused = gate.before(params.name, arguments, resumed=resumed is not None)
    if refused is not None:
        return _refusal(refused)
    ticket = gate.made(params.name)
    state = params.request_state if resumed is not None else None
    try:
        result = await _made(gate, upstream, params, resumed, modes)
        return _read(gate, params.name, arguments, result, modes, ticket, state)
    except BaseException as error:
        # Once the call is sent, every way it ends but a result read is an outcome unread, the
        # gate's own fault reading one among them: the call may have acted and returned anything,
        # so the gate holds every state it may have reached before anything else reads it. A
        # cancel, an exit or a group of them reaches the server's task as itself, after the gate
        # holds them.
        gate.unread(params.name, arguments)
        if not isinstance(error, Exception):
            raise
        lacked = _required(error)
        if lacked - modes and lacked <= gate.asking(params.name).modes:
            return _undeclared(params.name, lacked - modes)
        return _unanswered(params.name, error)
    finally:
        gate.landed(params.name)


def _unanswered(tool: str, error: Exception) -> types.CallToolResult:
    """Return the answer to a call that ended with ``error`` instead of a result read.

    Its message is the server's, the client's or one a value is written in, text no contract
    bounds, so the answer names the tool and what kind of end it was: a protocol error by its
    code, a request for input the proxy gives none of, a result the client refused, or one not
    read.
    """
    if isinstance(error, RuntimeError) and refused_by_client(error, tool):
        # The client's text holds the value, so the refusal names the tool alone.
        return _refusal(f"{tool} returned a value outside its contract, refused by the client")
    if isinstance(error, MCPError):
        said = f"error {error.error.code}"
    elif isinstance(error, InputRequiredRoundsExceededError):
        said = "it asked for input, which the proxy gives none of"
    else:
        said = "its result was not read"
    text = types.TextContent(text=f"{tool} did not answer: {said}")
    return types.CallToolResult(content=[text], is_error=True)


def _since(flow: Flow) -> str:
    """Return the calls whose last one a fresh rule's value must postdate, as a refusal says."""
    if not flow.withdrawn_by:
        return "since the last call that may act"
    return f"since the last call to {', '.join(sorted(flow.withdrawn_by))}"


def _gate(
    contracts: Mapping[str, Contract],
    *,
    policies: Sequence[Policy] = (),
    flows: Sequence[Flow] = (),
    after_violation: Iterable[str] = (),
    preempts: Iterable[str] = (),
    non_text_blocks: Iterable[str] | Mapping[str, Iterable[str]] = (),
    error_texts: Mapping[str, object] | None = None,
    forwards_elicitation: Mapping[str, Mapping[str, object]] | None = None,
    clock: Callable[[], float] = LAPSE_CLOCK,
) -> Gate:
    """Return the gate of one proxy, held to `ProxyRules`; a rule it lacks is a `TypeError`.

    So is a rule of another form, read as a library's file is: a letter of a string is no tool.
    """
    return Gate(
        contracts,
        [Monitor(policy, clock=clock) for policy in policies],
        flows,
        after_violation=tool_names(after_violation, "after_violation"),
        preempts=tool_names(preempts, "preempts"),
        non_text_blocks=passed_blocks(non_text_blocks, "non_text_blocks"),
        error_texts={
            tool: compile_schema(schema)
            for tool, schema in tool_schemas(
                {} if error_texts is None else error_texts, "error_texts"
            ).items()
        },
        forwards_elicitation={
            tool: Asking(*asked_sets(asking))
            for tool, asking in askings(
                {} if forwards_elicitation is None else forwards_elicitation, "forwards_elicitation"
            ).items()
        },
    )


def proxy(
    upstream: Client,
    listing: Sequence[types.Tool],
    contracts: Mapping[str, Contract],
    **rules: Unpack[ProxyRules],
) -> Server[Any]:
    """Return an MCP server answering ``listing`` through ``upstream``, every call checked.

    A call a policy reads holds the gate from its check to its result: an action's effect and
    its response travel apart, and a response may arrive after a later call is sent (Mansoor et
    al. 2026, §4.1), so a policy reading two calls in flight would read a call against states
    the other's result has not yet stepped, and an error against the states before the other.
    Each policy reads such calls in the order they act. A call no policy reads waits on none.
    A call holds the gate while the upstream holds it, so ``upstream`` is a client with a read
    timeout, as `valgebra_planning.servers.connect` takes one.

    Once a result takes a policy to a bad state every later call is refused but one to a tool
    of ``after_violation``, as a robot's stop; `Gate` refuses such a tool a policy reads. A
    call to a tool of ``preempts`` or ``after_violation`` is sent at once, past that order, and
    a policy reading one holds every order it may take beside a call it overtook. A call that
    may act and waited in that order while a preempting call was made is refused, not made: it
    was sent before the stop that is the later word (`Gate.superseded`). A result's text is the
    checked value alone, and a block that is not text is kept only for a tool of
    ``non_text_blocks`` (`Gate.answered`). An error's text is passed on where it lies
    in the JSON Schema ``error_texts`` gives its tool, and is otherwise a fixed text naming the
    tool (`Gate.erred`). A call to a tool of ``forwards_elicitation`` that the upstream answers
    by asking a person, a form or a URL, is answered with that request, and the answers that
    resume it are held to what was asked (`Gate.forwarded`). A server asks only a client that
    declares it can be asked, so ``upstream`` is then a client that writes what each call
    declares (`valgebra_planning.servers.declaring`), as
    ``connect(server, forwards_elicitation=True)`` returns, or one that answers a request
    itself; a ValueError says it is neither. A client must not change a
    request's state, and a server protects its integrity (MCP 2026-07-28, the multi round-trip
    pattern), so the server carries the mcp SDK's request-state boundary: a state leaves sealed
    under a key the process alone holds, bound to the call's tool and arguments, to the principal
    the token names, its client, issuer and subject, and to an expiry of ``SEALED_SECONDS``, and
    an echo it did not seal so is answered with a protocol error before any check reads it.
    """
    gate = _gate(contracts, **rules)
    if gate.forwards_elicitation and not (
        upstream.elicitation_callback or declaring in (upstream.middleware or ())
    ):
        message = (
            "forwards_elicitation needs an upstream client that declares it: "
            "servers.connect(server, forwards_elicitation=True), or a Client whose middleware "
            "holds servers.declaring"
        )
        raise ValueError(message)
    held = asyncio.Lock()

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        return types.ListToolsResult(tools=list(listing))

    async def checked(
        params: types.CallToolRequestParams, modes: frozenset[str]
    ) -> types.CallToolResult | types.InputRequiredResult | MCPError:
        # A preempting call, as a robot's stop, is sent at once, past the order: it acts while a
        # call held in order is in flight, and the gate reads it in either order (`Gate.ahead`).
        if params.name in gate.preempts or not gate.ordered(params.name):
            return await _checked(gate, upstream, params, modes)
        arrived = gate.arrived()
        async with held:
            superseded = gate.superseded(params.name, arrived)
            if superseded is not None:
                return _refusal(superseded)
            return await _checked(gate, upstream, params, modes)

    async def called(
        context: ServerRequestContext[Any, Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult | types.InputRequiredResult:
        answer = await checked(params, _askable(context))
        if isinstance(answer, MCPError):
            raise answer
        return answer

    server = Server("valgebra-planning proxy", on_list_tools=listed, on_call_tool=called)
    security = RequestStateSecurity.ephemeral(ttl=SEALED_SECONDS)
    server.middleware.append(RequestStateBoundary(security, default_audience=server.name))
    return server


async def read_proxy(
    upstream: Client,
    *,
    assert_format: bool = False,
    closed_results: bool = False,
    spell_out: bool = False,
    library: Mapping[str, Contract] | None = None,
    **rules: Unpack[ProxyRules],
) -> Server[Any]:
    """Return the proxy in front of the server ``upstream`` is connected to, its listing read once.

    The tools it lists and the contracts its gate holds are read from one listing
    (`valgebra_planning.servers.read_listing`), which refuses a cursor named twice and a listing
    past its page bound.

    Its tools are read with ``assert_format`` and ``closed_results`` as
    `valgebra_planning.servers.read_server` reads them, so a proxy held to a library's rules
    reads the server's tools as the library does. With ``spell_out``, each tool is listed as
    `spelled_out` returns it, and one it returns None for is listed as published, with a
    `UserWarning` naming it; spelling out changes no set the gate holds. A tool
    `read_server` leaves out, its schemas unread, is not listed, and a call to it is refused
    as one to no tool the proxy holds. The ``rules`` are `proxy`'s (`ProxyRules`).

    Given ``library``, a library's contracts by tool, the gate holds them in place of the
    listing's, as every plan and check over the library was made against them: each tool the
    library holds and `read_server` reads is listed as the library reads it (`_as_held`), its
    words among them, and any other is neither listed nor called, so no tool the library leaves
    out passes its policies by, and no word the server changed reaches the agent. Each way the
    listing parts from the library is a `UserWarning` naming the tool
    (`valgebra_planning.meaning.drifts`). A tool whose library schemas hold a number the SDK
    writes as null, as `1e999`, is left out with a `UserWarning` naming where (`_unwritten`),
    as `read_server` leaves out one a server lists so.
    """
    published = await read_listing(upstream)
    contracts = await read_server(
        upstream,
        assert_format=assert_format,
        closed_results=closed_results,
        listing=published,
    )
    if library is not None:
        for drift in drifts(library, contracts):
            undecided = "" if drift.certainty == "proven" else " (undecided)"
            warnings.warn(f"{drift.where}: {drift.finding}{undecided}", stacklevel=2)
        unwritten = {name: _unwritten(library[name]) for name in contracts if name in library}
        for name, where in unwritten.items():
            if where is not None:
                warnings.warn(f"{name} is left out: {where}", stacklevel=2)
        contracts = {name: library[name] for name, where in unwritten.items() if where is None}
        published = [
            _as_held(tool, contracts[tool.name]) for tool in published if tool.name in contracts
        ]
    held = [tool for tool in published if tool.name in contracts]
    listing = [_listed(tool, assert_format=assert_format) for tool in held] if spell_out else held
    return proxy(upstream, listing, contracts, **rules)


def _unwritten(contract: Contract) -> str | None:
    """Return where ``contract``'s schemas hold a number the SDK writes as null, or None.

    A library reads `1e999` as an infinity, and the SDK writes one as null, so the tool listed
    would show its client `"maximum": null`, no schema, where the gate holds the library's
    bound. The place is a JSON pointer into the schema (RFC 6901, §3).
    """
    inputs, outputs = contract.schemas
    for side, schema in (("input", inputs), ("output", outputs)):
        if (found := nonfinite(schema)) is not None:
            steps = (str(step).replace("~", "~0").replace("/", "~1") for step in found[0])
            pointer = "".join(f"/{step}" for step in steps)
            return f"its {side} schema holds a number the wire writes as null, at {pointer}"
    return None


def _as_held(tool: types.Tool, contract: Contract) -> types.Tool:
    """Return ``tool`` as ``contract`` reads it: its schemas, its words and its annotations.

    The annotations state each hint MCP declares as the gate reads it, a default the library
    leaves unset written out; the rest of the server's entry, as its icons, is kept.
    """
    inputs, outputs = contract.schemas
    hints = contract.hints
    annotations = types.ToolAnnotations(
        read_only_hint="readOnlyHint" in hints,
        destructive_hint="destructiveHint" in hints,
        idempotent_hint="idempotentHint" in hints,
        open_world_hint="openWorldHint" in hints,
    )
    return tool.model_copy(
        update={
            "input_schema": inputs,
            "output_schema": outputs,
            "title": contract.title or None,
            "description": contract.description or None,
            "annotations": annotations,
        }
    )


async def serve(
    upstream: Client,
    *,
    assert_format: bool = False,
    closed_results: bool = False,
    spell_out: bool = False,
    library: Mapping[str, Contract] | None = None,
    **rules: Unpack[ProxyRules],
) -> None:
    """Serve the proxy over stdio in front of the server ``upstream`` is connected to.

    The proxy is `read_proxy`'s, its tools read with ``assert_format`` and ``closed_results``,
    listed spelled out with ``spell_out``, held to ``library``'s contracts where it is given, and
    to ``rules`` (`ProxyRules`).
    """
    from mcp.server.stdio import stdio_server  # noqa: PLC0415 - only a served proxy needs it

    server = await read_proxy(
        upstream,
        assert_format=assert_format,
        closed_results=closed_results,
        spell_out=spell_out,
        library=library,
        **rules,
    )
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


def http_app(
    server: Server[Any],
    *,
    resource: str,
    issuer: str,
    verifier: TokenVerifier,
    scopes: Sequence[str] = (),
    origins: Sequence[str] = (),
) -> Starlette:
    """Return an ASGI app serving ``server`` over Streamable HTTP to authenticated clients alone.

    The app is an OAuth 2.1 resource server, as MCP 2026-07-28 has an HTTP server authorize:
    every request carries a bearer token, which ``verifier`` reads, issued for ``resource``, the
    proxy's canonical URL, as its audience, holding every scope of ``scopes``, and not past the
    ``expires_at`` the verifier gives it. A token given none is admitted for as long as the
    verifier admits it: an introspection response may leave ``exp`` out (RFC 7662, §2.2), and
    refusing a JWT access token without one, where it is required (RFC 9068, §2.2), is the
    verifier's. Any other request is answered 401, or 403 where a scope is missing, naming the
    protected resource metadata that points the client at ``issuer``, the authorization server. A
    request whose Host is not the resource's is answered 421, and one carrying an Origin not among
    ``origins`` 403, the check MCP asks of every connection against DNS rebinding. A token reaches
    no upstream: the proxy reaches its server on a connection of its own. Every client calls
    through the one gate ``server`` holds, and a rule of ``scope`` ``"principal"`` there reads each
    token's principal apart.
    Raises `ValueError` for a resource that is no HTTP URL.
    """
    where = urlsplit(resource)
    if where.scheme not in {"http", "https"} or not where.hostname:
        msg = f"the proxy's resource is an HTTP URL, not {resource!r}"
        raise ValueError(msg)
    security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=[where.netloc],
        allowed_origins=list(origins),
    )
    auth = AuthSettings.model_validate(
        {
            "issuer_url": issuer,
            "resource_server_url": resource,
            "required_scopes": list(scopes) or None,
            "validate_token_resource": True,
        }
    )
    # No `host`: mcp reads it only to guard a localhost app given no `transport_security`, and
    # this app is given its own.
    return server.streamable_http_app(
        streamable_http_path=where.path or "/",
        transport_security=security,
        auth=auth,
        token_verifier=verifier,
    )


async def serve_http(
    server: Server[Any],
    *,
    host: str,
    port: int,
    resource: str,
    issuer: str,
    verifier: TokenVerifier,
    scopes: Sequence[str] = (),
    origins: Sequence[str] = (),
) -> None:
    """Serve ``server``, a proxy `read_proxy` returns, on ``host`` and ``port`` as `http_app` does.

    It serves until its process is stopped.
    """
    app = http_app(
        server, resource=resource, issuer=issuer, verifier=verifier, scopes=scopes, origins=origins
    )
    await uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning")).serve()
