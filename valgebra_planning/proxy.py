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
task input is from elsewhere. The proxy serves the agent that starts it over stdio. It is a server
of the mcp SDK, whose app serves it over HTTP, and every client of one proxy calls through its one
gate, a policy or a flow rule of ``scope`` ``"principal"`` holding each principal its tokens name
apart, or through a gate of its own where its server treats each principal apart (`ProxyRules`),
and a call a policy reads holds the gate from its check to its result, so each policy
reads such calls in the order they act. Where calls overlap, a stop sent past a walk or a
question a person has not answered, each policy holds every state some order of them leaves
(`valgebra_planning._orders`). MCP 2026-07-28 has no session a client ends, so a
policy's pending states are not read there. A call the upstream answers with a protocol error,
or with a request for input, is answered with a tool error: the proxy gives no input, since a
value it never checked would reach the call, and forwards a request for a person's answer alone,
for a tool its library names, its state sealed and the answers held to what was asked. A call
made whose outcome the gate does not read, its result refused, the call canceled or answered by
no result, may have acted and returned anything, so each policy holds every state the call may
have reached, and one no answer came for may act at any later time. `GateMiddleware` puts the same
gate inside a server of the mcp SDK. Requires the ``mcp`` extra.
"""

from __future__ import annotations

import asyncio
import json
import logging
import math
import re
import warnings
from collections import deque
from collections.abc import (
    Awaitable,
    Callable,
    Collection,
    Generator,
    Hashable,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from functools import partial
from importlib.metadata import version
from itertools import count, islice
from typing import Any, Literal, NamedTuple, TypeAlias, TypedDict, TypeGuard, Unpack

from mcp import Client, InputRequiredRoundsExceededError, MCPError, types
from mcp.server import MethodHandler, MethodMiddleware, ServerRequestContext
from mcp.server.auth.middleware.auth_context import get_access_token
from mcp.server.auth.provider import principal_components
from mcp.server.context import CallNext, HandlerResult
from mcp.server.lowlevel import Server
from mcp.server.request_state import RequestStateBoundary, RequestStateSecurity
from mcp_types.version import MODERN_PROTOCOL_VERSIONS

from valgebra_planning import _orders
from valgebra_planning._provenance import Provenance, read_out
from valgebra_planning._shown import Shown
from valgebra_planning._valgebra import (
    Unsupported,
    Validator,
    closed,
    compile_schema,
    read_tool,
)
from valgebra_planning.contracts import (
    FINITE,
    Contract,
    Postcondition,
    nonfinite,
    read_contract,
    unwritable,
)
from valgebra_planning.flows import Flow, check_flow
from valgebra_planning.library import (
    asked_sets,
    askings,
    passed_blocks,
    settled_tools,
    tool_names,
    tool_schemas,
)
from valgebra_planning.meaning import drifts
from valgebra_planning.policy import (
    LAPSE_CLOCK,
    Monitor,
    Policy,
    check_after_violation,
    check_policy,
    check_settles,
)
from valgebra_planning.program import printable
from valgebra_planning.servers import (
    DECLARED,
    UNSTRUCTURED,
    Heard,
    Rounds,
    answered_by_server,
    answered_value,
    answers,
    declaring,
    never_sent,
    read_listing,
    read_server,
    refused_by_client,
)

__all__ = [
    "ASKER",
    "Asking",
    "Call",
    "Events",
    "Gate",
    "GateMiddleware",
    "Outcome",
    "ProxyRules",
    "Record",
    "Refusal",
    "proxy",
    "read_proxy",
    "serve",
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


_LOG = logging.getLogger("valgebra_planning.proxy")
#: How long a forwarded request for input stays answerable, in seconds: a person's answer.
SEALED_SECONDS = 600


#: What `_CALLER` holds where the server names no caller: the call's token does.
_BY_TOKEN: Any = object()
#: The principal of the call being answered, as `ProxyRules`'s ``principal`` names it. Each call
#: sets its own before the gate reads it.
_CALLER: ContextVar[Any] = ContextVar("_CALLER", default=_BY_TOKEN)
#: The tools the caller of the call being answered is offered, None for each the proxy holds: set
#: beside `_CALLER`, and read where a refusal names another tool (`Gate.told`).
_OFFERED: ContextVar[frozenset[str] | None] = ContextVar("_OFFERED", default=None)


def _principal() -> Any:
    """Return the principal of the call: whom the server names, or whom the call's token does.

    A token names its client, issuer and subject: the mcp SDK reads its principal so for the
    sessions it owns and the request states it binds. A subject the verifier left in the claims
    alone is read there, as the SDK reads the issuer. A call over stdio carries no token, and its
    one client is one principal, None.
    """
    caller = _CALLER.get()
    if caller is not _BY_TOKEN:
        return caller
    token = get_access_token()
    if token is None:
        return None
    client, issuer, subject = principal_components(token)
    claimed = (token.claims or {}).get("sub")
    return client, issuer, subject or (str(claimed) if claimed else None)


def _named(
    names: Callable[[ServerRequestContext[Any, Any]], Hashable | None],
    context: ServerRequestContext[Any, Any],
) -> Hashable | None:
    """Return whom ``names`` says makes a call.

    Raises `TypeError` for an object equal to itself alone, as a request's user made anew for each
    or a coroutine: a caller's next call would be another caller's, and a rule would hold no one.
    """
    caller = names(context)
    if caller is not None and type(caller).__eq__ is object.__eq__:
        message = (
            f"principal names a caller by a {type(caller).__name__}, which equals itself alone: "
            "name one by a value two calls of theirs give alike"
        )
        raise TypeError(message)
    return caller


def _unnamed(*, over_http: bool) -> str | None:
    """Return what makes a call no principal is told from another by, or None where one is.

    A call ``over_http`` may be anyone's where neither the server nor a token the mcp SDK read
    names who makes it, as where the host reads its tokens before the SDK does. A token names its
    subject, a client acting for itself among them (RFC 9068, §2.2), and an introspection may
    leave it out (RFC 7662, §2.2): two people who sign in through one client are then one
    principal.
    """
    principal = _principal()
    if principal is None:
        return "a caller nothing names" if over_http else None
    if _CALLER.get() is _BY_TOKEN and principal[2] is None:
        return "a token naming no subject"
    return None


class ProxyRules(TypedDict, total=False):
    """The rules a proxy holds each call to and the roles it gives tools, as `proxy` takes them.

    `read_proxy` and `serve` pass each on to `proxy`: ``policies`` and ``flows``, the tools of
    ``after_violation`` called after a violation, those of ``preempts`` sent at once, the tools
    whose lost calls each tool of ``settles`` ends, those of ``non_text_blocks`` answering their
    blocks other than text, the set ``error_texts`` holds
    each error's text to, and what each tool of ``forwards_elicitation`` may ask a person, as
    `valgebra_planning.library.forwards_elicitation` reads it (`Asking`). ``postconditions`` say
    what a call that may act leaves a later read showing, and hold the read where no other call
    that may act was out or sent from the first to the read's answer. ``clock`` is the one
    a policy's lapses are read by, in seconds, `LAPSE_CLOCK` where none is given, which counts
    the time the host is suspended. ``principal`` names who makes a call, from the request the
    server's own login has read, by a value two calls of theirs give alike, or None for nobody: a
    token the mcp SDK did not read names no one, and one person of two customers is one principal
    of a token that names the person. ``apart`` says that the server treats each principal apart,
    so that what one calls changes nothing another reads or does: each is then held by a gate of
    its own, and every rule is of ``scope`` ``"principal"``. ``offers`` returns the names of the
    tools a principal is listed and may call, None standing for the one client over stdio.
    ``record`` is told how each call ended (`Record`), as MCP asks a client to log the use of tools
    for audit (MCP 2026-07-28, Tools, Security Considerations). It runs on the loop that answers,
    so it hands its record on and returns; one that raises is logged, and the call answered all
    the same, since it has acted by then. With none, the log of ``valgebra_planning.proxy`` warns
    of each call that is not answered with its result, and names no principal. ``events`` is what
    the host reports to the policies that read it, as a person's stop (`Events`).
    """

    policies: Sequence[Policy]
    flows: Sequence[Flow]
    after_violation: Iterable[str]
    preempts: Iterable[str]
    settles: Mapping[str, Iterable[str] | Mapping[str, Iterable[str]]] | None
    non_text_blocks: Iterable[str] | Mapping[str, Iterable[str]]
    error_texts: Mapping[str, object] | None
    forwards_elicitation: Mapping[str, Mapping[str, object]]
    postconditions: Sequence[Postcondition]
    clock: Callable[[], float]
    principal: Callable[[ServerRequestContext[Any, Any]], Hashable | None] | None
    apart: bool
    offers: Callable[[Hashable | None], Collection[str]] | None
    record: Callable[[Record], None] | None
    events: Events | None


class Events:
    """What a host tells the policies of its proxy: an event no call makes, as a person's stop.

    `proxy`, `read_proxy` and `GateMiddleware` take one as ``events``, and a transition of a policy
    reads an event by its name, ``{"from": "yes", "event": "stopped", "to": "unasked"}``. Nothing
    holds what was reported before a proxy was made: the host reports what still holds as it
    starts one.
    """

    def __init__(self) -> None:
        self.proxies: list[_Callers] = []

    def report(self, event: str) -> None:
        """Step each policy reading ``event`` on it, for every principal, now.

        Call it on the loop that serves the proxy: another thread hands it over,
        ``loop.call_soon_threadsafe(events.report, "stopped")``. An event no policy reads is a
        ValueError, since a stop reported by a misspelled name would stop nothing.
        """
        read = {
            step.event
            for callers in self.proxies
            for monitor in callers.held.gate.monitors
            for step in monitor.policy.reports
        }
        if event not in read:
            named = ", ".join(sorted(read)) or "none"
            message = f"no policy reads the event {event!r}; those read: {named}"
            raise ValueError(message)
        for callers in self.proxies:
            callers.reported(event)


class Refusal(str):
    """Why a call is not made or its result not passed on, and what refuses it.

    ``rule`` is ``policy``, ``flow`` or ``postcondition`` and the rule's name, or what else holds
    a call: ``input schema``, ``output schema``, ``echoes``, ``mints``, ``preempts``,
    ``forwardsElicitation``, ``offers``, ``principal``, or ``tools`` for a tool the proxy lacks.
    ``where`` is where in it: the paths of a value's failures, each with the keyword it breaks, or
    the bad state a policy holds. Neither holds a value of the call or of its result.
    """

    __slots__ = ("rule", "where")

    rule: str
    where: str | None


def _refusal(said: str, rule: str, where: str | None = None) -> Refusal:
    """Return ``said``, the text the agent reads, with the rule it is of."""
    # A `__new__` that sets the two takes 1,200 instructions more a refusal.
    refusal = Refusal(said)
    refusal.rule, refusal.where = rule, where
    return refusal


#: How a call ended, as a `Record` says it.
Outcome: TypeAlias = Literal[
    "answered", "asked", "refused", "withheld", "error", "unsent", "unanswered"
]


@dataclass(frozen=True, slots=True)
class Record:
    """How one call ended: who made it, to which tool, and what refused it, with no value of it.

    ``outcome`` is ``answered``, its checked result passed on; ``asked``, its server's question
    passed on to a person; ``refused``, the call not made; ``withheld``, the call made and its
    result not passed on; ``error``, its server's answer; ``unsent``, the call not made, its server
    not reached or the call over before its turn; or ``unanswered``, no result read of a call that
    may act yet. ``principal`` is whom `ProxyRules`'s ``principal`` or the call's token names, None
    over stdio. ``tool`` is None for a name the proxy holds no tool of, which is the caller's own
    text. ``rule`` and ``where`` are the `Refusal`'s, None where nothing refused the call.
    """

    principal: Hashable | None
    tool: str | None
    outcome: Outcome
    rule: str | None = None
    where: str | None = None

    @property
    def line(self) -> str:
        """Return the record as a line of a log, its principal left out."""
        why = "" if self.rule is None else f": {self.rule}"
        where = "" if self.where is None else f" ({self.where})"
        return printable(f"{self.tool or 'no tool the proxy holds'} {self.outcome}{why}{where}")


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


#: The property a result that is no object stands at for a client of an earlier revision than
#: 2026-07-28, as the SDK's own server encloses it (`_enclosed`).
_RESULT = "result"
#: The revision of MCP whose results may ask for input, a request naming its client's capabilities.
_ASKS_BY_RESULT = "2026-07-28"
#: What a forwarded request's message opens with: the person's client names the proxy as the
#: server asking, and the server behind it is the one that wrote the rest.
ASKER = "The server behind this proxy asks, through {tool}: "
#: Why the answer to a request is not sent on: one was, its time passed, or another was asked.
ANSWERED = "{tool} answers no request open for its caller: whom it asked answers once, in time"
#: Why a call is refused where what it may do turns on who makes it, and nothing says who does.
UNNAMED = "{tool} is asked by {caller}, and each principal is held apart"
#: Why a call to a tool the proxy does not list to its caller is refused, whoever else may call it.
UNLISTED = "{tool} is no tool the proxy holds"
#: What a proxy warns of a server whose instructions no library's stand for.
_UNTOLD = (
    "the server gives instructions, which no agent of the proxy reads: "
    "write what it is to be told under 'instructions' in the library's tools.json"
)
#: What a tool that ran and gave the gate no result to read is answered with, beside the code.
_UNREAD = "the tool returned no result the gate reads"


@dataclass(slots=True, eq=False)
class Call(_orders.Sent):
    """One call the gate admitted, from its send until it ends."""

    #: The rules a value it returns is fresh for, None where the gate was told of no send.
    fresh: set[str] | None = None
    #: The rules whose readings it withdraws, and those an argument of it passed that no call made
    #: since withdrew and no later answer replaced: a later round of it sends the value the first
    #: did.
    withdraws: frozenset[str] = frozenset()
    passed: set[str] = field(default_factory=set)
    #: The rules with a ``key`` another call was answered for since its first round.
    beside: set[str] = field(default_factory=set)
    #: How often each policy's states had lapsed into a bad one as it was sent, by the policy's
    #: name. A preempting call alone keeps it: no other is sent past such a lapse (`Gate.stopped`).
    fallen: Mapping[str, int] = field(default_factory=dict)
    #: How many preempting calls were made before it (`Gate.superseded`).
    arrived: int = 0
    #: The number the request for input it ended a round with is told by, and when that request
    #: is answerable no more.
    number: int = 0
    until: float = math.inf
    #: Whether its server answered a round with its state alone, and may work on: nothing settled
    #: the work since, and no later round asked a person.
    handed: bool = False
    #: Who made it, as the policies that tell principals apart read it, and as the flow rules and
    #: the answer to its request do.
    principal: object = None
    caller: object = None


@dataclass(slots=True)
class Gate:
    """The checks a proxy holds each call to, and the values each untrusted tool returned."""

    contracts: Mapping[str, Contract]
    monitors: list[Monitor]
    flows: Sequence[Flow]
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
    #: What the library says a call that may act leaves a later read showing.
    postconditions: Sequence[Postcondition] = ()
    #: A policy of ``scope`` ``"principal"``'s monitor for each principal, by its index among
    #: ``monitors``, whose own monitor is never stepped.
    instances: dict[object, dict[int, Monitor]] = field(default_factory=dict)
    #: The tools a call is made to at once, past the order a policy's calls hold, as a robot's
    #: stop; every tool of ``after_violation`` is one too.
    preempts: frozenset[str] = frozenset()
    #: What each call returned at a field its tool mints (`Contract.returned_again`): one the
    #: server returns again, to any principal, breaks the library's claim.
    minted: set[tuple[str, tuple[str, ...], object]] = field(default_factory=set)
    #: The clock a forwarded request's time is counted by.
    clock: Callable[[], float] = field(default=LAPSE_CLOCK, repr=False)
    #: The tools each tool settles, each with the arguments the two calls agree on: once a call to
    #: it acts, no such call of theirs lost before acts.
    settles: Mapping[str, Mapping[str, AbstractSet[str]]] = field(default_factory=dict)
    #: What a forwarded request's message opens with: nothing, inside the server that asks.
    asker: str = field(default=ASKER, repr=False)
    #: The numbers forwarded requests are told by, one sequence for every gate of a proxy.
    numbers: Iterator[int] = field(default_factory=lambda: count(1), repr=False)
    #: The one call out a policy reads, where no other is; and each of them where several are, a
    #: request a person has not answered among them. ``_late`` says one was made that no answer
    #: will come for, which a policy may be stepped by at any later time.
    _alone: Call | None = field(default=None, init=False, repr=False)
    _out: dict[Call, None] = field(default_factory=dict, init=False, repr=False)
    _late: bool = field(default=False, init=False, repr=False)
    #: The call `Gate.before` admitted last, for `Gate.made`.
    _admitted: Call | None = field(default=None, init=False, repr=False)
    #: The calls waiting for a person's answer, by the number their state is sealed with.
    _asked: dict[int, Call] = field(default_factory=dict, init=False, repr=False)
    #: The calls out a fresh rule reads, and the rules a call no answer came for may withdraw.
    _reading: list[Call] = field(default_factory=list, init=False, repr=False)
    _withdrawn: frozenset[str] = field(default=frozenset(), init=False, repr=False)
    #: How many calls were made, and the last of each tool's that no answer will come for.
    _sent: int = field(default=0, init=False, repr=False)
    _lost: dict[tuple[object, ...], Call] = field(default_factory=dict, init=False, repr=False)
    #: How many preempting calls that may act were made, and the last one's tool: a call that
    #: waited in order while one was made was sent before it (`Gate.superseded`).
    _preempted: int = field(default=0, init=False, repr=False)
    _preempter: str = field(default="", init=False, repr=False)
    #: What each flow rule holds of the values its sources returned.
    _provenance: Provenance = field(init=False, repr=False)
    #: Which policies read each tool, by their index among ``monitors``.
    _readers: dict[str, tuple[int, ...]] = field(default_factory=dict, init=False, repr=False)
    #: The principals of ``instances`` a call moved since each was last read to hold no bad state.
    _moved: dict[object, None] = field(default_factory=dict, init=False, repr=False)
    #: Whether time alone may move a policy, and an instance of ``instances``.
    _timed: bool = field(default=False, init=False, repr=False)
    _lapsing: bool = field(default=False, init=False, repr=False)
    #: The monitors of ``monitors`` whose own states are held: each shared policy's, and that of a
    #: principal's which time alone may take from where the host's event left it to a bad state.
    _common: list[Monitor] = field(default_factory=list, init=False, repr=False)
    #: What a read is held to by ``postconditions``, None where there is none.
    _shown: Shown | None = field(default=None, init=False, repr=False)
    #: Whether a policy or a flow rule holds each principal's calls apart.
    scoped: bool = field(default=False, init=False)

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
        scoped = [m.policy for m in self.monitors if m.policy.scope == "principal"]
        self.scoped = bool(scoped) or any(flow.scope == "principal" for flow in self.flows)
        self._timed = any(monitor.policy.lapses for monitor in self.monitors)
        self._lapsing = any(policy.lapses for policy in scoped)
        self._common = [
            m
            for m in self.monitors
            if m.policy.scope != "principal" or (m.policy.reports and m.policy.lapses)
        ]
        for flow in self.flows:
            check_flow(flow, self.contracts)
        # What a rule's sources returned is kept by the rule's name (`Provenance`), so two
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
        check_settles(self.settles, self.contracts)
        self._provenance = Provenance(self.flows, self.contracts)
        if self.postconditions:
            self._shown = Shown(self.postconditions)
        self.preempts |= self.after_violation
        check_after_violation(
            self.after_violation, [monitor.policy for monitor in self.monitors], self.contracts
        )

    def readers(self, tool: str) -> tuple[int, ...]:
        """Return the index of each policy reading a call to ``tool``, by its name or its hints."""
        held = self._readers.get(tool)
        if held is None:
            contract = self.contracts.get(tool)
            held = self._readers[tool] = tuple(
                at
                for at, monitor in enumerate(self.monitors)
                if contract is not None
                and any(t.reads(tool, contract.hints) for t in monitor.policy.transitions)
            )
        return held

    def policed(self, tool: str) -> bool:
        """Return whether a policy reads a call to ``tool``, by its name or by its hints."""
        return bool(self.readers(tool))

    def answered(self, tool: str, result: types.CallToolResult, value: Any) -> types.CallToolResult:
        """Return a result whose ``value`` passed every check as the agent reads it.

        Its text is the checked value, its JSON where the tool answered with structured content, a
        null among it, and no other text the upstream wrote: a client hands a model the text, and
        the gate checks the value. A tool declaring no output schema answers a value no check
        reads, and is answered as the upstream wrote it, or, where ``non_text_blocks`` names it, by
        its blocks of the types named alone.
        """
        if self.contracts[tool].returns is None:
            if tool in self.non_text_blocks:
                return types.CallToolResult(content=[*self.beside(tool, result)])
            return result
        text = _json(value) if "structured_content" in result.model_fields_set else value
        return types.CallToolResult(
            content=[types.TextContent(text=text), *self.beside(tool, result)],
            structured_content=result.structured_content,
        )

    def beside(self, tool: str, result: types.CallToolResult) -> Sequence[types.ContentBlock]:
        """Return the blocks of a result the agent reads beside its checked value.

        A block that is not text is one only for a tool of ``non_text_blocks``, and only of a type
        named for it. Of a tool declaring no output schema that it does not name each is one.
        """
        passed = self.non_text_blocks.get(tool)
        if passed is None:
            return result.content if self.contracts[tool].returns is None else []
        return [block for block in result.content if block.type in passed]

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
        call: Call,
        result: types.InputRequiredResult,
        modes: frozenset[str],
    ) -> types.CallToolResult | types.InputRequiredResult | MCPError:
        """Return the upstream's request for input as the proxy forwards it, or a tool error.

        A request for a person's answer, a form or a URL the tool's `Asking` holds, is forwarded,
        its message opened by `ASKER`, with a state holding the upstream's own, the call's number
        and the schema each form asked an answer under (None for a URL), which the server's
        request-state boundary seals (`proxy`). A sampling or a request for roots is not forwarded,
        a model's text or the client's files reaching the call held to no contract, and neither is
        a request its `Asking` refuses. One of a mode outside ``modes``, those the agent's client
        declares, is answered with the error naming what the client lacks (`_undeclared`), as no
        server relies on what a client does not declare.

        A server that works on answers its state alone, asking nothing: inside it (`GateMiddleware`)
        that reaches the client, which sends the call again, and its state is sealed as well.

        The round ends with the request, and the call may have acted in it. One forwarded is a
        call still out until its answer: acted or not, and acting no more before the round that
        carries the answer, but where the server works on (`waits`). One not forwarded has ended, as
        with an error.
        """
        tool = call.tool
        asked: dict[str, Any] = {}
        sent: dict[str, types.InputRequest] = {}
        lacked: set[str] = set()
        asking, refused = self.asking(tool), None
        for name, request in (result.input_requests or {}).items():
            if not isinstance(request, types.ElicitRequest):
                refused = f"{tool} asked for input other than a person's answer"
                break
            form = request.params
            refused = asking.refuses(tool, form)
            if refused is not None:
                break
            if form.mode not in modes:
                lacked.add(form.mode)
            asked[name] = (
                dict(form.requested_schema)
                if isinstance(form, types.ElicitRequestFormParams)
                else None
            )
            opened = form.model_copy(
                update={"message": self.asker.format(tool=tool) + form.message}
            )
            sent[name] = request.model_copy(update={"params": opened})
        if refused is not None or lacked:
            self.ends(call, "error")
            if refused is None:
                return _undeclared(tool, lacked)
            return types.CallToolResult(content=[types.TextContent(text=refused)], is_error=True)
        # Minted once and read back byte for byte, the state is parsed alone (`_answered_input`).
        # Its number names this call: a server's own state may be one text for two calls.
        self.waits(call, handed=not sent)
        state = {"call": call.number, "state": result.request_state, "asked": asked}
        return types.InputRequiredResult(
            input_requests=sent or None, request_state=json.dumps(state)
        )

    def waits(self, call: Call, *, handed: bool = False) -> None:
        """Hold ``call`` as out between two rounds, for as long as a request's state is sealed.

        A round's answer ends its request (MCP 2026-07-28, the multi round-trip pattern), and the
        call acted or not, its result may be reached already. One that asks a person acts no more
        before its next round is sent. One answered with a state alone is ``handed`` over: the
        protocol says nothing of the work, so the call is as it was while its round was out, until
        its next round is answered or a call that settles it is (`settled`).
        """
        call.handed, call.gone = handed, self._sent if handed else math.inf
        if call.monitors:
            self.overlap()
            for monitor in call.monitors:
                _orders.asked(monitor, call, handed=handed)
        if not handed:
            self.landed(call)
        call.number, call.until = next(self.numbers), self.clock() + SEALED_SECONDS
        call.caller = _principal()
        self._asked[call.number] = call

    def question(self, number: int) -> Call | None:
        """Return the call whose request bears ``number``, or None where its answer was taken.

        A server that asks for input holds an answer to one use where a second would act again
        (MCP 2026-07-28, the multi round-trip pattern), and one yes sent twice is two calls no
        policy read apart.
        """
        self.expire()
        return self._asked.get(number)

    def expire(self) -> None:
        """End each call whose next round did not come in time: its state is read no more."""
        # The first asked is the first to expire: each is held for the same time.
        while (call := next(iter(self._asked.values()), None)) and call.until <= self.clock():
            self.dropped(call)

    def dropped(self, call: Call) -> bool:
        """End ``call`` where no round of it follows; return whether it waited.

        It ends as with an error, but one ``handed`` over, which may act yet.
        """
        if self._asked.pop(call.number, None) is None:
            return False
        if call.handed:
            self.lost(call)
        else:
            self.ends(call, "error")
        return True

    def returned_for(
        self, flow: Flow, arguments: Mapping[str, Any], value: Any, *, passed: bool = False
    ) -> str | None:
        """Return why a rule with ``only`` refuses ``value`` at its sink, or None.

        The value, or each item of the array it is, is one a source returned since the last call
        that may act, where the rule is ``fresh``, and in the latest answer of a source call that
        took the sink's call's value at the rule's ``key``, where it has one. One that ``passed`` in
        the call's first round, that no other call withdrew and no later answer replaced, passes too
        (`Call.passed`).
        """
        if passed or self._provenance.admits(flow, value, arguments, _principal()):
            return None
        when = [
            *([self.since(flow)] if flow.fresh else []),
            *([f"for this {flow.key}"] if flow.key else []),
        ]
        said = "".join([" ", " and ".join(when)] if when else [])
        lost = (call for call in self._lost.values() if flow.name in call.withdraws)
        named = self.told(flow.sources)
        refused = f"flow {flow.name}: {flow.sink} holds a value none of {named} returned{said}"
        return flow.refused("; ".join([refused, *self.unsettled(lost)]))

    def since(self, flow: Flow) -> str:
        """Return the calls whose last one a fresh rule's value must postdate, as a refusal says."""
        if not flow.withdrawn_by:
            return "since the last call that may act"
        return f"since the last call to {self.told(flow.withdrawn_by)}"

    def hidden(self) -> frozenset[str]:
        """Return the tools the caller is not offered, which no refusal of its calls names."""
        offered = _OFFERED.get()
        return frozenset() if offered is None else frozenset(self.contracts) - offered

    def told(self, names: Iterable[str], between: str = ", ") -> str:
        """Return ``names`` as a refusal says them: a tool the caller is not offered is unnamed.

        A mapping gives what is said of each.

        A call to it is answered as to one the proxy lacks, so an agent told its name spends a
        turn on it, or reads it as another route to what was refused (`Monitor.ways_out`).
        """
        said = names if isinstance(names, Mapping) else {name: name for name in names}
        hidden = self.hidden()
        unnamed = ["a tool you are not offered"] if said.keys() & hidden else []
        return between.join([*(said[name] for name in sorted(said.keys() - hidden)), *unnamed])

    def unsettled(self, lost: Iterable[Call]) -> list[str]:
        """Return what a refusal says of each of ``lost``: that it may act yet, and what ends it."""
        said = []
        for call in lost:
            settling = {
                by: f"{by} with the same {' and '.join(sorted(ended[call.tool]))}"
                if ended[call.tool]
                else by
                for by, ended in self.settles.items()
                if call.tool in ended
            }
            way = f": {self.told(settling, ' or ')} ends it" if settling else ""
            said.append(f"a call to {self.told([call.tool])} no answer came for may act yet{way}")
        # Two lost calls that one argument tells apart are said alike: no value is named.
        return [*dict.fromkeys(said)]

    def made(self, tool: str) -> Call:
        """Read the call to ``tool`` just admitted as sent; return it, as its outcome is read by.

        A call whose annotations do not say it is read-only may change what a reading reported
        (Mansoor et al. 2026, §4.1), so a value read before it reaches a fresh rule's sink no more,
        and neither does one read while it is out: a rule is withdrawn by the calls it names, or
        by any that may act. Every principal's calls reach the one server, so each principal's
        values are withdrawn. A call no answer came for may act at any later time, and withdraws
        each reading after it, until a call that settles it is answered (`settled`). A value may
        have been read in any round of its call, so a later round makes nothing fresh again.
        """
        contract = self.contracts.get(tool)
        hints = frozenset() if contract is None else contract.hints
        call, self._admitted = self._admitted, None
        if call is None or call.tool != tool:
            call = Call(tool, {}, hints)
        self._sent += 1
        if "readOnlyHint" not in hints and tool in self.preempts:
            self._preempted, self._preempter = self._preempted + 1, tool
        if self._shown is not None:
            settled = all("readOnlyHint" in lost.hints for lost in self._lost.values())
            self._shown.sends(call, settled=settled)
        if not self.flows:
            return call
        call.caller = _principal()
        # A rule naming the calls that withdraw it is withdrawn by those alone.
        call.withdraws = frozenset(flow.name for flow in self.flows if flow.withdraws(tool, hints))
        if call.withdraws:
            self._provenance.withdraw(call.withdraws)
        for other in (*self._reading, *self._asked.values()):
            other.fresh = (other.fresh or set()) - call.withdraws
            other.passed -= call.withdraws
        if call.fresh is None:
            call.passed = {flow.name for flow in self.flows if flow.fresh and flow.tool == tool}
            withdrawn = self._withdrawn.union(*(other.withdraws for other in self._reading))
            call.fresh = {flow.name for flow in self.flows if tool in flow.sources} - withdrawn
        if call.fresh or call.withdraws or call.passed:
            self._reading.append(call)
        return call

    def landed(self, call: Call) -> None:
        """Read that ``call`` is out no more."""
        self._reading = [other for other in self._reading if other is not call]

    def arrived(self) -> int:
        """Return the stamp a call held in order arrives with: the preempting calls made so far."""
        return self._preempted

    def superseded(self, tool: str, arrived: int) -> Refusal | None:
        """Return why a call that waited in order is not made, or None where it is made.

        A preempting call, as a robot's stop, is the later word on every call sent before it, as
        a robot's action server cancels every goal accepted at or before a cancel's stamp. A
        policy reads calls in the order they act, never the order they were sent in, so the
        rule is the gate's: a call that may act and arrived before a preempting call that was
        made while it waited, for its turn or for a person's answer, is refused, naming that call;
        a read-only call is made.
        """
        if arrived == self._preempted:
            return None
        contract = self.contracts.get(tool)
        if contract is not None and "readOnlyHint" in contract.hints:
            return None
        said = (
            f"{tool} was sent before {self.told([self._preempter])}, which was made while it "
            "waited: send it again if it is still wanted"
        )
        return _refusal(said, "preempts")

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

    def watching(self, tool: str | None = None) -> list[Monitor]:
        """Return the monitor of each policy reading ``tool``, or of each, a principal's its own."""
        return self.watched(tool)[0]

    def watched(self, tool: str | None) -> tuple[list[Monitor], object]:
        """Return `watching`'s monitors, and the principal whose own they hold, or None.

        Every step of a principal's instance is one of a monitor returned here, so what `stopped`
        reads is who called since. A policy of ``scope`` ``"principal"`` is a parametric property
        whose parameter is the principal the call's token names: each principal's calls are one
        instance's trace (Roşu and Chen 2012, Def. 12), so a yes one principal relays admits no
        call of another's. A shared policy reads every client's calls as one trace.
        """
        read = range(len(self.monitors)) if tool is None else self.readers(tool)
        principal = mine = None
        found: list[Monitor] = []
        for at in read:
            monitor = self.monitors[at]
            if monitor.policy.scope == "principal":
                if mine is None:
                    principal = _principal()
                    mine = self.instances.setdefault(principal, {})
                    self._moved.setdefault(principal)
                own = mine.get(at)
                if own is None:
                    own = mine[at] = _monitor(monitor.policy, monitor.clock)
                    if monitor.policy.reports:
                        # No call steps the gate's own: it holds what the host reported.
                        own.restore(monitor.snapshot())
                        own.fallen = monitor.fallen
                        own.violations.extend(monitor.violations)
                monitor = own
            found.append(monitor)
        return found, principal

    def everyone(self) -> list[Monitor]:
        """Return every monitor stepped: each shared policy's, and every principal's instance."""
        self._moved = dict.fromkeys(self.instances)
        shared = [m for m in self.monitors if m.policy.scope != "principal"]
        return shared + [m for mine in self.instances.values() for m in mine.values()]

    def reported(self, event: str, now: float) -> None:
        """Step every principal's instances on an ``event`` reported ``now``, any call out raced."""
        self.overlap()
        self._moved = dict.fromkeys(self.instances)
        for mine in self.instances.values():
            for monitor in mine.values():
                _orders.reported(monitor, event, now)

    def moves(self, call: Call) -> None:
        """Read the principal of ``call`` as moved: a call of theirs steps an instance again.

        One that waits for a person's answer steps none: its instances hold the states they did.
        """
        if call.principal in self.instances:
            self._moved.setdefault(call.principal)

    def aged(self) -> None:
        """Read the two principals read longest ago as moved, where a lapse may have moved them.

        A yes that lapsed leaves its principal as a new one is, and no call of theirs may come to
        tell. A call adds one principal at most, so reading two keeps as many as hold a state.
        """
        for principal in list(islice(self.instances, 2)):
            self.instances[principal] = self.instances.pop(principal)
            self._moved.setdefault(principal)

    def rest(self, principal: object) -> None:
        """Read ``principal`` as moved no more, and drop each instance a new one would be.

        No other is dropped: a customer who read a record and waited is still one who read it. An
        instance a lapse may take to a bad state moves there with no call, so it is read at each.
        None is read so while one call alone is out, whose instances no race marks yet, and the
        last to call is read again at the next call: most calls follow one of the same principal's.
        """
        mine = self.instances[principal]
        of = self.monitors
        for at in [at for at, monitor in mine.items() if monitor.unmoved(of[at])]:
            del mine[at]
        if not mine:
            del self.instances[principal]
        if not any(m.policy.due(m.held()) & m.policy.bad for m in mine.values()):
            del self._moved[principal]

    def resting(self) -> bool:
        """Return whether every later call is answered as by a gate just built for its principal.

        No request it forwarded is open and no call of it may act yet, no rule holds a value, and
        each policy holds what one that read no call does. A call in progress is its caller's to
        count.
        """
        self.expire()
        if self._asked or self._lost or any(self._provenance.stores.values()):
            return False
        if self._shown is not None and not self._shown.resting():
            return False
        of = self.monitors
        return all(
            monitor.unmoved(of[at])
            for mine in self.instances.values()
            for at, monitor in mine.items()
        )

    def stopped(self, tool: str) -> Refusal | None:
        """Return the bad state a result took a policy to, which refuses a call to ``tool``.

        A result reaches a bad state after its call was made, so no call follows it but one to
        a tool of ``after_violation``, which no policy reads. Every principal's calls reach the
        one server, so a bad state any principal's instance holds stops each of them, that of
        one yet to call among them. A preempting call is sent whatever is held: a robot's stop ends
        what a policy forbids.
        """
        if tool in self.preempts:
            return None
        if self._lapsing:
            self.aged()
        read = self.monitors
        if self.scoped:
            read = [*self._common]
            read += [m for principal in self._moved for m in self.instances[principal].values()]
        for monitor in read:
            if (bad := monitor.broke()) is not None:
                said = f"{monitor.policy.name} holds {bad}: no call is made after it"
                return _refusal(said, f"policy {monitor.policy.name}", bad)
        if self.scoped and self._alone is None:
            for principal in list(self._moved)[:-1]:
                self.rest(principal)
        return None

    def before(
        self, tool: str, arguments: dict[str, Any], *, resumed: Call | None = None
    ) -> Refusal | None:
        """Return why a call may not be made, or None.

        A round answering what the call ``resumed`` asked is held to the contract and the flow
        rules, and to each policy where the call, not having acted, acts in it: another call may
        have been made since. A refusal leaves the request to be answered again, but one a
        preempting call superseded, which ends the call as an error does.
        """
        contract = self.contracts.get(tool)
        if contract is None:
            return _refusal(UNLISTED.format(tool=tool), "tools")
        if self._asked:
            self.expire()
        refused = self.stopped(tool)
        if refused is None and resumed is not None:
            refused = self.overruled(resumed)
        if refused is not None:
            return refused
        where = None
        if not contract.accepts.is_valid(arguments):
            where = contract.refused(arguments)
        elif not FINITE.is_valid(arguments):
            where = f"{unwritable(arguments, contract.names())}a number its server reads as null"
        if where is not None:
            return _refusal(f"{tool} refuses its arguments ({where})", "input schema", where)
        passed = frozenset() if resumed is None else resumed.passed
        refused = self.flowing(tool, arguments, passed)
        return refused or self.admitted(contract, arguments, resumed)

    def admitted(
        self, contract: Contract, arguments: dict[str, Any], resumed: Call | None
    ) -> Refusal | None:
        """Step each policy on a call the contract and the flow rules admit, as `before` reads."""
        tool, call = contract.name, resumed
        if call is None:
            monitors, principal = self.watched(tool)
            call = Call(
                tool,
                arguments,
                contract.hints,
                monitors,
                arrived=self._preempted,
                place=self._sent + 1,
                principal=principal,
            )
            if self.settles:
                call.told(self.settles)
        if self._timed and tool in self.preempts:
            timed = [monitor for monitor in self.watching() if monitor.policy.lapses]
            for monitor in timed:
                monitor.elapse(monitor.now())
            call.fallen = {monitor.policy.name: monitor.fallen for monitor in timed}
        refused = self.stepped(call, resumed=resumed is not None) if call.monitors else None
        if refused is None:
            self._admitted = call
            if resumed is not None:
                del self._asked[call.number]
                self.landed(call)
                call.gone = math.inf
        return refused

    def overruled(self, call: Call) -> Refusal | None:
        """Return why the round answering what ``call`` asked is not made, or None.

        One whose request is answered or past its time ended (`expire`). One a preempting call was
        made since would be made past the later word (`superseded`), so it ends here, as one that
        answered with an error does, acted or not.
        """
        if call.number not in self._asked:
            return _refusal(ANSWERED.format(tool=call.tool), _ASKED)
        if call.tool in self.preempts:
            return None
        superseded = self.superseded(call.tool, call.arrived)
        if superseded is not None:
            self.dropped(call)
        return superseded

    def stepped(self, call: Call, *, resumed: bool) -> Refusal | None:
        """Step each policy reading ``call`` on it; return why it is refused, or None.

        A refused call is never made, so no policy steps on it: the session goes on as before. One
        sent while another is out is read in every order the two may act in, and refused where it
        reaches a bad state in one, since no answer yet says which it was. A preempting call is
        never refused: what it reaches is held.
        """
        if self._alone is None and not self._out and not self._late:
            before = [(monitor, monitor.snapshot(call.arguments)) for monitor in call.monitors]
            for monitor in call.monitors:
                broken = monitor.observe(call.tool, call.arguments, call.hints)
                if broken and call.tool not in self.preempts:
                    for kept, snapshot in before:
                        kept.undo(call.arguments, snapshot)
                    return self.refusal(monitor, call)
            self._alone = call
            return None
        self.moves(call)
        self.overlap()
        ordered = call.tool not in self.preempts
        backs = []
        for monitor in call.monitors:
            broken, back = (
                _orders.resumed(monitor, call)
                if resumed
                else _orders.sent(monitor, call, ordered=ordered)
            )
            backs.append(back)
            if broken and ordered:
                for restore in reversed(backs):
                    restore()
                return self.refusal(monitor, call)
        self._out[call] = None
        return None

    def refusal(self, monitor: Monitor, call: Call) -> Refusal:
        """Return why ``monitor`` refuses ``call``, once it holds the states before it again.

        The calls that move the policy on from there are named, so an agent reads what admits the
        call and not the state alone, and so is each call the policy reads that may act yet. Where
        each way on is by a tool the caller is not offered, it is told that and no name (`told`).
        """
        ways, hidden = monitor.ways_out(call.tool, call.hints, call.arguments), self.hidden()
        if ways and hidden:
            offered = monitor.ways_out(call.tool, call.hints, call.arguments, unnamed=hidden)
            ways = offered or ["a call to a tool you are not offered leads on"]
        lost = self.unsettled(lost for lost in self._lost.values() if monitor in lost.monitors)
        said = "; ".join([monitor.violations[-1], *ways, *lost])
        return _refusal(said, f"policy {monitor.policy.name}")

    def overlap(self) -> None:
        """Hold the one call out as one of several: another is sent, or it is answered no more."""
        if self._alone is not None:
            _orders.overlapped(self._alone)
            self._out[self._alone] = None
            self._alone = None

    def flowing(
        self, tool: str, arguments: dict[str, Any], passed: AbstractSet[str] = frozenset()
    ) -> Refusal | None:
        """Return the flow rule a call breaks, or None; ``passed`` is `Call.passed`."""
        for flow in self.flows:
            if flow.tool != tool or flow.argument not in arguments:
                continue
            value = arguments[flow.argument]
            if flow.endorsed is not None and flow.endorsed.is_valid(value):
                continue
            # A value equal to one a source returned is taken as that source's, and any other
            # as from elsewhere: the rule holds the first, or with ``only`` the second.
            if flow.only:
                refused = self.returned_for(flow, arguments, value, passed=flow.name in passed)
                if refused is not None:
                    return _refusal(refused, f"flow {flow.name}")
            elif sources := self._provenance.sources(flow, value, _principal()):
                named = self.told(sources)
                said = f"flow {flow.name}: {flow.sink} holds a value read from {named}"
                return _refusal(flow.refused(said), f"flow {flow.name}")
        return None

    def ending(self, tool: str, arguments: Mapping[str, Any], call: Call | None) -> Call:
        """Return the call an outcome is of: ``call``, else the last one to ``tool`` still out."""
        if call is not None:
            return call
        if self._alone is not None and self._alone.tool == tool:
            return self._alone
        contract = self.contracts[tool]
        made = Call(tool, arguments, contract.hints, self.watching(tool))
        return next((other for other in reversed(self._out) if other.tool == tool), made)

    def ends(self, call: Call, how: str, value: Any = None) -> list[Monitor]:
        """Step each policy on how ``call`` ended; return those it leads to a bad state in.

        ``how`` is ``result``, with its ``value``; ``error``; or ``unread``, an outcome no check
        read.
        """
        tool, arguments, hints, bad = call.tool, call.arguments, call.hints, []
        self.moves(call)
        # A fault while a policy reads the outcome leaves the call out, its outcome unread.
        if call in self._out:
            bad = [m for m in call.monitors if _orders.ended(m, call, how, value)]
            del self._out[call]
        elif how == "result":
            bad = [m for m in call.monitors if m.returned(tool, arguments, value, hints)]
        elif how == "unread":
            bad = [m for m in call.monitors if m.unread(tool, arguments, hints)]
        else:
            for monitor in call.monitors:
                monitor.errored()
        if call is self._alone:
            self._alone = None
        self.landed(call)
        if self._shown is not None:
            self._shown.ends(call, *([value] if how == "result" else []))
        return bad

    def stepped_on(self, call: Call, value: Any) -> Refusal | None:
        """Step each policy on a call's result; return the bad state it leads to, or None.

        A state that lapsed into a bad one while a call was out refuses its result, but one of
        ``after_violation``, a stop being answered whatever is held. Where calls overlapped, a bad
        state only an order the gate did not see reaches refuses no result: it is held while a
        call of theirs is out, and each ordered call refused by it (`Gate.stopped`).
        """
        self.settled(call)
        bad = self.ends(call, "result", value)
        if not bad and self._timed and call.tool not in self.after_violation:
            bad = [
                m
                for m in self.watching()
                if m.policy.lapses
                and (m.elapse(m.now()) or m.fallen > call.fallen.get(m.policy.name, 0))
            ]
        return _refusal(bad[0].violations[-1], f"policy {bad[0].policy.name}") if bad else None

    def settled(self, by: Call) -> None:
        """End each lost call ``by`` settles, its answer a result, and the work of each handed over.

        ``by`` ended it as it acted, so it acts no more, and a value read since is fresh again.
        """
        if not by.settles:
            return
        handed = [call for call in self._asked.values() if by.settling(call.left())]
        over = {key for key, call in self._lost.items() if by.settling(call.left())}
        if not handed and not over:
            return
        for monitor in self.everyone():
            _orders.settled(monitor, by)
        for call in handed:
            call.handed, call.gone = False, math.inf
            self.landed(call)
        self._lost = {key: call for key, call in self._lost.items() if key not in over}
        self._withdrawn = frozenset().union(*(call.withdraws for call in self._lost.values()))
        self._late = any(call.monitors for call in self._lost.values())

    def errored(self, tool: str, call: Call | None = None) -> None:
        """Hold each policy in the states before the call too: it answered with an error."""
        self.ends(self.ending(tool, {}, call), "error")

    def unread(self, tool: str, arguments: Mapping[str, Any], call: Call | None = None) -> None:
        """Hold each policy in every state the call may have reached: its outcome is not read.

        The call was answered and has ended: its result was refused, or no result answered it.
        Every later call is refused where any such state reaches a bad one, and none is made once
        one is bad.
        """
        self.ends(self.ending(tool, arguments, call), "unread")

    def lost(self, call: Call) -> None:
        """Hold the call as one that may act at any later time: no answer to it will come.

        A call that timed out, was canceled or whose connection closed may still be running, and
        a server may leave a canceled one so (MCP 2026-07-28, cancellation), as may one its server
        answered with a state alone and no round followed (`waits`). It ends where a call to a tool
        of ``settles`` made since is answered (`settled`).
        """
        call.gone = min(call.gone, self._sent)
        self._lost[call.left()[:2]] = call
        if self._shown is not None:
            self._shown.ends(call)
        self._withdrawn |= call.withdraws
        self.moves(call)
        self.landed(call)
        self.overlap()
        if call in self._out:
            del self._out[call]
            self._late = True
            for monitor in call.monitors:
                _orders.lost(monitor, call)

    def outside(
        self, contract: Contract, value: Any, arguments: Mapping[str, Any]
    ) -> Refusal | None:
        """Return why ``value`` is no result ``contract`` lets a tool return, or None."""
        tool = contract.name
        if contract.returns is not None and not contract.returns.is_valid(value):
            if contract.declared is not None and contract.declared.is_valid(value):
                said = f"{tool} returned a key its output schema does not declare, read closed"
                return _refusal(said, "output schema")
            where = contract.refused(value, result=True)
            said = f"{tool} returned a value outside its contract ({where})"
            return _refusal(said, "output schema", where)
        if not FINITE.is_valid(value):
            where = f"{unwritable(value, contract.names())}a number read as null"
            said = f"{tool} returned a value its client reads as another ({where})"
            return _refusal(said, "output schema", where)
        if contract.echoes and (other := contract.about_another(value, arguments)) is not None:
            return _refusal(other, "echoes")
        if contract.mints and (again := contract.returned_again(value, self.minted)) is not None:
            return _refusal(again, "mints")
        return None

    def after(
        self,
        tool: str,
        value: Any,
        arguments: Mapping[str, Any] | None = None,
        call: Call | None = None,
        content: Iterable[Any] = (),
    ) -> Refusal | None:
        """Return why a result may not be passed on, or None; hold what the flow rules read of it.

        Each policy steps on the result with the call's ``arguments``. A result refused is not
        read: each policy then holds every state a result of the call may reach (`unread`). A
        fresh rule keeps no value its source returned while a call that withdraws it was out
        (`Gate.made`). ``content`` is the blocks the agent reads beside ``value``. A value a tool
        returns again at a field it mints is refused: every proof over the library reads the two
        as two values. So is one about another call than this, where the library says which field
        repeats an argument (`Contract.about_another`), and a read a postcondition says would
        show another value (`Shown`).
        """
        contract, call = self.contracts[tool], self.ending(tool, arguments or {}, call)
        refused = self.outside(contract, value, call.arguments)
        if (
            refused is None
            and self._shown is not None
            and (other := self._shown.refuses(call, value)) is not None
        ):
            refused = _refusal(other[1], other[0].removeprefix("the "))
        if refused is not None:
            self.ends(call, "unread")
            return refused
        refused = self.stepped_on(call, value)
        if refused is not None:
            return refused
        if self.flows:
            principal = _principal()
            self._provenance.hold(
                tool,
                lambda: (value, *read_out(content)),
                arguments or {},
                principal,
                lambda flow: not flow.fresh or call.fresh is None or flow.name in call.fresh,
                call.beside,
            )
            if self._provenance.keyed:
                self.reread(tool, arguments or {}, principal)
        return None

    def reread(self, tool: str, arguments: Mapping[str, Any], principal: object) -> None:
        """Tell each call out of an answer to ``tool``, for the rules with a ``key`` it is read by.

        A reading still out may be older than the answer or newer, and a value a call sent in its
        first round is the latest no more.
        """
        for other in (*self._reading, *self._asked.values()):
            for flow in self._provenance.rereads(tool, arguments, other.tool, other.arguments):
                if flow.scope != "principal" or other.caller == principal:
                    other.beside.add(flow.name)
                    other.passed.discard(flow.name)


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
    warnings.warn(printable(message), stacklevel=2)
    return tool


class _Ended(NamedTuple):
    """What a call is answered with, how it ended, and what refused it (`Record`)."""

    answer: types.CallToolResult | types.InputRequiredResult | MCPError
    outcome: Outcome
    refused: Refusal | None = None


#: What refuses a question its server may not ask, or an answer to none, as `Refusal` names it.
_ASKED = "forwardsElicitation"


def _refused(reason: Refusal, outcome: Literal["refused", "withheld"] = "refused") -> _Ended:
    text = types.TextContent(text=f"refused: {reason}")
    return _Ended(types.CallToolResult(content=[text], is_error=True), outcome, reason)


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
) -> Refusal | tuple[str | None, Call] | None:
    """Return the upstream's state a call's answers resume and the call, or why they are refused.

    A call carrying answers resumes a request the proxy forwarded for its tool, and its answers
    are held to the schemas the request asked under. Its state is the one `Gate.forwarded`
    minted: the request-state boundary verified the client's echo before the call reached here
    and refused one it did not seal, for another call or another principal, or past its expiry.
    It is good for one round: a second, the client's own or one it sent again, is a second call
    no policy was stepped on. The boundary reads the principal of the token, so one the server
    names (`ProxyRules`) is held here: whom the request was asked of alone answers it. A call
    carrying none resumes nothing, and None is returned.
    """
    if params.request_state is None and params.input_responses is None:
        return None
    if params.request_state is None:
        return _refusal(f"{params.name} answers no request the proxy forwarded", _ASKED)
    minted = json.loads(params.request_state)
    call = gate.question(minted["call"])
    if call is None or call.caller != _principal():
        return _refusal(ANSWERED.format(tool=params.name), _ASKED)
    refused = gate.answers(params.name, params.input_responses, minted["asked"])
    return _refusal(refused, _ASKED) if refused is not None else (minted["state"], call)


class _WithdrawnError(Exception):
    """A later round of a call its checks no longer admit, for the reason it holds."""

    def __init__(self, refused: Refusal) -> None:
        self.refused = refused


class _Caller(NamedTuple):
    """The agent's side of one call: the modes of elicitation its client declares, and its patience.

    ``heard`` is told the call's progress, and its rounds may take ``longest`` seconds in all.
    """

    modes: frozenset[str]
    heard: Heard | None = None
    longest: float | None = None


#: How an admitted call is made: by the gate, its request, the call, the state it resumes and whom
#: it is made for.
_Makes: TypeAlias = Callable[
    [Gate, types.CallToolRequestParams, Call, str | None, _Caller],
    Awaitable[types.CallToolResult | types.InputRequiredResult],
]


async def _made(
    upstream: Client,
    gate: Gate,
    params: types.CallToolRequestParams,
    call: Call,
    state: str | None,
    caller: _Caller,
) -> types.CallToolResult | types.InputRequiredResult:
    """Make a checked call through ``upstream``, each of its rounds held to the gate as the first.

    One a round is refused raises `_WithdrawnError`: a stop made since, or a policy's state lapsed
    while the server worked, holds for the next round as for any call. A call to a tool the
    library forwards questions of declares the modes it forwards among those the agent's client
    declares, so a server that asks no client it may not learns so before it acts.
    """
    arguments = dict(params.arguments or {})
    asking = gate.forwards_elicitation.get(params.name)
    declared = DECLARED.set(DECLARED.get() if asking is None else asking.modes & caller.modes)
    rounds = Rounds(
        upstream,
        params.name,
        arguments,
        params.input_responses,
        state,
        longest=caller.longest,
        heard=caller.heard,
    )
    try:
        while (result := await rounds.send()) is None:
            gate.waits(call, handed=rounds.waited > 0)
            await rounds.pause()
            refused = gate.before(params.name, arguments, resumed=call)
            if refused is not None:
                raise _WithdrawnError(refused)
            gate.made(params.name)
        return result
    finally:
        DECLARED.reset(declared)


async def _within(
    context: ServerRequestContext[Any, Any],
    call_next: Callable[[Any, types.CallToolRequestParams], Awaitable[types.Result]],
    gate: Gate,
    params: types.CallToolRequestParams,
    call: Call,
    state: str | None,
    caller: _Caller,
) -> types.CallToolResult | types.InputRequiredResult:
    """Make a checked call by the rest of its server's own chain, resuming the server's ``state``.

    Its client's own declaration reaches the tool, and each round is the client's to send. A tool
    that raises ran here and has ended, whatever a client of its own met, and the SDK answers it by
    `INTERNAL_ERROR`: so is it answered here, its outcome unread, and logged (`_raised`). A result
    of a kind an extension defines is none the gate reads either. The value an `MCPServer` encloses
    for a client of an earlier revision is read as the tool returned it (`_disclosed`).
    """
    del call, caller
    if state != params.request_state:
        params = params.model_copy(update={"request_state": state})
    try:
        result = await call_next(context, params)
    except Exception as error:
        if isinstance(error, MCPError) and answers(error):
            raise
        _raised(params.name, error)
        raise MCPError(types.INTERNAL_ERROR, _UNREAD) from error
    if isinstance(result, types.InputRequiredResult):
        return result
    if not isinstance(result, types.CallToolResult):
        raise MCPError(types.INTERNAL_ERROR, _UNREAD)
    if context.protocol_version in MODERN_PROTOCOL_VERSIONS:
        return result
    return _disclosed(result, gate.contracts[params.name])


def _raised(what: str, error: Exception) -> None:
    """Log that ``what`` raised ``error``: its class as an error, its text and traceback at `DEBUG`.

    An exception quotes what it met, as a database's does a row, and a server's journal is read by
    others than the one who may read the row.
    """
    kind = type(error)
    place = "" if kind.__module__ == "builtins" else f"{kind.__module__}."
    _LOG.error("%s raised %s%s", what, place, kind.__qualname__)
    _LOG.debug("%s raised", what, exc_info=error)


#: Half of a surrogate pair, which no UTF-8 writes.
_HALF = re.compile("[\ud800-\udfff]")


def _json(value: object) -> str:
    """Return the JSON of ``value``, each letter as itself, as the SDK's servers write it."""
    return _HALF.sub(lambda half: f"\\u{ord(half[0]):04x}", json.dumps(value, ensure_ascii=False))


def _read(
    gate: Gate,
    call: Call,
    result: types.CallToolResult | types.InputRequiredResult,
    modes: frozenset[str],
) -> _Ended:
    """Return what the agent is answered with, the upstream's answer to ``call`` checked.

    ``modes`` are those of the elicitation the agent's client declares (`Gate.forwarded`).
    """
    if isinstance(result, types.InputRequiredResult):
        answer = gate.forwarded(call, result, modes)
        if isinstance(answer, types.InputRequiredResult):
            return _Ended(answer, "asked")
        return _Ended(answer, "withheld", _refusal(call.tool, _ASKED))
    if result.is_error:
        gate.ends(call, "error")
        return _Ended(gate.erred(call.tool, result), "error")
    value = answered_value(result, gate.contracts[call.tool])
    if value is UNSTRUCTURED:
        gate.ends(call, "unread")
        said = f"{call.tool} returned no structured content, which its schema declares"
        return _refused(_refusal(said, "output schema"), "withheld")
    beside = gate.beside(call.tool, result)
    refused = gate.after(call.tool, value, call.arguments, call, beside)
    if refused is not None:
        return _refused(refused, "withheld")
    return _Ended(gate.answered(call.tool, result, value), "answered")


async def _checked(
    gate: Gate, makes: _Makes, params: types.CallToolRequestParams, caller: _Caller
) -> _Ended:
    """Check a call, make it as ``makes`` does and check its result: the gate's answer.

    An error is one the server raises, a mode of elicitation a request needs and the agent's
    client does not declare (`_undeclared`).
    A fault of the gate itself gives no verdict, and blocks (Xiao 2026, Def. 3): one before the
    call is sent makes none, and one while its result is read leaves an outcome unread, the call's
    whole image held (Bertoli et al. 2006, Def. 3.4). One between two rounds ends the call as an
    error does: no request of it is out.
    """
    arguments = dict(params.arguments or {})
    resumed = _answered_input(gate, params)
    if isinstance(resumed, Refusal):
        return _refused(resumed)
    state, waiting = (None, None) if resumed is None else resumed
    refused = gate.before(params.name, arguments, resumed=waiting)
    if refused is not None:
        return _refused(refused)
    call, answered = gate.made(params.name), False
    try:
        result = await makes(gate, params, call, state, caller)
        answered = True
        return _read(gate, call, result, caller.modes)
    except _WithdrawnError as withdrawn:
        gate.dropped(call)
        return _refused(withdrawn.refused)
    except BaseException as error:
        # Once the call is sent, every way it ends but a result read is an outcome unread, the
        # gate's own fault reading one among them: the call may have acted and returned anything,
        # so the gate holds every state it may have reached before anything else reads it. One no
        # answer came for may act yet, unless its server was handed none. A cancel, an exit or a
        # group of them reaches the server's task as itself, after the gate holds them.
        if answered or answered_by_server(error, params.name):
            gate.ends(call, "unread")
        elif not gate.dropped(call):
            if never_sent(error) and not call.handed:
                gate.ends(call, "error")
            else:
                gate.lost(call)
        if not isinstance(error, Exception):
            raise
        lacked = _required(error)
        if lacked - caller.modes and lacked <= gate.asking(params.name).modes:
            answer = _undeclared(params.name, lacked - caller.modes)
            return _Ended(answer, "withheld", _refusal(params.name, _ASKED))
        return _unanswered(call, error)


def _unanswered(call: Call, error: Exception) -> _Ended:
    """Return the answer to ``call``, which ended with ``error`` instead of a result read.

    Its message is the server's, the client's or one a value is written in, text no contract
    bounds, so the answer names the tool and what kind of end it was: a protocol error by its
    code, its time over among them, a call not done in the rounds the client makes, one not sent,
    or not again where a round of it was, a result the client refused, or one not read.
    """
    tool = call.tool
    if never_sent(error):
        why = "its server was not reached, took no token the proxy holds, or forgot the session"
        text = types.TextContent(
            text=f"{tool} was not sent{' again' if call.number else ''}: {why}"
        )
        outcome = "unanswered" if call.handed else "unsent"
        return _Ended(types.CallToolResult(content=[text], is_error=True), outcome)
    if isinstance(error, RuntimeError) and refused_by_client(error, tool):
        # The client's text holds the value, so the refusal names the tool alone.
        said = f"{tool} returned a value outside its contract, refused by the client"
        return _refused(_refusal(said, "output schema"), "withheld")
    if isinstance(error, MCPError):
        said = f"error {error.error.code}"
    elif isinstance(error, InputRequiredRoundsExceededError):
        said = "it was not done in as many rounds as the client makes"
    else:
        said = "its result was not read"
    text = types.TextContent(text=f"{tool} did not answer: {said}")
    outcome = "error" if answered_by_server(error, tool) else "unanswered"
    return _Ended(types.CallToolResult(content=[text], is_error=True), outcome)


def _monitor(policy: Policy, clock: Callable[[], float]) -> Monitor:
    """Return a gate's monitor of ``policy``, which keeps the last violation alone.

    A gate reads no other, and an agent that is refused again and again is what a gate is for.
    """
    return Monitor(policy, clock=clock, violations=deque(maxlen=1))


def _gate(
    contracts: Mapping[str, Contract],
    *,
    policies: Sequence[Policy] = (),
    flows: Sequence[Flow] = (),
    after_violation: Iterable[str] = (),
    preempts: Iterable[str] = (),
    settles: Mapping[str, Iterable[str] | Mapping[str, Iterable[str]]] | None = None,
    non_text_blocks: Iterable[str] | Mapping[str, Iterable[str]] = (),
    error_texts: Mapping[str, object] | None = None,
    forwards_elicitation: Mapping[str, Mapping[str, object]] | None = None,
    postconditions: Sequence[Postcondition] = (),
    clock: Callable[[], float] = LAPSE_CLOCK,
    asker: str = ASKER,
) -> Gate:
    """Return the gate of one proxy, held to `ProxyRules`; a rule it lacks is a `TypeError`.

    So is a rule of another form, read as a library's file is: a letter of a string is no tool.
    """
    return Gate(
        contracts,
        [_monitor(policy, clock) for policy in policies],
        flows,
        after_violation=tool_names(after_violation, "after_violation"),
        preempts=tool_names(preempts, "preempts"),
        settles=settled_tools({} if settles is None else settles, "settles"),
        postconditions=tuple(postconditions),
        clock=clock,
        asker=asker,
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


#: The outcomes the agent reads what it asked for in: its result, or a person asked for it.
_PASSED = frozenset({"answered", "asked"})


@dataclass(slots=True, eq=False, repr=False)
class _Held:
    """A gate, the order its calls are held in, and how many calls it is answering."""

    gate: Gate
    order: asyncio.Lock = field(default_factory=asyncio.Lock)
    calls: int = 0


class _Callers:
    """Whom a proxy answers: who makes each call, what each is offered, and whose gate holds it.

    One gate reads every caller's calls. Where the server treats each principal ``apart``, each has
    a gate of its own over the same rules: a rule of ``scope`` ``"principal"`` reads one slice of
    the calls, those of its principal (Roşu and Chen 2012, Def. 11), so no gate reads less than it
    would of them all, and no caller waits for another's call, is stopped by one, or has a value
    withdrawn by one. What a tool minted is read across them, as one server mints for every caller.
    """

    def __init__(
        self,
        contracts: Mapping[str, Contract],
        *,
        principal: Callable[[ServerRequestContext[Any, Any]], Hashable | None] | None = None,
        apart: bool = False,
        offers: Callable[[Hashable | None], Collection[str]] | None = None,
        record: Callable[[Record], None] | None = None,
        events: Events | None = None,
        **rules: Any,
    ) -> None:
        """Read `ProxyRules`; a rule over every caller's calls is refused ``apart``, by its name."""
        gate = _gate(contracts, **rules)
        if events is not None:
            events.proxies.append(self)
        else:
            _warn_unreported(monitor.policy for monitor in gate.monitors)
        read = (*(monitor.policy for monitor in gate.monitors), *gate.flows)
        if apart and (shared := [rule.name for rule in read if rule.scope != "principal"]):
            message = (
                f"apart holds each principal by a gate of its own, and {shared[0]!r} reads the "
                'calls of every one: name its "scope": "principal", or leave apart out'
            )
            raise ValueError(message)
        self.names, self.apart, self.offers, self.record = principal, apart, offers, record
        self.held = _Held(gate)
        #: Each principal's gate, the one read longest ago first.
        self.own: dict[object, _Held] = {}

    def reported(self, event: str) -> None:
        """Step the policies on an ``event`` the host reports, for each principal and each to come.

        A call out may act before it or after. Each gate of a principal is over the same monitors,
        which no call of a policy of ``scope`` ``"principal"`` steps, so each is stepped once. All
        are at one time: an instance left where one yet to call is may be dropped (`Gate.rest`).
        """
        now = self.held.gate.clock()
        for held in (self.held, *self.own.values()):
            held.gate.reported(event, now)
        for monitor in self.held.gate.monitors:
            _orders.reported(monitor, event, now)

    def unnamed(self, context: ServerRequestContext[Any, Any]) -> str | None:
        """Read who makes the request; return why nobody is named, where what it may do turns on it.

        `UNNAMED` says so of a call.
        """
        _CALLER.set(_BY_TOKEN if self.names is None else _named(self.names, context))
        if self.apart or self.offers is not None or self.held.gate.scoped:
            return _unnamed(over_http=context.request is not None)
        return None

    def offered(self) -> frozenset[str] | None:
        """Return the tools the caller read last is offered, None for each the proxy holds."""
        return None if self.offers is None else tool_names(self.offers(_principal()), "offers")

    def refuses(self, context: ServerRequestContext[Any, Any], tool: str) -> Refusal | None:
        """Read who calls ``tool``; return why the call is made for no one like them, or None."""
        if (caller := self.unnamed(context)) is not None:
            return _refusal(UNNAMED.format(tool=tool, caller=caller), "principal")
        offered = self.offered()
        _OFFERED.set(offered)
        if offered is None or tool in offered:
            return None
        return _refusal(UNLISTED.format(tool=tool), "offers")

    def listing(
        self, context: ServerRequestContext[Any, Any], tools: Sequence[types.Tool]
    ) -> list[types.Tool]:
        """Return those of ``tools`` the caller is offered: none, where ``offers`` meets nobody.

        A listing "MAY vary by the authorization presented on the request" (MCP 2026-07-28, Tools,
        Capabilities), and the SDK writes each as one its caller's cache alone may keep. A client of
        an earlier revision is listed a tool whose output schema declares no object as it reads one
        (`_enclosed`).
        """
        if self.offers is not None and self.unnamed(context) is not None:
            return []
        offered = self.offered()
        listed = [tool for tool in tools if offered is None or tool.name in offered]
        if context.protocol_version in MODERN_PROTOCOL_VERSIONS:
            return listed
        return [
            tool.model_copy(update={"output_schema": _enclosed(tool.output_schema)})
            if _unrooted(tool.output_schema)
            else tool
            for tool in listed
        ]

    @contextmanager
    def holding(self) -> Generator[_Held]:
        """Yield the gate of the caller read last, counted as answering a call until it is left."""
        held = self.held
        if self.apart:
            whose = _principal()
            known = self.own.pop(whose, None)
            held = self.own[whose] = known or _Held(replace(held.gate, instances={}))
        held.calls += 1
        try:
            self.rest()
            yield held
        finally:
            held.calls -= 1

    async def answered(
        self,
        context: ServerRequestContext[Any, Any],
        params: types.CallToolRequestParams,
        makes: _Makes,
        longest: float | None = None,
    ) -> types.CallToolResult | types.InputRequiredResult:
        """Return the answer to a call, made as ``makes`` does where its caller's gate admits it.

        Raises `MCPError` where the call asks a person in a mode its client does not declare.
        """
        sent = False

        async def making(*call: Any) -> types.CallToolResult | types.InputRequiredResult:
            nonlocal sent
            sent = True
            return await makes(*call)

        try:
            refused = self.refuses(context, params.name)
            if refused is not None:
                ended = _refused(refused)
            else:
                # A report reaches a client that asked for the call's progress, and no other.
                caller = _Caller(_askable(context), context.session.report_progress, longest)
                with self.holding() as held:
                    ended = await self.checked(held, making, params, caller)
        except BaseException:
            # A cancel ends a call with no answer, which one sent may act past, and one that waited
            # its turn, or that a fault of the gate or of a rule ended, was never made.
            self.tells(params.name, "unanswered" if sent else "unsent")
            raise
        self.tells(params.name, ended.outcome, ended.refused)
        if isinstance(ended.answer, MCPError):
            raise ended.answer
        if context.protocol_version in MODERN_PROTOCOL_VERSIONS:
            return ended.answer
        return _as_an_object(ended.answer, self.held.gate.contracts.get(params.name))

    def tells(self, tool: str, outcome: Outcome, refused: Refusal | None = None) -> None:
        """Tell ``record`` how the call of the caller read last ended, or the log where it is none.

        A record that raises undoes nothing: the call has acted or been refused.
        """
        if self.record is None and outcome in _PASSED:
            return
        known = tool if tool in self.held.gate.contracts else None
        why = (None, None) if refused is None else (refused.rule, refused.where)
        told = Record(_principal(), known, outcome, *why)
        if self.record is None:
            _LOG.warning("%s", told.line)
            return
        try:
            self.record(told)
        except Exception as error:  # noqa: BLE001 - the call has acted or been refused
            _raised("record", error)

    @staticmethod
    async def checked(
        held: _Held, makes: _Makes, params: types.CallToolRequestParams, caller: _Caller
    ) -> _Ended:
        """Check a call by ``held``, in its order where a rule reads the call (`Gate.ordered`)."""
        gate = held.gate
        # A preempting call, as a robot's stop, is sent at once, past the order: it acts while a
        # call held in order is in flight, and the gate reads it in either order (`Gate.stepped`).
        if params.name in gate.preempts or not gate.ordered(params.name):
            return await _checked(gate, makes, params, caller)
        arrived = gate.arrived()
        async with held.order:
            superseded = gate.superseded(params.name, arrived)
            if superseded is not None:
                return _refused(superseded)
            return await _checked(gate, makes, params, caller)

    def rest(self) -> None:
        """Drop each of the two gates read longest ago that answers no call and holds nothing.

        One a principal's next call would find as a new one is need not be kept: a yes that lapsed
        or a question past its time leaves one so with no call of theirs to tell. A call adds one
        gate at most, so reading two keeps no more than hold something, whoever else called.
        """
        for whose in list(islice(self.own, 2)):
            held = self.own.pop(whose)
            if held.calls or not held.gate.resting():
                self.own[whose] = held


def _warn_unreported(policies: Iterable[Policy]) -> None:
    """Warn of each policy reading an event no host reports, as under the command line's proxy."""
    for policy in policies:
        for step in policy.reports:
            message = (
                f"policy {policy.name!r} reads the event {step.event!r}, and nothing reports it: "
                "give the proxy `events=Events()` and report it there"
            )
            warnings.warn(message, stacklevel=4)


def _boundary() -> RequestStateBoundary:
    """Return the middleware that seals the state of a forwarded request, as `proxy` says.

    It names no audience: its key is its own, so no other service reads or writes what it seals.
    """
    security = RequestStateSecurity.ephemeral(ttl=SEALED_SECONDS)
    return RequestStateBoundary(security, default_audience=None)


def proxy(
    upstream: Client,
    listing: Sequence[types.Tool],
    contracts: Mapping[str, Contract],
    *,
    max_timeout_seconds: float | None = None,
    instructions: str | None = None,
    digest: str | None = None,
    **rules: Unpack[ProxyRules],
) -> Server[Any]:
    """Return an MCP server answering ``listing`` through ``upstream``, every call checked.

    It serves tools alone: the upstream's resources, prompts and instructions reach no client, and
    ``instructions`` are what it says of itself in their place. Its version is this package's, and
    ``digest`` past it, as `valgebra_planning.library.digest` reads a library's rules, so a client
    tells two proxies of other rules apart, and one started before its rules were changed.

    A call a policy reads holds the gate from its check to its result: an action's effect and
    its response travel apart, and a response may arrive after a later call is sent (Mansoor et
    al. 2026, §4.1), so of two calls out at once no answer says which acted first. Each policy
    reads such calls in the order they act. A call no policy reads waits on none. A call holds
    the gate while the upstream holds it, so ``upstream`` is a client with a read timeout, as
    `valgebra_planning.servers.connect` takes one. With ``max_timeout_seconds``, each report of
    progress the server makes begins that time again, up to so many seconds in all, which bound
    the rounds of a call answered with its state alone in place of the upstream's
    ``input_required_max_rounds``, and a person's time to answer is not counted; a client that
    asks for a call's progress is told its numbers. A call that timed out may act yet, so each
    policy holds it as one that acts at any later time (`Gate.lost`).

    Once a result takes a policy to a bad state every later call is refused but one to a tool of
    ``after_violation``, as a robot's stop; `Gate` refuses such a tool a policy reads. A call to
    a tool of ``preempts`` or ``after_violation`` is sent at once, past that order, and no
    policy refuses it. A policy reading one holds every order it may take beside each call out,
    a bad state of any of them until those calls are answered; one the order the gate saw does
    not reach is then dropped, and the log of ``valgebra_planning.proxy`` warns that the rule
    may have been broken. A call that may act and waited in that order while a preempting call
    was made is refused, not made: it was sent before the stop that is the later word
    (`Gate.superseded`). A result's text is the checked value alone, and a block that is not
    text is kept only for a tool of ``non_text_blocks`` (`Gate.answered`). An error's text is
    passed on where it lies in the JSON Schema ``error_texts`` gives its tool, and is otherwise
    a fixed text naming the tool (`Gate.erred`). A call to a tool of ``forwards_elicitation``
    that the upstream answers by asking a person, a form or a URL, is answered with that
    request, and the answers that resume it are held to what was asked (`Gate.forwarded`). Such
    a call is out until it is resumed, once, within ``SEALED_SECONDS``: each policy holds it as
    acted or not, and reads the round that resumes it beside the calls made since. A server asks
    only a client that declares it can be asked, so ``upstream`` is then a client that writes
    what each call declares (`valgebra_planning.servers.declaring`), as ``connect(server,
    forwards_elicitation=True)`` returns, or one that answers a request itself; a ValueError
    says it is neither. A client must not change a request's state, and a server protects its
    integrity (MCP 2026-07-28, the multi round-trip pattern), so the server carries the mcp
    SDK's request-state boundary: a state leaves sealed under a key the process alone holds,
    bound to the call's tool and arguments, to the principal the token names, its client, issuer
    and subject, and to an expiry of ``SEALED_SECONDS``, and an echo it did not seal so is
    answered with a protocol error before any check reads it.

    Where a policy or a flow rule holds each principal apart, a call that names none is refused:
    one over HTTP the server names nobody for, by ``principal`` or by the token the mcp SDK read,
    and one whose token names a client and no subject (`_unnamed`). A call over stdio names
    nobody, and its one client is one principal. With ``apart`` or ``offers`` such a call is
    refused too, and listed no tool. A tool ``offers`` leaves out is refused as one the proxy
    lacks. ``apart`` gives each principal a gate of its own (`_Callers`), and is refused beside a
    rule of ``scope`` ``"shared"``, which reads the calls of all of them.
    """
    callers, makes = _Callers(contracts, **rules), partial(_made, upstream)
    gate = callers.held.gate
    if gate.forwards_elicitation and not (
        upstream.elicitation_callback or declaring in (upstream.middleware or ())
    ):
        message = (
            "forwards_elicitation needs an upstream client that declares it: "
            "servers.connect(server, forwards_elicitation=True), or a Client whose middleware "
            "holds servers.declaring"
        )
        raise ValueError(message)
    if gate.preempts and upstream.validate_tool_results:
        message = (
            "a preempting call waits while the upstream client checks a result by itself: build it "
            "with validate_tool_results=False, as servers.connect does, since the proxy checks each"
        )
        warnings.warn(message, stacklevel=2)

    async def listed(
        context: ServerRequestContext[Any, Any], _: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=callers.listing(context, listing))

    async def called(
        context: ServerRequestContext[Any, Any], params: types.CallToolRequestParams
    ) -> types.CallToolResult | types.InputRequiredResult:
        return await callers.answered(context, params, makes, max_timeout_seconds)

    server = Server(
        "valgebra-planning proxy",
        version="+".join([version("valgebra-planning"), *([] if digest is None else [digest])]),
        instructions=instructions,
        on_list_tools=listed,
        on_call_tool=called,
    )
    server.middleware.append(_boundary())
    return server


class GateMiddleware(MethodMiddleware):
    """The checks of `proxy` inside a server of the mcp SDK, with no proxy in front of it.

    Among a server's middleware, by ``MCPServer(middleware=[...])`` or ``server.middleware``, it
    holds each call to ``contracts``, a library's by tool, and to ``rules``, as `proxy` takes them
    (`ProxyRules`), by the same gate: a refused call reaches no tool, and no result outside its
    contract the agent. Transport, tokens and sessions are the server's own. The last of the
    middleware stands nearest the tools, so one after this sees the admitted calls alone.

    The server lists each tool ``contracts`` holds as the library reads it (`_as_held`) and no
    other, and a call to another is refused, so no tool the library leaves out passes its policies
    by. Where the server's own listing parts from the library's, the log of
    ``valgebra_planning.proxy`` names each way once, as the server is listed
    (`valgebra_planning.meaning.drifts`), the server's schemas read with ``assert_format`` and
    ``closed_results`` as the library's were. A tool whose library schemas hold a number the SDK
    writes as null is left out with a `UserWarning`, as `read_proxy` leaves it out.

    A tool that asks a person by its result is named in ``forwards_elicitation``, which holds its
    question and the answers; one that asks through its session asks past the gate, which reads
    calls and their results. No rule reads the server's resources and prompts either. The SDK marks
    the class this one extends provisional.
    """

    def __init__(
        self,
        contracts: Mapping[str, Contract],
        *,
        assert_format: bool = False,
        closed_results: bool = False,
        **rules: Unpack[ProxyRules],
    ) -> None:
        """Hold a server's calls to ``contracts`` and ``rules``, each read as `proxy` reads it."""
        self._contracts = _written(contracts)
        self._callers = _Callers(self._contracts, asker="", **rules)
        self._boundary = _boundary()
        self._reads = partial(
            read_contract, assert_format=assert_format, closed_results=closed_results
        )
        #: Each tool as the server listed it last, and as it is listed here, None where it is not.
        self._listed: dict[str, tuple[types.Tool, types.Tool | None]] = {}
        self._said: set[str] = set()

    async def __call__(self, ctx: ServerRequestContext[Any], call_next: CallNext) -> HandlerResult:
        """Answer a request, the state it carries or is answered with sealed (`proxy`)."""
        return await self._boundary(ctx, partial(super().__call__, call_next=call_next))

    async def on_call_tool(
        self,
        ctx: ServerRequestContext[Any],
        params: types.CallToolRequestParams,
        call_next: MethodHandler[types.CallToolRequestParams, types.Result],
    ) -> types.Result:
        """Answer a call, made where the gate admits it."""
        return await self._callers.answered(ctx, params, partial(_within, ctx, call_next))

    async def on_list_tools(
        self,
        ctx: ServerRequestContext[Any],
        params: types.PaginatedRequestParams,
        call_next: MethodHandler[types.PaginatedRequestParams, types.ListToolsResult],
    ) -> types.ListToolsResult:
        """List the tools held that the caller is offered, as the library reads them."""
        result = await call_next(ctx, params)
        served = result.tools
        if ctx.protocol_version not in MODERN_PROTOCOL_VERSIONS:
            served = [_opened(tool, self._contracts.get(tool.name)) for tool in served]
        held = [mine for tool in served if (mine := self._held(tool)) is not None]
        if params.cursor is None and result.next_cursor is None:
            names = {tool.name for tool in served}
            left = {name: mine for name, mine in self._contracts.items() if name not in names}
            self._names(left, {})
        listed = {"tools": self._callers.listing(ctx, held)}
        # A listing that turns on who reads it is that caller's alone, whatever the server says.
        alone = {} if self._callers.offers is None else {"cache_scope": "private"}
        return result.model_copy(update=listed | alone)

    def _held(self, tool: types.Tool) -> types.Tool | None:
        """Return ``tool`` as the library reads it, or None for one it lacks.

        It is read again where the server lists it otherwise than it did.
        """
        listed, held = self._listed.get(tool.name, (None, None))
        if listed == tool:
            return held
        mine = {name: self._contracts[name] for name in (tool.name,) if name in self._contracts}
        try:
            theirs = self._reads(tool.model_dump(by_alias=True, exclude_none=True))
        except Unsupported as error:
            kept = "read from the library alone" if mine else "left out"
            self._says(printable(f"{tool.name} is {kept}: {error}"))
        else:
            self._names(mine, {tool.name: theirs})
        held = _as_held(mine[tool.name]) if mine else None
        self._listed[tool.name] = tool, held
        return held

    def _names(self, mine: Mapping[str, Contract], served: Mapping[str, Contract]) -> None:
        """Name each way the server's listing parts from the library's."""
        for drift in drifts(mine, served):
            self._says(drift.line)

    def _says(self, text: str) -> None:
        """Write ``text`` to the log, once."""
        if text not in self._said:
            self._said.add(text)
            _LOG.warning(text)


async def read_proxy(
    upstream: Client,
    *,
    assert_format: bool = False,
    closed_results: bool = False,
    spell_out: bool = False,
    library: Mapping[str, Contract] | None = None,
    max_timeout_seconds: float | None = None,
    instructions: str | None = None,
    digest: str | None = None,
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
    as one to no tool the proxy holds. ``max_timeout_seconds``, ``instructions``, ``digest`` and the
    ``rules`` are `proxy`'s (`ProxyRules`). A server that gives instructions where none are given
    here is named in a `UserWarning`: its text may change at any opening, so none of it is passed
    on.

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
    if upstream.instructions and instructions is None:
        warnings.warn(_UNTOLD, stacklevel=2)
    published = await read_listing(upstream)
    contracts = await read_server(
        upstream,
        assert_format=assert_format,
        closed_results=closed_results,
        listing=published,
    )
    if library is not None:
        for drift in drifts(library, contracts):
            warnings.warn(drift.line, stacklevel=2)
        contracts = _written({name: library[name] for name in contracts if name in library})
        published = [_as_held(contracts[tool.name]) for tool in published if tool.name in contracts]
    held = [tool for tool in published if tool.name in contracts]
    listing = [_listed(tool, assert_format=assert_format) for tool in held] if spell_out else held
    return proxy(
        upstream,
        listing,
        contracts,
        max_timeout_seconds=max_timeout_seconds,
        instructions=instructions,
        digest=digest,
        **rules,
    )


def _written(library: Mapping[str, Contract]) -> dict[str, Contract]:
    """Return the tools of ``library`` whose schemas the SDK writes as they are.

    Any other is named in a `UserWarning` to the caller of this one's caller (`_unwritten`).
    """
    unwritten = {name: _unwritten(contract) for name, contract in library.items()}
    for name, where in unwritten.items():
        if where is not None:
            warnings.warn(f"{name} is left out: {where}", stacklevel=3)
    return {name: library[name] for name, where in unwritten.items() if where is None}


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


def _unrooted(schema: object) -> TypeGuard[dict[str, Any]]:
    """Return whether ``schema`` is an output schema whose root does not say results are objects.

    Each revision of MCP before 2026-07-28 has it state so (2025-11-25, Schema, `Tool`), and the
    SDK refuses to write a listing holding one that does not, or a result that is no object.
    """
    return isinstance(schema, dict) and schema.get("type") != "object"


def _enclosed(schema: dict[str, Any]) -> dict[str, Any]:
    """Return the output schema a client of an earlier revision reads for ``schema``: an object's.

    Its one property holds the result, as the SDK's own server encloses it. ``schema`` keeps an
    ``$id`` of its own there, so each of its references is read from its root and not the listed
    one's (JSON Schema 2020-12 Core, §8.2.1).
    """
    held = {"$id": "urn:valgebra-planning:result", **schema}
    return {"type": "object", "properties": {_RESULT: held}, "required": [_RESULT]}


def _as_an_object(
    answer: types.CallToolResult | types.InputRequiredResult, contract: Contract | None
) -> types.CallToolResult | types.InputRequiredResult:
    """Return ``answer`` as a client of an earlier revision reads it, its text as it was.

    Structured content is an object there: that of a tool listed enclosed is enclosed too
    (`_enclosed`), and any other that is none, an error's or that of a tool declaring no output
    schema, is left out.
    """
    if not isinstance(answer, types.CallToolResult):
        return answer
    if "structured_content" not in answer.model_fields_set:
        return answer
    value = answer.structured_content
    if contract is not None and _unrooted(contract.schemas[1]) and not answer.is_error:
        value = {_RESULT: value}
    elif not isinstance(value, dict):
        value = None
    return answer.model_copy(update={"structured_content": value})


def _encloses(schema: object, value: object) -> bool:
    """Return whether ``value`` is what an `MCPServer` encloses a result of ``schema`` in.

    It does so for a client of an earlier revision (`_enclosed`). A tool of another server whose
    schema declares that property itself returned the object as it is.
    """
    if not _unrooted(schema) or not isinstance(value, dict) or [*value] != [_RESULT]:
        return False
    return _RESULT not in schema.get("properties", {})


def _disclosed(answer: types.CallToolResult, contract: Contract) -> types.CallToolResult:
    """Return ``answer`` with its structured content as the tool returned it (`_encloses`)."""
    value = answer.structured_content
    if answer.is_error or not _encloses(contract.schemas[1], value):
        return answer
    return answer.model_copy(update={"structured_content": value[_RESULT]})


def _opened(tool: types.Tool, contract: Contract | None) -> types.Tool:
    """Return ``tool`` as an `MCPServer` lists it, its output schema as declared (`_encloses`).

    The SDK keeps at the root what describes the document, its definitions among it.
    """
    listed = tool.output_schema or {}
    if contract is None or not _encloses(contract.schemas[1], listed.get("properties")):
        return tool
    root = {name: held for name, held in listed.items() if name.startswith("$")}
    return tool.model_copy(update={"output_schema": root | listed["properties"][_RESULT]})


def _as_held(contract: Contract) -> types.Tool:
    """Return the entry a tool is listed by, as ``contract`` reads it: schemas, words, annotations.

    The annotations state each hint MCP declares as the gate reads it, a default the library
    leaves unset written out. Nothing else of the server's entry is listed, its icons and its
    ``_meta`` among it: each holds text or an address the server may change after a library was
    read.
    """
    inputs, outputs = contract.schemas
    hints = contract.hints
    annotations = types.ToolAnnotations(
        read_only_hint="readOnlyHint" in hints,
        destructive_hint="destructiveHint" in hints,
        idempotent_hint="idempotentHint" in hints,
        open_world_hint="openWorldHint" in hints,
    )
    return types.Tool.model_validate(
        {
            "name": contract.name,
            "title": contract.title or None,
            "description": contract.description or None,
            "input_schema": inputs,
            "output_schema": outputs,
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
    max_timeout_seconds: float | None = None,
    instructions: str | None = None,
    digest: str | None = None,
    **rules: Unpack[ProxyRules],
) -> None:
    """Serve the proxy over stdio in front of the server ``upstream`` is connected to.

    The proxy is `read_proxy`'s, its tools read with ``assert_format`` and ``closed_results``,
    listed spelled out with ``spell_out``, held to ``library``'s contracts where it is given, and
    to ``rules`` (`ProxyRules`), its calls timed by ``max_timeout_seconds`` and its ``instructions``
    and ``digest`` given as `proxy` gives them.
    """
    # Only a served proxy needs either.
    from mcp.server.stdio import stdio_server  # noqa: PLC0415

    from valgebra_planning._sessions import Lines  # noqa: PLC0415

    server = await read_proxy(
        upstream,
        assert_format=assert_format,
        closed_results=closed_results,
        spell_out=spell_out,
        library=library,
        max_timeout_seconds=max_timeout_seconds,
        instructions=instructions,
        digest=digest,
        **rules,
    )
    with Lines() as lines:
        stdin: Any = lines
        async with stdio_server(stdin=stdin) as (read, write):
            await server.run(read, write, server.create_initialization_options())
