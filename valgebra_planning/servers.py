"""Tools read from a live MCP server, and a program run against it.

`read_server` pages through a server's ``tools/list`` and reads each tool into its contract, as
`valgebra_planning.contracts.read_contract` reads a listing on disk. `run_on_server` runs a
program with `valgebra_planning.run.run`, each call a ``tools/call`` through the client: the
result's ``structuredContent`` is the value a call returns, an ``isError`` result is a
`valgebra_planning.run.ToolError`, and a tool returning no structured content returns the text
of its content blocks. A result the mcp client refuses against the output schema the server
declares ends the run on the `result` check, naming the tool and never the value. A call the
server answers with a protocol error is a tool error too, and
so is one asking for input (MCP 2026-07-28's ``input_required``: a sampling, an elicitation, the
roots, or an interaction it waits on): the client gives none, so no value a program did not hold
reaches a call.

Requires the ``mcp`` extra. `run_on_server` drives `valgebra_planning.run.run`, which is
synchronous, on a worker thread, and sends each call to the client's event loop. Canceling the
task that awaits `run_on_server` cancels the call in flight and sends no call after it.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import shlex
import threading
import warnings
from collections import Counter
from collections.abc import Callable, Collection, Coroutine, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, TypeVar, Unpack

from mcp import Client, InputRequiredRoundsExceededError, MCPError, StdioServerParameters, types
from mcp.client import ClaimContext

from valgebra_planning._orders import Unfinished
from valgebra_planning._valgebra import Unsupported
from valgebra_planning.contracts import (
    FINITE,
    Contract,
    Task,
    read_contract,
    unwritable,
)
from valgebra_planning.program import Block
from valgebra_planning.run import (
    RefusedResultError,
    Run,
    RunRules,
    ToolError,
    UnansweredError,
    UnsentCallError,
    run,
)

if TYPE_CHECKING:
    from mcp.client import MCPMessage, SendNext

__all__ = [
    "DECLARED",
    "MAX_PAGES",
    "connect",
    "declaring",
    "read_listing",
    "read_server",
    "refused_by_client",
    "run_on_server",
]

_T = TypeVar("_T")

#: How many pages of a server's tool listing are read before the listing is refused.
MAX_PAGES = 100
#: The seconds before a round no question holds back, each wait twice the last up to the longest,
#: as the mcp client waits.
_FIRST_WAIT, _LONGEST_WAIT = 0.05, 0.25
#: The revision of MCP from which a server answers a call whose headers part from its listing by
#: a code of its own, having made none.
_NAMES_HEADERS = "2026-07-28"
#: How the mcp client refuses a result against the output schema the server declares, before it
#: hands the result back (``ClientSession.validate_tool_result``): its text holds the value, so
#: the refusal is read here and its text is never passed on.
_CLIENT_REFUSALS = ("Invalid structured content returned by tool ", "Invalid schema for tool ")

#: The modes of elicitation, ``form`` and ``url``, declared by the call this task is sending, as
#: `declaring` writes them; None where the client's own declaration stands.
DECLARED: ContextVar[frozenset[str] | None] = ContextVar("DECLARED", default=None)


async def declaring(message: MCPMessage[Any], call_next: SendNext) -> dict[str, Any]:
    """Send a call declaring the elicitation `DECLARED` holds: middleware of a mcp ``Client``.

    A request states what the client it is made for can be asked, and a server relies on nothing
    it leaves out (MCP 2026-07-28, Basic, the per-request protocol fields). The SDK writes one
    declaration on every request of a connection, and a proxy's connection carries the calls of
    clients that declare apart, so the declaration is the call's. A connection opened by the
    older handshake states its capabilities once and its calls none, so its calls pass unchanged.
    """
    modes, stated = DECLARED.get(), message.meta.get(types.CLIENT_CAPABILITIES_META_KEY)
    if modes is not None and stated is not None:
        kept = {name: held for name, held in stated.items() if name != "elicitation"}
        asked = {"elicitation": {mode: {} for mode in sorted(modes)}} if modes else {}
        message = message.with_meta({types.CLIENT_CAPABILITIES_META_KEY: {**kept, **asked}})
    return await call_next(message)


def connect(
    server: str,
    *,
    read_timeout_seconds: float | None = None,
    forwards_elicitation: bool = False,
) -> Client:
    """Return a client for a server: a URL is Streamable HTTP, anything else a stdio command.

    The command is split as a POSIX shell splits it (``shlex.split``), on Windows as well: a
    backslash escapes the character after it, so a Windows path is passed quoted, as
    ``shlex.quote`` quotes it, the way pre-commit quotes the interpreter in a hook's ``entry``.
    With ``read_timeout_seconds``, a request the server has not answered by then fails as a
    protocol error, so a call fails as a tool error; with none, a request waits for its answer.
    With ``forwards_elicitation``, a call declares what `DECLARED` holds as it is sent, as a
    proxy's call declares the modes its library forwards and the agent's client takes; with none,
    a server is told the client asks no person.
    """
    where: Any = server
    if not server.startswith(("http://", "https://")):
        command, *arguments = shlex.split(server)
        where = StdioServerParameters(command=command, args=arguments)
    layers = [declaring] if forwards_elicitation else None
    return Client(where, read_timeout_seconds=read_timeout_seconds, middleware=layers)


async def read_listing(client: Client) -> list[types.Tool]:
    """Return every tool the server lists, its pages read once, in order.

    A cursor is opaque, and a server answers each request alone (MCP 2026-07-28, the
    pagination and base protocol pages), so a cursor a listing repeats names a page already
    read, and the listing never ends: it is refused by name, as one past `MAX_PAGES` pages is.
    Raises `ValueError`.
    """
    tools: list[types.Tool] = []
    seen: set[str] = set()
    cursor: str | None = None
    for _ in range(MAX_PAGES):
        page = await client.list_tools(cursor=cursor)
        tools += page.tools
        cursor = page.next_cursor
        if cursor is None:
            return tools
        if cursor in seen:
            msg = f"the server's listing names the cursor {cursor!r} twice, so it never ends"
            raise ValueError(msg)
        seen.add(cursor)
    msg = f"the server's listing runs past {MAX_PAGES} pages"
    raise ValueError(msg)


async def read_server(
    client: Client,
    *,
    assert_format: bool = False,
    closed_results: bool = False,
    listing: Sequence[types.Tool] | None = None,
    refuses: Collection[str] = (),
    mints: Mapping[str, Collection[str]] = MappingProxyType({}),
    idempotency_keys: Mapping[str, str] = MappingProxyType({}),
) -> dict[str, Contract]:
    """Return the contract of every tool the server lists that valgebra reads, by name.

    The tools are `read_listing`'s, or ``listing`` where a caller has read it, so a proxy holds
    the contracts of the tools it lists. With ``assert_format``, ``format`` is read as an
    assertion, with ``closed_results`` each whole result is read closed, and each tool
    ``refuses`` names is read refusing some arguments its schemas admit and each ``mints`` names
    minting the fields given there, and each ``idempotency_keys`` names taking the argument given
    there as its key, as `read_contract` reads them. Each tool is read apart: one
    `read_contract` refuses as `Unsupported` is left out, with a `UserWarning` naming it and the
    reason, and the others are read. A name the listing gives two tools is left out the same way,
    both its tools unread: a call names a tool by its name alone, the tool's unique identifier (MCP
    2026-07-28, Tools), so which of the two contracts the server holds it to is not known. A program
    cannot call a tool it holds no contract of, and a proxy neither lists nor sends one, so leaving
    it out admits nothing. Raises `ValueError` where ``refuses``, ``mints`` or
    ``idempotency_keys`` names a tool the server does not list, and for a field or a key
    `read_contract` refuses.
    """
    tools = await read_listing(client) if listing is None else listing
    for key, names in (
        ("refuses", refuses),
        ("mints", mints),
        ("idempotency_keys", idempotency_keys),
    ):
        if unknown := sorted(set(names) - {tool.name for tool in tools}):
            message = f"{key} names no tool the server lists: {', '.join(map(repr, unknown))}"
            raise ValueError(message)
    listed = Counter(tool.name for tool in tools)
    for name in dict.fromkeys(tool.name for tool in tools if listed[tool.name] > 1):
        message = f"{name} is left out: the server lists {listed[name]} tools of that name"
        warnings.warn(message, stacklevel=2)
    contracts = {}
    for tool in tools:
        if listed[tool.name] > 1:
            continue
        try:
            contracts[tool.name] = read_contract(
                tool.model_dump(by_alias=True, exclude_none=True, mode="json"),
                assert_format=assert_format,
                closed_results=closed_results,
                refuses=tool.name in refuses,
                mints=mints.get(tool.name, ()),
                idempotency_key=idempotency_keys.get(tool.name),
            )
        except Unsupported as error:
            # The frame awaiting this coroutine is on the stack: the warning names that reader.
            warnings.warn(f"{tool.name} is left out: {error}", stacklevel=2)
    return contracts


def _value(result: Any) -> Any:
    """Return what a ``tools/call`` result answers: its structured content, else its text."""
    text = "".join(getattr(block, "text", "") for block in result.content)
    if result.is_error:
        raise ToolError(text)
    return text if result.structured_content is None else result.structured_content


def _carried(arguments: Mapping[str, Any], contract: Contract) -> None:
    """Raise `UnsentCallError` where ``arguments`` hold a number the SDK writes as null.

    It writes an infinity or NaN as null, so the server would read another call than the one
    the run held to its checks. The error names where, as the gate's refusal does.
    """
    if not FINITE.is_valid(arguments):
        message = f"{unwritable(arguments, contract.names())}a number its server reads as null"
        raise UnsentCallError(message)


class Rounds:
    """The rounds of one call through ``client``, the first carrying ``responses`` and ``state``.

    A server may answer a call by asking for input, or with its state alone, and the call goes on
    where its client sends it again (MCP 2026-07-28, the multi round-trip pattern). The mcp client
    sends each later round by itself; here the caller admits it, since a stop may have been made
    meanwhile, or a policy's state lapsed.
    """

    def __init__(
        self,
        client: Client,
        name: str,
        arguments: dict[str, Any],
        responses: types.InputResponses | None = None,
        state: str | None = None,
    ) -> None:
        self.client, self.name, self.arguments = client, name, arguments
        self.responses, self.state = responses, state
        #: How many rounds were answered with a state alone, and the wait before the next.
        self.waited, self.wait = 0, _FIRST_WAIT
        #: The server's refusal of the last round for its headers, stale with the listing.
        self.stale: MCPError | None = None

    async def send(self) -> types.CallToolResult | types.InputRequiredResult | None:
        """Make the next round; return the call's result, a request for input, or None.

        None says that the round ended and another may follow, past `pause`: the server answered
        with its state alone, or refused the headers. It is made as often as the client allows for
        the one, and once for the other, as the SDK's client makes them.
        """
        try:
            result = await self.client.session.call_tool(
                self.name,
                self.arguments,
                input_responses=self.responses,
                request_state=self.state,
                allow_input_required=True,
                allow_claimed=True,
            )
        except MCPError as error:
            named = error.code == types.HEADER_MISMATCH
            if self.stale or not named or self.client.protocol_version < _NAMES_HEADERS:
                raise
            self.stale = error
            return None
        self.stale = None
        if isinstance(result, types.CallToolResult):
            return result
        if not isinstance(result, types.InputRequiredResult):
            return await self.claimed(result)
        if result.input_requests:
            return result
        self.waited += 1
        if self.waited > self.client.input_required_max_rounds:
            raise InputRequiredRoundsExceededError(self.client.input_required_max_rounds)
        self.responses, self.state = None, result.request_state
        return None

    async def pause(self) -> None:
        """Wait before the next round, or read the listing anew where its headers were refused."""
        if self.stale is not None:
            await self.relisted(self.stale)
            return
        await asyncio.sleep(self.wait)
        self.wait = min(2 * self.wait, _LONGEST_WAIT)

    async def relisted(self, stale: MCPError) -> None:
        """Read the listing up to the page naming the tool; raise ``stale`` where it is not read."""
        cursor = None
        try:
            async with asyncio.timeout(self.client.read_timeout_seconds):
                for _ in range(MAX_PAGES):
                    page = await self.client.list_tools(cursor=cursor, cache_mode="refresh")
                    cursor = page.next_cursor
                    if cursor is None or any(tool.name == self.name for tool in page.tools):
                        return
        except (MCPError, TimeoutError, ValueError) as error:
            raise stale from error

    async def claimed(self, result: types.Result) -> types.CallToolResult:
        """Return what the extension of the client that claims ``result`` finishes it with."""
        claims = (claim for one in self.client.extensions or () for claim in one.claims())
        claim = next(claim for claim in claims if claim.model is type(result))
        context = ClaimContext(
            session=self.client.session, tool_name=self.name, read_timeout_seconds=None
        )
        final = await claim.resolve(result, context)
        if self.client.validate_tool_results and not final.is_error:
            await self.client.session.validate_tool_result(self.name, final)
        return final


def refused_by_client(error: RuntimeError, tool: str) -> bool:
    """Return whether ``error`` is the mcp client refusing ``tool``'s result against its schema."""
    text = str(error)
    missing = f"Tool {tool} has an output schema but did not return structured content"
    return text.startswith(_CLIENT_REFUSALS) or text == missing


def answered_by_server(error: BaseException, tool: str) -> bool:
    """Return whether ``error`` is how a server's answer to a call reached its caller.

    A protocol error is an answer but where the client raised it itself, no answer having come in
    time or the connection having closed; so is a result the client refused, and a state past the
    rounds it allows. A call answered has ended, and one with no answer may act yet.
    """
    if isinstance(error, MCPError):
        return error.code not in (types.REQUEST_TIMEOUT, types.CONNECTION_CLOSED)
    return isinstance(error, InputRequiredRoundsExceededError) or (
        isinstance(error, RuntimeError) and refused_by_client(error, tool)
    )


@dataclass
class _Caller:
    """The calls a run on another thread makes through ``client``, on its event loop ``loop``."""

    client: Client
    loop: asyncio.AbstractEventLoop
    #: The lock orders a call's send against the cancel: a call is sent before the cancel, and
    #: is the call in flight it cancels, or after it, and is never sent.
    guard: threading.Lock = field(default_factory=threading.Lock)
    canceled: bool = False
    flying: list[concurrent.futures.Future[Any]] = field(default_factory=list)

    def tool(self, name: str, contract: Contract) -> Callable[..., Any]:
        """Return the tool a run calls by ``name``: the first round of a call through the client."""

        def call(**arguments: Any) -> Any:
            _carried(arguments, contract)
            return self.next(Rounds(self.client, name, arguments))

        return call

    def next(self, rounds: Rounds) -> Any:
        """Make the next round of a call; return its value, or the round that may follow."""
        name = rounds.name
        try:
            result = self.made(rounds.send())
            if result is None:
                self.made(rounds.pause())
                return Unfinished(lambda: self.next(rounds))
        except (MCPError, InputRequiredRoundsExceededError) as error:
            # Fail the call, as an error block or a refusal reads it: a raise would end the
            # run with no record of which call broke and why. No result answered it, so it
            # may have acted and returned anything.
            message = f"{name} did not answer: {error}"
            raise UnansweredError(message, over=answered_by_server(error, name)) from error
        except RuntimeError as error:
            if not refused_by_client(error, name):
                raise
            # The client's text holds the value: it is dropped, chain and all.
            raise RefusedResultError(name) from None
        if isinstance(result, types.InputRequiredResult):
            message = f"{name} did not answer: it asked for input, which a run gives none of"
            raise UnansweredError(message, over=True)
        return _value(result)

    def made(self, asked: Coroutine[Any, Any, _T]) -> _T:
        """Return what ``asked`` of the client comes to, made on its loop, unless canceled."""
        with self.guard:
            if self.canceled:
                asked.close()
                raise asyncio.CancelledError
            sent = asyncio.run_coroutine_threadsafe(asked, self.loop)
            self.flying = [sent]
        try:
            return sent.result()
        except concurrent.futures.CancelledError:
            # The call in flight was canceled with the run: the run ends here.
            raise asyncio.CancelledError from None

    def cancel(self) -> None:
        """Cancel the call in flight and send none after it."""
        with self.guard:
            self.canceled = True
            for call in self.flying:
                call.cancel()


async def run_on_server(
    program: Block,
    contracts: Mapping[str, Contract],
    task: Task,
    inputs: Mapping[str, Any],
    client: Client,
    **rules: Unpack[RunRules],
) -> Run:
    """Run ``program`` against the server ``client`` is connected to, failing closed.

    The checks are `valgebra_planning.run.run`'s, ``postconditions`` and ``flows`` among
    them, a policy's lapses read by ``clock``, and an error's text is kept in `Run.error` inside
    the set ``error_texts`` gives. A server that answers a call with its state alone is sent the
    call again (MCP 2026-07-28, the multi round-trip pattern), each round once each policy admits
    it as it admitted the first. Canceling the task that awaits it cancels the call in flight and
    sends no call after it.
    """
    calls = _Caller(client, asyncio.get_running_loop())
    tools = {name: calls.tool(name, contract) for name, contract in contracts.items()}
    try:
        return await asyncio.to_thread(
            run,
            program,
            contracts,
            task,
            inputs,
            tools,
            **rules,
        )
    except asyncio.CancelledError:
        calls.cancel()
        raise
