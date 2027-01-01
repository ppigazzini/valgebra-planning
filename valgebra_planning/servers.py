"""Tools read from a live MCP server, and a program run against it.

`read_server` pages through a server's ``tools/list`` and reads each tool into its contract, as
`valgebra_planning.contracts.read_contract` reads a listing on disk. `run_on_server` runs a
program with `valgebra_planning.run.arun`, each call a ``tools/call`` through the client: the
result's ``structuredContent`` is the value a call returns, an ``isError`` result is a
`valgebra_planning.run.ToolError`, and a tool returning no structured content returns the text
of its content blocks. A result with no structured content where the tool declares an output schema
ends the run on the `result` check, naming the tool and never the value, as one a client refuses by
itself does, and one holding a number past the float range ends it on `finite`, as the proxy refuses
it. A call the server answers with a protocol error is a tool error too, and
so is one asking for input (MCP 2026-07-28's ``input_required``: a sampling, an elicitation, the
roots, or an interaction it waits on): the client gives none, so no value a program did not hold
reaches a call.

Requires the ``mcp`` extra. Canceling the task that awaits `run_on_server` cancels the call in
flight and sends no call after it, and the cancel names what the run leaves, as `arun`'s does.
"""

from __future__ import annotations

import asyncio
import math
import shlex
import sys
import warnings
from collections import Counter
from collections.abc import AsyncGenerator, Awaitable, Callable, Collection, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Self, TypeAlias, Unpack

import httpx2
from mcp import (
    Client,
    ConnectionClosedError,
    InputRequiredRoundsExceededError,
    MCPError,
    RequestTimeoutError,
    SessionNotFoundError,
    StdioServerParameters,
    types,
)
from mcp.client import ClaimContext
from mcp.client.stdio import stdio_client

from valgebra_planning._orders import Unfinished
from valgebra_planning._valgebra import Unsupported
from valgebra_planning.contracts import (
    FINITE,
    SENT,
    Contract,
    Task,
    read_contract,
    unsent,
    unwritable,
)
from valgebra_planning.program import Block, printable
from valgebra_planning.run import (
    RefusedResultError,
    Run,
    RunRules,
    ToolError,
    UnansweredError,
    UnsentCallError,
    arun,
)

if TYPE_CHECKING:
    from mcp.client import ClientMiddleware, MCPMessage, SendNext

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

#: How many pages of a server's tool listing are read before the listing is refused.
MAX_PAGES = 100
#: The seconds a server has to open, and to answer each page of its listing, where a caller names
#: none: no motion waits on either, as one may on a call.
OPENING = 60.0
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

#: What a tool that declares an output schema answers with no structured content: no JSON value.
UNSTRUCTURED = object()
#: Who is told how far a call has come: its progress, and the total where the server gives one.
Heard: TypeAlias = Callable[[float, float | None], Awaitable[None]]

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
    env: Mapping[str, str] | None = None,
    auth: httpx2.Auth | None = None,
    ended: Callable[[], None] | None = None,
) -> Client:
    """Return a client for a server: a URL is Streamable HTTP, anything else a stdio command.

    The command is split as a POSIX shell splits it (``shlex.split``), on Windows as well: a
    backslash escapes the character after it, so a Windows path is passed quoted, as
    ``shlex.quote`` quotes it, the way pre-commit quotes the interpreter in a hook's ``entry``.
    A command is started with the few variables the mcp client passes on, ``PATH`` and ``HOME``
    among them, and with ``env``: a server that finds its robot by a variable is given it there. A
    URL is asked with ``auth``, as mcp's ``BearerAuth(token)``, which sends no token in the clear
    past this host. Raises `ValueError` for ``env`` with a URL and ``auth`` with a command.

    With ``read_timeout_seconds``, a request the server has not answered by then fails as a
    protocol error, so a call fails as a tool error; with none, a request waits for its answer. A
    network error fails the calls it met and leaves the client open, so the next call, as a robot's
    stop, is sent over another connection; no call is sent again. The client holds no result to
    the server's schemas: a run and a proxy hold each to its contract, in time linear in its text,
    where the client's own check backtracks over a pattern the server wrote and keeps every other
    call waiting meanwhile.
    With ``forwards_elicitation``, a call declares what `DECLARED` holds as it is sent, as a
    proxy's call declares the modes its library forwards and the agent's client takes; with none,
    a server is told the client asks no person.
    ``ended`` is called where the connection is over for good and another client must be opened: the
    command's process closed its output, or the server at the URL has forgotten the session, as one
    of a protocol before 2026-07-28 does as it starts again.
    """
    remote = server.startswith(("http://", "https://"))
    if remote and env:
        msg = "env is for a server started by a command: a URL names one already running"
        raise ValueError(msg)
    if auth is not None and not remote:
        msg = "auth is for a server at a URL: one started by a command takes its secrets in env"
        raise ValueError(msg)
    where: Any = server
    if not remote:
        words = shlex.split(server)
        if not words:
            msg = "a server is a URL or a command, and this one is empty"
            raise ValueError(msg)
        where = StdioServerParameters(command=words[0], args=words[1:], env=dict(env or {}) or None)
        if ended is not None:
            where = _attached(where, ended)
    told: list[ClientMiddleware] = [declaring] if forwards_elicitation else []
    if remote and ended is not None:
        told.append(_forgotten(ended))
    return Client(
        where,
        read_timeout_seconds=read_timeout_seconds,
        middleware=told or None,
        validate_tool_results=False,
        keep_open_on_network_error=remote,
        auth=auth,
    )


def _forgotten(ended: Callable[[], None]) -> ClientMiddleware:
    """Return what tells ``ended`` that the server knows the client's session no more."""

    async def told(message: MCPMessage[Any], call_next: SendNext) -> dict[str, Any]:
        try:
            return await call_next(message)
        except SessionNotFoundError:
            ended()
            raise

    return told


@asynccontextmanager
async def _attached(
    command: StdioServerParameters, ended: Callable[[], None]
) -> AsyncGenerator[tuple[Any, Any]]:
    """Start ``command`` as the mcp client does, and tell ``ended`` where its output ends."""
    async with stdio_client(command) as (read, write):
        yield _Output(read, ended), write


class _Output:
    """What a server's process writes: ``read``, and ``ended`` told once it writes no more."""

    def __init__(self, read: Any, ended: Callable[[], None]) -> None:
        self._read, self._ended = read, ended

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self._read.aclose()

    def __aiter__(self) -> _Output:
        return self

    async def __anext__(self) -> Any:
        try:
            return await self._read.__anext__()
        except StopAsyncIteration:
            self._ended()
            raise


async def read_listing(client: Client) -> list[types.Tool]:
    """Return every tool the server lists, its pages read once, in order.

    A cursor is opaque, and a server answers each request alone (MCP 2026-07-28, the
    pagination and base protocol pages), so a cursor a listing repeats names a page already
    read, and the listing never ends: it is refused by name, as one past `MAX_PAGES` pages is.
    Raises `ValueError`, and `TimeoutError` for a page not answered in `OPENING` seconds where the
    client names no time of its own.
    """
    limit = None if client.read_timeout_seconds else OPENING
    tools: list[types.Tool] = []
    seen: set[str] = set()
    cursor: str | None = None
    for _ in range(MAX_PAGES):
        try:
            async with asyncio.timeout(limit) as clock:
                page = await client.list_tools(cursor=cursor)
        except TimeoutError as late:
            if not clock.expired():
                raise
            msg = f"the server's listing did not come in {limit:g} seconds"
            raise TimeoutError(msg) from late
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
    echoes: Mapping[str, Mapping[str, str]] = MappingProxyType({}),
) -> dict[str, Contract]:
    """Return the contract of every tool the server lists that valgebra reads, by name.

    The tools are `read_listing`'s, or ``listing`` where a caller has read it, so a proxy holds
    the contracts of the tools it lists. With ``assert_format``, ``format`` is read as an
    assertion, with ``closed_results`` each whole result is read closed, and each tool
    ``refuses`` names is read refusing some arguments its schemas admit and each ``mints`` names
    minting the fields given there, each ``idempotency_keys`` names taking the argument given there
    as its key, and each ``echoes`` names repeating the arguments given there, as `read_contract`
    reads them. Each tool is read apart: one
    `read_contract` refuses as `Unsupported` is left out, with a `UserWarning` naming it and the
    reason, and the others are read. A name the listing gives two tools is left out the same way,
    both its tools unread: a call names a tool by its name alone, the tool's unique identifier (MCP
    2026-07-28, Tools), so which of the two contracts the server holds it to is not known. A program
    cannot call a tool it holds no contract of, and a proxy neither lists nor sends one, so leaving
    it out admits nothing. Raises `ValueError` where ``refuses``, ``mints``,
    ``idempotency_keys`` or ``echoes`` names a tool the server does not list, and for a field or a
    key `read_contract` refuses.
    """
    tools = await read_listing(client) if listing is None else listing
    for key, names in (
        ("refuses", refuses),
        ("mints", mints),
        ("idempotency_keys", idempotency_keys),
        ("echoes", echoes),
    ):
        if unknown := sorted(set(names) - {tool.name for tool in tools}):
            message = f"{key} names no tool the server lists: {', '.join(map(repr, unknown))}"
            raise ValueError(message)
    listed = Counter(tool.name for tool in tools)
    for name in dict.fromkeys(tool.name for tool in tools if listed[tool.name] > 1):
        message = f"{name} is left out: the server lists {listed[name]} tools of that name"
        warnings.warn(printable(message), stacklevel=2)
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
                echoes=echoes.get(tool.name),
            )
        except Unsupported as error:
            # The frame awaiting this coroutine is on the stack: the warning names that reader.
            warnings.warn(printable(f"{tool.name} is left out: {error}"), stacklevel=2)
    return contracts


def answered_value(result: types.CallToolResult, contract: Contract) -> Any:
    """Return what a ``tools/call`` result answers: its structured content, else its text.

    A tool that declares an output schema answers with structured content (MCP 2026-07-28, Tools), a
    null among them, so one of its results holding none answers `UNSTRUCTURED`, no JSON value.
    """
    if result.structured_content is not None or "structured_content" in result.model_fields_set:
        return result.structured_content
    if contract.returns is not None:
        return UNSTRUCTURED
    return "".join(getattr(block, "text", "") for block in result.content)


def _carried(arguments: Mapping[str, Any], contract: Contract) -> None:
    """Raise `UnsentCallError` where ``arguments`` hold what no request carries as it is.

    The SDK writes an infinity or NaN as null, so the server would read another call than the
    one the run held to its checks. It fails to write a text holding a lone surrogate, and
    closes the connection, with the calls after this one unsent. The error names where, as the
    gate's refusal does.
    """
    if not SENT.is_valid(arguments):
        raise UnsentCallError(unsent(arguments, contract.names()))


def _now() -> float:
    """Return the time of the running loop, which its timeouts are read by."""
    return asyncio.get_running_loop().time()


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
        *,
        longest: float | None = None,
        heard: Heard | None = None,
    ) -> None:
        self.client, self.name, self.arguments = client, name, arguments
        self.responses, self.state = responses, state
        #: The seconds the rounds may take in all, None for no limit, and when they are over: the
        #: first begins them.
        self.longest = longest
        self.end: float | None = None
        #: Who is told of each report of progress, and the last number told.
        self.heard, self.told = heard, -math.inf
        #: How many rounds were answered with a state alone, and the wait before the next.
        self.waited, self.wait = 0, _FIRST_WAIT
        #: The server's refusal of the last round for its headers, stale with the listing.
        self.stale: MCPError | None = None

    async def send(self) -> types.CallToolResult | types.InputRequiredResult | None:
        """Make the next round; return the call's result, a request for input, or None.

        None says that the round ended and another may follow, past `pause`: the server answered
        with its state alone, or refused the headers. For the one it is made until ``longest``
        seconds have passed since the first, and with no such limit as often as the client allows;
        for the other once, as the SDK's client makes them. A person's answer begins other rounds,
        so no time a person takes is counted.
        """
        if self.end is None and self.longest is not None:
            self.end = _now() + self.longest
        try:
            result = await self.answer()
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
        if self.end is not None:
            if _now() + self.wait >= self.end:
                raise self.unfinished()
        elif self.waited > self.client.input_required_max_rounds:
            raise InputRequiredRoundsExceededError(self.client.input_required_max_rounds)
        self.responses, self.state = None, result.request_state
        return None

    async def answer(self) -> types.Result:
        """Make one request of the call, its time begun again by each report of progress.

        A report implies that the server works, and a time past which no report counts limits a
        server that misbehaves (MCP 2026-07-28, cancellation, Timeouts): the request fails where
        it is silent for as long as the client waits, or, reporting, past ``longest``.
        """
        end, silence = self.end, self.client.read_timeout_seconds
        if end is None:
            return await self.request(None)
        quiet = math.inf if silence is None else silence

        def renew() -> None:
            if not clock.expired():
                clock.reschedule(min(_now() + quiet, end))

        try:
            async with asyncio.timeout_at(min(_now() + quiet, end)) as clock:
                return await self.request(None if silence is None else renew)
        except TimeoutError:
            if clock.when() == end:
                raise self.unfinished() from None
            message = f"{self.name} neither answered nor reported progress for {silence} seconds"
            raise RequestTimeoutError(types.REQUEST_TIMEOUT, message) from None

    def unfinished(self) -> RequestTimeoutError:
        """Return the error of a call whose time in all is over: it may act yet."""
        message = f"{self.name} was not done in {self.longest:g} seconds"
        return RequestTimeoutError(types.REQUEST_TIMEOUT, message)

    async def request(self, renew: Callable[[], None] | None) -> types.Result:
        """Send the call, ``renew`` called and ``heard`` told at each report before its answer.

        Progress increases each time some is made (MCP 2026-07-28, `ProgressNotificationParams`),
        so a number no greater than the last is no report.
        """
        reached = -math.inf

        async def reported(progress: float, total: float | None, message: str | None) -> None:
            nonlocal reached
            # Text no contract bounds: who hears of the call is told the numbers alone.
            del message
            if not reached < progress < math.inf:
                return
            reached = progress
            if renew is not None:
                renew()
            if self.heard is not None and progress > self.told:
                self.told = progress
                await self.heard(progress, total if FINITE.is_valid(total) else None)

        try:
            return await self.client.session.call_tool(
                self.name,
                self.arguments,
                read_timeout_seconds=self.longest,
                progress_callback=None if renew is None and self.heard is None else reported,
                input_responses=self.responses,
                request_state=self.state,
                allow_input_required=True,
                allow_claimed=True,
            )
        finally:
            reached = math.inf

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


def answers(error: MCPError) -> bool:
    """Return whether a protocol error is a server's answer to a call.

    It is but where the client raised it itself, no answer having come in time or the connection
    having closed, or where it answers no call (`never_sent`).
    """
    unanswered = error.code in (types.REQUEST_TIMEOUT, types.CONNECTION_CLOSED)
    return not unanswered and not never_sent(error)


def answered_by_server(error: BaseException, tool: str) -> bool:
    """Return whether ``error`` is how a server's answer to a call reached its caller.

    A protocol error may be one (`answers`); so is a result the client refused. A call answered has
    ended, and one with no answer may act yet, as may one whose state alone came back as often as
    the client sends it.
    """
    if isinstance(error, MCPError):
        return answers(error)
    return isinstance(error, RuntimeError) and refused_by_client(error, tool)


def _unauthorized() -> tuple[type[Exception], ...]:
    """Return the class of the errors a client's authorization raises, where one can have.

    The module naming it loads 30 more, SQLite's among them, and a client asking for no token
    loads none of them: no error is of a class whose module nothing has loaded.
    """
    if "mcp.client.oauth" not in sys.modules:
        return ()
    from mcp.client.oauth import OAuthError  # noqa: PLC0415 - loaded already

    return (OAuthError,)


def never_sent(error: BaseException) -> bool:
    """Return whether ``error`` says that the server was handed no call: it cannot have acted.

    No connection was opened to it, the token the client holds is none it takes, or it knows the
    client's session no more, which it answers in place of the call (MCP 2025-11-25, transports,
    Session Management).
    """
    unopened = (httpx2.ConnectError, httpx2.ConnectTimeout, httpx2.PoolTimeout)
    return isinstance(error, (SessionNotFoundError, *_unauthorized())) or (
        isinstance(error, ConnectionClosedError) and isinstance(error.__cause__, unopened)
    )


def _tool(
    client: Client, name: str, contract: Contract, longest: float | None = None
) -> Callable[..., Any]:
    """Return the tool a run calls by ``name``: the first round of a call through ``client``."""

    async def call(**arguments: Any) -> Any:
        _carried(arguments, contract)
        return await _round(Rounds(client, name, arguments, longest=longest), contract)

    return call


async def _round(rounds: Rounds, contract: Contract) -> Any:
    """Make the next round of a call; return its value, or the round that may follow."""
    name = rounds.name
    try:
        result = await rounds.send()
        if result is None:
            await rounds.pause()
            return Unfinished(lambda: _round(rounds, contract))
    except (MCPError, InputRequiredRoundsExceededError, *_unauthorized()) as error:
        # Fail the call, as an error block or a refusal reads it: a raise would end the
        # run with no record of which call broke and why. No result answered it, so it
        # may have acted and returned anything, unless no round of it was sent.
        message, over = f"{name} did not answer: {error}", answered_by_server(error, name)
        sent = rounds.waited > 0 or not never_sent(error)
        raise UnansweredError(message, over=over, sent=sent) from error
    except RuntimeError as error:
        if not refused_by_client(error, name):
            raise
        # The client's text holds the value: it is dropped, chain and all.
        raise RefusedResultError(name) from None
    if isinstance(result, types.InputRequiredResult):
        message = f"{name} did not answer: it asked for input, which a run gives none of"
        raise UnansweredError(message, over=True)
    if result.is_error:
        raise ToolError("".join(getattr(block, "text", "") for block in result.content))
    value = answered_value(result, contract)
    if value is UNSTRUCTURED:
        raise RefusedResultError(name)
    if not FINITE.is_valid(value):
        raise RefusedResultError(name, number=unwritable(value, contract.names()))
    return value


async def run_on_server(
    program: Block,
    contracts: Mapping[str, Contract],
    task: Task,
    inputs: Mapping[str, Any],
    client: Client,
    *,
    max_timeout_seconds: float | None = None,
    **rules: Unpack[RunRules],
) -> Run:
    """Run ``program`` against the server ``client`` is connected to, failing closed.

    The checks are `valgebra_planning.run.arun`'s, ``postconditions`` and ``flows`` among
    them, a policy's lapses read by ``clock``, and an error's text is kept in `Run.error` inside
    the set ``error_texts`` gives. A server that answers a call with its state alone is sent the
    call again (MCP 2026-07-28, the multi round-trip pattern), each round once each policy admits
    it as it admitted the first. With ``max_timeout_seconds``, each report of progress begins the
    client's ``read_timeout_seconds`` again, up to that many seconds in all, so a long walk that
    reports is waited for and a silent server is not, and so many seconds bound the rounds of a
    call in place of the client's ``input_required_max_rounds``. Canceling the task that awaits it
    cancels the call in flight and sends no call after it, and the cancel raised is `arun`'s,
    naming what the run leaves.
    """
    tools = {
        name: _tool(client, name, contract, max_timeout_seconds)
        for name, contract in contracts.items()
    }
    return await arun(program, contracts, task, inputs, tools, **rules)
