"""A command's session with a server: opened in a bounded time, stopped by a signal, told in a line.

It imports asyncio and the mcp client, so the command line reads it where a server is asked alone.
"""

from __future__ import annotations

import asyncio
import os
import queue
import signal
import sys
import threading
from collections.abc import AsyncGenerator, Callable, Coroutine, Iterator
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from typing import Any, Self, TypeVar
from urllib.parse import urlsplit

import httpx2
from mcp import Client, MCPError

from valgebra_planning import servers
from valgebra_planning.servers import _unauthorized

_T = TypeVar("_T")

#: The exit statuses of a session Ctrl-C stopped and of one SIGTERM did, as a shell reads each:
#: 128 and the signal's number, 2 and 15.
INTERRUPTED, TERMINATED = 130, 143
#: The most of a server's own words a line holds.
_MOST = 300
#: How a session says that its server is not there, refuses it, or serves what cannot be held.
_NAMED = (MCPError, httpx2.HTTPError, OSError, ValueError)


def _leaves(error: BaseException) -> Iterator[BaseException]:
    """Yield each error a group holds, or ``error`` itself."""
    if isinstance(error, BaseExceptionGroup):
        for one in error.exceptions:
            yield from _leaves(one)
    else:
        yield error


def _line(error: BaseException) -> str:
    """Return ``error`` in one line: a server writes its message, line breaks and escapes too."""
    said = "".join(one if one.isprintable() else " " for one in str(error)[:_MOST])
    return " ".join(said.split()) or type(error).__name__


def _name(server: str) -> str:
    """Return a server by its address or its command alone: what follows either may be a secret."""
    if server.startswith(("http://", "https://")):
        where = urlsplit(server)
        return f"{where.scheme}://{where.netloc.rpartition('@')[2]}{where.path}"
    return (server.split() or ["''"])[0]


def ended(server: str, session: Coroutine[Any, Any, _T]) -> _T:
    """Return what a session with ``server`` ends with.

    Raises `ConnectionError`, its text one line, where every error the session ends with is one a
    line names. The mcp client raises those of its tasks in a group, and any other is a fault,
    raised as it is.
    """
    try:
        return asyncio.run(session)
    except Exception as error:
        leaves, named = [*_leaves(error)], (*_NAMED, *_unauthorized())
        if not all(isinstance(one, named) for one in leaves):
            raise
        msg = f"--server {_name(server)}: {_line(leaves[0])}"
        raise ConnectionError(msg) from error


@asynccontextmanager
async def opened(server: str, seconds: float | None, **how: Any) -> AsyncGenerator[Client]:
    """Open a client to ``server``, as `valgebra_planning.servers.connect` returns it.

    ``seconds`` bounds each answer, as the client reads it, and a server slower to start than to
    answer has `OPENING` to open.
    """
    limit = max(seconds or 0, servers.OPENING)
    async with AsyncExitStack() as held:
        connecting = servers.connect(server, read_timeout_seconds=seconds, **how)
        try:
            async with asyncio.timeout(limit) as clock:
                client = await held.enter_async_context(connecting)
        except TimeoutError as late:
            if not clock.expired():
                raise
            msg = f"it did not answer in {limit:g} seconds"
            raise TimeoutError(msg) from late
        yield client


async def stoppable(
    session: Callable[[Callable[[int], None]], Coroutine[Any, Any, _T]],
) -> tuple[_T | asyncio.CancelledError, int]:
    """Return what a session ended with, or the cancel that stopped it, and the exit status or 0.

    `asyncio.run` makes the first Ctrl-C a cancel of this task. SIGTERM ends a process with no
    word of what its robot holds, so while the session goes on the first is made a cancel too. A
    second of either ends the process as it would any other. ``session`` is handed what stops it
    with a status of its own.
    """
    # A coroutine runs in a task.
    task: Any = asyncio.current_task()
    loop = asyncio.get_running_loop()
    status = INTERRUPTED

    def stop(given: int) -> None:
        nonlocal status
        status = given
        task.cancel()

    def terminated(*_: object) -> None:
        signal.signal(signal.SIGTERM, before)
        loop.call_soon_threadsafe(stop, TERMINATED)

    # Ctrl-C while the session was made: it is raised here, before the first call.
    await asyncio.sleep(0)
    # Python takes a signal in the main thread alone, and sets a handler there alone.
    main = threading.current_thread() is threading.main_thread()
    before = signal.signal(signal.SIGTERM, terminated) if main else None
    try:
        return await session(stop), 0
    except asyncio.CancelledError as cancel:
        # What the caller awaits next, it awaits as before the cancel.
        task.uncancel()
        return cancel, status
    finally:
        if main:
            signal.signal(signal.SIGTERM, before)


class Lines:
    """The lines of standard input, each read as it is asked for, on a thread no exit waits for.

    A read ends with the next line and with nothing else. On the threads the mcp server reads
    with, which an exit joins, a proxy told to end stays up until its client's next line, a
    robot's stop perhaps, and answers none.
    """

    def __init__(self) -> None:
        try:
            # A file of its own: a thread the exit leaves in a read of `sys.stdin` holds its lock.
            self._input: Any = os.fdopen(sys.stdin.fileno(), "rb", closefd=False)
        except OSError:
            self._input = sys.stdin.buffer
        self._asked: queue.SimpleQueue[asyncio.Future[bytes] | None] = queue.SimpleQueue()

    def __enter__(self) -> Self:
        threading.Thread(target=self._read, daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        self._asked.put(None)

    def _read(self) -> None:
        """Answer each line asked for, one empty where the input ended, until none is."""
        while (asked := self._asked.get()) is not None:
            try:
                line = self._input.readline()
            except (OSError, ValueError):
                line = b""
            # The loop is closed where the session ended meanwhile.
            with suppress(RuntimeError):
                asked.get_loop().call_soon_threadsafe(_answered, asked, line)

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> str:
        asked = asyncio.get_running_loop().create_future()
        self._asked.put(asked)
        line = await asked
        if not line:
            raise StopAsyncIteration
        return line.decode(errors="replace")


def _answered(asked: asyncio.Future[bytes], line: bytes) -> None:
    """Hand a line to the one that asked for it, unless it was canceled since."""
    if not asked.done():
        asked.set_result(line)
