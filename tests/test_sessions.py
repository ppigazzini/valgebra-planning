"""How a command's session with a server begins and ends: in a bounded time, and told in a line."""

from __future__ import annotations

import asyncio
import io
import json
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
from collections.abc import AsyncGenerator, Callable, Generator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import anyio
import httpx2
import pytest
from mcp import Client, MCPError, types
from mcp.server.lowlevel import Server
from test_connection import _listening

from valgebra_planning import _sessions, servers
from valgebra_planning.cli import main
from valgebra_planning.proxy import read_proxy, serve
from valgebra_planning.servers import connect, read_server

pytestmark = pytest.mark.usefixtures("_termination_is_taken")

PARCELS = str(Path(__file__).parents[1] / "examples" / "parcels")
ENTRY = "from valgebra_planning.cli import main; raise SystemExit(main())"
OVER = "the server ended, or forgot the session, and the proxy ends with it"


def _python(source: str, *arguments: str) -> str:
    """Return the command line that runs ``source``."""
    return shlex.join([sys.executable, "-c", source, *arguments])


def _robot(made: Path, *how: str) -> str:
    return shlex.join(
        [sys.executable, str(Path(__file__).parent / "leaving_server.py"), str(made), *how]
    )


def _asked(*calls: str) -> str:
    """Return the lines of a client that opens a session and calls each tool of ``calls``."""
    opening = {
        "protocolVersion": "2025-11-25",
        "capabilities": {},
        "clientInfo": {"name": "agent", "version": "1"},
    }
    sent: list[dict[str, Any]] = [
        {"id": 0, "method": "initialize", "params": opening},
        {"method": "notifications/initialized"},
        *(
            {"id": at, "method": "tools/call", "params": {"name": name, "arguments": {}}}
            for at, name in enumerate(calls, 1)
        ),
    ]
    return "".join(json.dumps({"jsonrpc": "2.0"} | one) + "\n" for one in sent)


def _held(made: Path, line: str) -> None:
    """Wait for the robot to say ``line``."""
    for _ in range(600):
        if made.exists() and line in made.read_text(encoding="utf-8").splitlines():
            return
        time.sleep(0.05)
    pytest.fail(f"the robot never said {line}")


@contextmanager
def _agent(sent: str, *, stays: bool = True) -> Generator[tuple[Any, io.BytesIO]]:
    """Put an agent that wrote ``sent`` behind the standard streams: its pipe, and its answers."""
    read, write = os.pipe()
    answered = io.BytesIO()
    out = io.TextIOWrapper(answered, encoding="utf-8")
    with (
        os.fdopen(read, encoding="utf-8") as stdin,
        os.fdopen(write, "w", buffering=1, encoding="utf-8") as pipe,
        pytest.MonkeyPatch.context() as patched,
    ):
        patched.setattr(sys, "stdin", stdin)
        patched.setattr(sys, "stdout", out)
        pipe.write(sent)
        if not stays:
            pipe.close()
        yield pipe, answered


@pytest.mark.skipif(sys.platform == "win32", reason="Windows sends a process no such signal")
@pytest.mark.parametrize(
    ("sent", "status", "says"),
    [(signal.SIGINT, 130, "interrupted"), (signal.SIGTERM, 143, "terminated")],
    ids=["ctrl-c", "terminate"],
)
def test_a_signal_cancels_the_call_a_proxy_has_out_and_ends_it(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    sent: signal.Signals,
    status: int,
    says: str,
) -> None:
    """The robot hears the cancel, and the signal's handler is the one found before."""
    made, before = tmp_path / "made", signal.getsignal(signal.SIGTERM)

    def signaled() -> None:
        _held(made, "walk")
        os.kill(os.getpid(), sent)

    waiting = threading.Thread(target=signaled)
    waiting.start()
    with _agent(_asked("walk")):
        assert main(["proxy", "--server", _robot(made)]) == status
    waiting.join()
    assert capsys.readouterr().err.splitlines() == [says]
    assert made.read_text(encoding="utf-8").splitlines() == ["walk", "walk canceled"]
    assert signal.getsignal(signal.SIGTERM) is before


@pytest.mark.skipif(sys.platform == "win32", reason="Windows sends a process no such signal")
def test_a_proxy_told_to_end_waits_for_no_further_line(tmp_path: Path) -> None:
    """Its client holds the pipe open and writes nothing: a read of it ends with a line alone."""
    made = tmp_path / "made"
    argv = [sys.executable, "-c", ENTRY, "proxy", "--server", _robot(made)]
    with subprocess.Popen(  # noqa: S603 - this interpreter, this package
        argv,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        encoding="utf-8",
    ) as proxy:
        assert proxy.stdin is not None
        assert proxy.stderr is not None
        proxy.stdin.write(_asked("walk"))
        proxy.stdin.flush()
        _held(made, "walk")
        proxy.send_signal(signal.SIGINT)
        try:
            assert proxy.wait(30) == 130
        finally:
            proxy.kill()
        assert proxy.stderr.read() == "walk unanswered\ninterrupted\n"


def test_a_proxy_ends_with_the_process_it_started_and_answers_the_call_that_ended_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with _agent(_asked("leave")) as (_, answered):
        assert main(["proxy", "--server", _robot(tmp_path / "made")]) == 1
        answers = [json.loads(line) for line in answered.getvalue().splitlines()]
    assert capsys.readouterr().err.splitlines() == [OVER]
    assert [answer["id"] for answer in answers] == [0, 1]
    assert answers[1]["result"]["content"][0]["text"] == "leave did not answer: error -32000"


def test_a_proxy_whose_client_ends_first_says_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its server's process ends with the session, which is no loss of the server."""
    with _agent(_asked(), stays=False):
        assert main(["proxy", "--server", _robot(tmp_path / "made")]) == 0
    assert capsys.readouterr().err == ""


def test_a_time_the_system_ran_out_of_is_told_as_the_system_told_it() -> None:
    async def list_tools(**_: Any) -> Any:
        message = "the network's own"
        raise TimeoutError(message)

    client: Any = SimpleNamespace(read_timeout_seconds=30, list_tools=list_tools)
    with pytest.raises(TimeoutError, match=r"^the network's own$"):
        asyncio.run(servers.read_listing(client))


def test_a_server_lost_as_its_client_ends_is_no_loss_to_the_proxy(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The session closes then, in its own time, and nothing stops it."""

    @asynccontextmanager
    async def lost(_: str, *, ended: Callable[[], None], **__: Any) -> AsyncGenerator[None]:
        ended()
        yield
        await asyncio.sleep(0.2)

    async def served(*_: Any, **__: Any) -> None:
        await asyncio.sleep(0.01)

    monkeypatch.setattr(servers, "connect", lost)
    monkeypatch.setattr("valgebra_planning.proxy.serve", served)
    monkeypatch.setattr("valgebra_planning.cli._ANSWERING", 0.05)
    assert main(["proxy", "--server", "robot"]) == 0
    assert capsys.readouterr().err == ""


def test_a_server_that_forgot_the_session_is_sent_no_call_and_its_client_is_told() -> None:
    """A server of an older protocol, started again at its address, answers 404 to each call."""

    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        record = {"type": "object"}
        return types.ListToolsResult(tools=[types.Tool(name="stop", input_schema=record)])

    made: list[str] = []

    async def called(_: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        made.append(params.name)
        return types.CallToolResult(content=[])

    def started() -> Any:
        return Server("robot", on_list_tools=listed, on_call_tool=called).streamable_http_app()

    running = [started()]

    async def app(scope: Any, receive: Any, send: Any) -> None:
        await running[-1](scope, receive, send)

    async def session() -> tuple[list[str], list[int]]:
        ended: list[int] = []
        second = started()
        # The server on the port starts the first of the two itself.
        async with (
            second.router.lifespan_context(second),
            _listening(app) as port,
        ):
            upstream = connect(f"http://127.0.0.1:{port}/mcp", ended=lambda: ended.append(1))
            upstream.mode = "legacy"
            said, told = [], []
            async with upstream as client, Client(await read_proxy(client)) as front:
                for _ in range(2):
                    answer = await front.call_tool("stop", {})
                    said.append("".join(getattr(one, "text", "") for one in answer.content))
                    told.append(len(ended))
                    running.append(second)
        return said, told

    said, told = asyncio.run(session())
    forgot = (
        "stop was not sent: its server was not reached, took no token the proxy holds, or forgot "
        "the session"
    )
    assert (made, said, told) == (["stop"], ["", forgot], [0, 1])


@pytest.mark.parametrize(
    ("server", "says"),
    [
        # Windows numbers the fault apart: `[WinError 2]`.
        ("no-such-robot --token s3cret", "no-such-robot: ["),
        (_python("pass"), f"{shlex.quote(sys.executable)}: Connection closed"),
        ("", "'': a server is a URL or a command, and this one is empty"),
        ("robot 'x", "robot: No closing quotation"),
        ("http://ada:s3cret@127.0.0.1:9/mcp?key=s3cret", "http://127.0.0.1:9/mcp: HTTP request"),
        ("https://ada:p@s3cret@127.0.0.1:9/mcp#s3cret", "https://127.0.0.1:9/mcp: HTTP request"),
    ],
    ids=["no-command", "ends-at-once", "empty", "open-quote", "nobody-at-the-url", "nor-at-this"],
)
@pytest.mark.parametrize("command", [["proxy"], ["check", PARCELS]], ids=["proxy", "check"])
def test_a_server_no_session_opens_with_is_told_in_a_line_that_holds_no_secret(
    capsys: pytest.CaptureFixture[str], command: list[str], server: str, says: str
) -> None:
    assert main([*command, "--server", server]) == 2
    told = capsys.readouterr()
    (line,) = told.err.splitlines()
    assert line.startswith(f"--server {says}")
    assert "s3cret" not in line
    assert told.out == ""


def test_a_server_s_own_words_are_told_in_one_bounded_line_and_a_fault_is_raised() -> None:
    async def failed(error: BaseException) -> None:
        raise error

    said = MCPError(1, "no\r\nsuch \x1b[31mrobot" + "!" * 900)
    group = BaseExceptionGroup("tasks", [ExceptionGroup("inner", [said]), OSError("late")])
    for error in (said, group):
        with pytest.raises(ConnectionError) as told:
            _sessions.ended("robot --now", failed(error))
        assert str(told.value) == "--server robot: no such [31mrobot" + "!" * 281
    with pytest.raises(ConnectionError, match=r"^--server robot: ReadError$"):
        _sessions.ended("robot", failed(httpx2.ReadError("")))
    with pytest.raises(ExceptionGroup):
        _sessions.ended("robot", failed(ExceptionGroup("tasks", [said, RuntimeError("ours")])))


@pytest.mark.parametrize(
    ("silent", "says"),
    [
        ("import sys; sys.stdin.read()", "it did not answer in 0.5 seconds"),
        ("", "the server's listing did not come in 0.5 seconds"),
    ],
    ids=["its-opening", "its-listing"],
)
@pytest.mark.parametrize("command", [["check", PARCELS], ["proxy"]], ids=["check", "proxy"])
def test_a_silent_server_is_waited_for_a_bounded_time(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    command: list[str],
    silent: str,
    says: str,
) -> None:
    server = _python(silent) if silent else _robot(tmp_path / "made", "silent")
    if silent:
        monkeypatch.setattr(servers, "OPENING", 0.5)
    else:
        # The process starts in its own time, and the listing alone is timed here.
        async def listing(client: Client) -> Any:
            monkeypatch.setattr(servers, "OPENING", 0.5)
            return await listed(client)

        listed = servers.read_listing
        monkeypatch.setattr(servers, "read_listing", listing)
        monkeypatch.setattr("valgebra_planning.proxy.read_listing", listing)
    assert main([*command, "--server", server]) == 2
    assert capsys.readouterr().err == f"--server {shlex.quote(sys.executable)}: {says}\n"


@pytest.mark.parametrize(
    ("seconds", "waits", "says"),
    [
        (0.01, 0.1, None),
        (None, 0.1, None),
        (None, 60, "it did not answer in 0.3 seconds"),
        (0.4, 60, "it did not answer in 0.4 seconds"),
        (None, None, "the client's own"),
    ],
    ids=["slow-to-start", "in-time", "late", "later-than-its-own-time", "the-client-s-own"],
)
def test_a_server_has_the_longer_of_two_times_to_open(
    monkeypatch: pytest.MonkeyPatch, seconds: float | None, waits: float | None, says: str | None
) -> None:
    """A server slower to start than each answer may take is waited for."""

    @asynccontextmanager
    async def slow(server: str, *, read_timeout_seconds: float | None) -> AsyncGenerator[str]:
        assert read_timeout_seconds == seconds
        if waits is None:
            message = "the client's own"
            raise TimeoutError(message)
        await asyncio.sleep(waits)
        yield server

    async def session() -> Any:
        async with _sessions.opened("robot", seconds) as client:
            return client

    monkeypatch.setattr(servers, "connect", slow)
    monkeypatch.setattr(servers, "OPENING", 0.3)
    if says is None:
        assert asyncio.run(session()) == "robot"
    else:
        with pytest.raises(TimeoutError, match=rf"^{says}$"):
            asyncio.run(session())


@pytest.mark.skipif(sys.platform == "win32", reason="Windows sends a process no such signal")
def test_a_second_signal_while_a_session_closes_ends_the_process_as_any_other() -> None:
    """The first is a cancel, and what the caller awaits past the session is not canceled."""
    before, seen = signal.getsignal(signal.SIGTERM), []

    async def session(_: Any) -> None:
        seen.append(signal.getsignal(signal.SIGTERM))
        signal.raise_signal(signal.SIGTERM)
        try:
            await anyio.sleep_forever()
        finally:
            seen.append(signal.getsignal(signal.SIGTERM))

    async def command() -> tuple[Any, int]:
        ended = await _sessions.stoppable(session)
        task = asyncio.current_task()
        assert task is not None
        assert task.cancelling() == 0
        return ended

    cancel, status = asyncio.run(command())
    assert isinstance(cancel, asyncio.CancelledError)
    assert status == 143
    assert (seen[0] is before, seen[1] is before) == (False, True)


def test_each_command_bounds_a_server_s_answers_by_the_time_it_is_given(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    given: list[float | None] = []

    @asynccontextmanager
    async def refused(_: str, seconds: float | None, **__: Any) -> AsyncGenerator[Client]:
        given.append(seconds)
        message = "no robot"
        raise ConnectionError(message)
        yield

    monkeypatch.setattr(_sessions, "opened", refused)
    ran = ["run", PARCELS, "--task", "return", "--inputs", "{}"]
    for command in (["check", PARCELS], ran, ["proxy"]):
        assert main([*command, "--server", "robot", "--timeout", "7"]) == 2
        assert main([*command, "--server", "robot"]) == 2
    assert given == [7.0, None] * 3
    assert capsys.readouterr().err.splitlines() == ["--server robot: no robot"] * 6


def test_a_client_given_a_time_of_its_own_reads_a_listing_by_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def listed(_: Any, __: Any) -> types.ListToolsResult:
        await anyio.sleep(0.2)
        return types.ListToolsResult(tools=[])

    async def session() -> None:
        server = Server("robot", on_list_tools=listed)
        async with Client(server, read_timeout_seconds=30) as client:
            assert await read_server(client) == {}
        async with Client(server) as client:
            with pytest.raises(TimeoutError, match=r"listing did not come in 0\.05 seconds"):
                await read_server(client)

    monkeypatch.setattr(servers, "OPENING", 0.05)
    asyncio.run(session())


def test_a_line_that_comes_once_its_session_ended_is_dropped() -> None:
    """The thread that read it has a closed loop, or an answer no one awaits, and goes on."""
    read, write = os.pipe()
    with os.fdopen(read, encoding="utf-8") as stdin, os.fdopen(write, "wb", buffering=0) as sent:
        with pytest.MonkeyPatch.context() as patched:
            patched.setattr(sys, "stdin", stdin)
            lines = _sessions.Lines()

        async def late() -> str:
            faults: list[Any] = []
            asyncio.get_running_loop().set_exception_handler(lambda _, fault: faults.append(fault))
            waiting = asyncio.ensure_future(anext(lines))
            await asyncio.sleep(0)
            waiting.cancel()
            sent.write(b"dropped\n")
            line = await anext(lines)
            assert faults == []
            return line

        async def left() -> None:
            waiting = asyncio.ensure_future(anext(lines))
            await asyncio.sleep(0)
            waiting.cancel()

        others = {*threading.enumerate()}
        with lines:
            assert all(one.daemon for one in {*threading.enumerate()} - others)
            sent.write(b"")
            going = threading.active_count()
            sender = threading.Timer(0.2, sent.write, [b"caf\xc3\xa9 \xff\n"])
            sender.start()
            assert asyncio.run(late()) == "caf\u00e9 \ufffd\n"
            asyncio.run(left())
            sent.write(b"after the loop closed\n")

            async def ended() -> list[str]:
                sent.close()
                return [line async for line in lines]

            assert asyncio.run(ended()) == []
        sender.join()
        for _ in range(100):
            if threading.active_count() < going:
                break
            time.sleep(0.05)
        assert threading.active_count() < going


def test_an_input_that_is_closed_has_ended(monkeypatch: pytest.MonkeyPatch) -> None:
    async def read(lines: _sessions.Lines, *had: str) -> None:
        for line in had:
            assert await anext(lines) == line
        with pytest.raises(StopAsyncIteration):
            await anext(lines)

    held = io.BytesIO(b"one\n")
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(held, encoding="utf-8"))
    with _sessions.Lines() as lines:
        asyncio.run(read(lines, "one\n"))
    held.close()
    with _sessions.Lines() as lines:
        asyncio.run(read(lines))


def test_the_exit_statuses_are_a_shell_s() -> None:
    assert (128 + signal.SIGINT, 128 + signal.SIGTERM) == (
        _sessions.INTERRUPTED,
        _sessions.TERMINATED,
    )


def test_a_served_proxy_leaves_no_thread_of_its_own(tmp_path: Path) -> None:
    """The thread that waits for a line ends with the next one, and one that waits for none, now."""

    others = {*threading.enumerate()}

    async def session(pipe: Any, answered: io.BytesIO) -> set[threading.Thread]:
        async with connect(_robot(tmp_path / "made")) as client:
            serving = asyncio.create_task(serve(client))
            for _ in range(1000):
                if answered.getvalue():
                    break
                await asyncio.sleep(0.01)
            waiting = {one for one in threading.enumerate() if one.daemon} - others
            serving.cancel()
            ended, _ = await asyncio.wait([serving], timeout=10)
            pipe.write("\n")
            assert ended == {serving}
            with pytest.raises(asyncio.CancelledError):
                serving.result()
            return waiting

    with _agent(_asked()) as (pipe, answered):
        waiting = asyncio.run(session(pipe, answered))
        assert waiting
        for thread in waiting:
            thread.join(10)
            assert not thread.is_alive()
