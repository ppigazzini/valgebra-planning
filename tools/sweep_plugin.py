"""The pytest plugin each run of the mutation sweep loads, as `tools/mutation.py` names it.

A mutant that loops while it allocates would fill the sweep's data limit, and with no data left
whatever runs next fails as well: pytest reading the test's output and writing its traceback, and
pluggy handing the failure from one hook to the next. The failures pytest cannot report end its
session in an exception out of `pytest.main`, which mutmut counts as no verdict. So a test stops
short of the limit: while it runs, a timer on the process's CPU time reads the data it holds each
`INTERVAL` seconds, and past the limit less `HEADROOM` stops the test, raising `Stopped` in it.

pytest-timeout fails a test past its bound with `pytest.fail`, and hypothesis reads that failure
as the test's own: it shrinks the example and runs it again, so an example that loops runs on with
no timer left until mutmut's bound names the mutant a timeout. So the timer also stops a test that
runs past `SECONDS`, the bound pytest-timeout is given. `Stopped` is no `Exception` and not
`pytest.fail`'s, so neither code the test runs that catches every error, or `MemoryError`, nor
hypothesis holds it back, and pytest reports the failure with `HEADROOM` left. A tick past either
bound raises it again while the test runs, as one raised where the interpreter reports an error
and drops it, a garbage collector's callback among them, hypothesis's, is lost; once it has left
the test, the item's `runtest`, a tick raises nothing, so none reaches pytest's report.

A run with no data limit, the suite's own, starts no timer.
"""

from __future__ import annotations

import os
import resource
import signal
import time
from collections.abc import Generator
from types import CodeType, FrameType

import pytest

#: What a test leaves of the data limit: one holding more than the limit less this is stopped.
#: A loop writes what it allocates, and writing 512 MiB takes 30 ms of CPU or more, so the timer
#: reads it several times before it would cross this.
HEADROOM = 1 << 29
#: The CPU seconds between two readings of the data a test holds.
INTERVAL = 0.01
#: The seconds a test may run: pytest-timeout's bound, `--timeout` in `[tool.mutmut]`.
SECONDS = 60.0
#: The bytes of a page, the unit `/proc/self/statm` counts in.
_PAGE = os.sysconf("SC_PAGE_SIZE")


class Stopped(BaseException):
    """A test the sweep stops, past the data limit less `HEADROOM` or past `SECONDS`."""


def _data(statm: int) -> int:
    """Return the data the process holds, in bytes: its `/proc/self/statm`'s sixth field."""
    return int(os.pread(statm, 256, 0).split()[5]) * _PAGE


def _inside(frame: FrameType | None, code: CodeType) -> bool:
    """Return whether ``frame`` runs ``code`` or is called from a frame that does."""
    while frame is not None and frame.f_code is not code:
        frame = frame.f_back
    return frame is not None


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item: pytest.Item) -> Generator[None, object, object]:
    """Stop a test, while it runs, holding more than the data limit less `HEADROOM`, or late."""
    limit, _ = resource.getrlimit(resource.RLIMIT_DATA)
    if limit == resource.RLIM_INFINITY:
        return (yield)
    bound = limit - HEADROOM
    started = time.monotonic()
    test = type(item).runtest.__code__
    statm = os.open("/proc/self/statm", os.O_RDONLY)

    def stop(_signal: int, frame: FrameType | None) -> None:
        if _data(statm) > bound:
            held = f"the test holds more than the sweep's {bound} bytes of data"
        elif time.monotonic() - started > SECONDS:
            held = f"the test runs past {SECONDS} s"
        else:
            return
        if _inside(frame, test):
            raise Stopped(held)

    previous = signal.signal(signal.SIGPROF, stop)
    signal.setitimer(signal.ITIMER_PROF, INTERVAL, INTERVAL)
    try:
        return (yield)
    finally:
        signal.setitimer(signal.ITIMER_PROF, 0)
        signal.signal(signal.SIGPROF, previous)
        os.close(statm)
