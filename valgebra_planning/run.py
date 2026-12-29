"""A program run on concrete values, each argument and result checked against its contract.

The runner calls the tools a program names with the values the program binds, takes each
branch by testing the value it reads, and checks every argument record against the tool's
input set, every policy's step before the call, every result against its output set and the
returned value against the goal, and each flow rule on where a value reaching its sink came
from. It holds values, never a tool's or its caller's objects: what a check read is what the
program binds, whatever a tool does later to an object it returned or was given. It fails
closed: a broken check stops the run before the call
is made, the result bound or the value returned, and the run names the check. A field the
program reads and the value it holds lacks ends the run, named as a check too, since no value
can be passed on in its place. A proof of the
program rests on the contracts; a tool that answers outside its own is what a run must not pass
on. With ``enforce=False`` a break is recorded and the run goes on, so one run reports every
break it meets: a diagnosis, never a guard.
"""

from __future__ import annotations

import asyncio
import inspect
import sys
import time
from collections.abc import Awaitable, Callable, Collection, Generator, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Literal, NamedTuple, NoReturn, TypedDict, TypeVar, Unpack

from valgebra_planning import _orders
from valgebra_planning._carried import (
    CLEAN,
    Carried,
    Tested,
    answers,
    came,
    lets,
    parts,
    relayed,
    told,
)
from valgebra_planning._orders import NoResult, Unfinished
from valgebra_planning._valgebra import Validator, compile_schema, json_key
from valgebra_planning.contracts import (
    ANY_JSON,
    ATTEMPTS,
    Contract,
    Postcondition,
    Slot,
    Task,
    declared,
    failures,
    listed,
    unclashed,
)
from valgebra_planning.flows import Flow
from valgebra_planning.policy import (
    LAPSE_CLOCK,
    Cells,
    Monitor,
    Policy,
    check_settles,
    result_guards,
)
from valgebra_planning.program import (
    SETS,
    Block,
    Branch,
    Call,
    Const,
    For,
    Next,
    Ref,
    Return,
    Stop,
    place,
)
from valgebra_planning.verify import exit_tests

__all__ = [
    "CanceledRunError",
    "Outcome",
    "Refusal",
    "RefusedResultError",
    "Run",
    "RunRules",
    "ToolError",
    "UnansweredError",
    "UnsentCallError",
    "arun",
    "blame",
    "paced",
    "run",
]

#: What a run asks its driver in a tool's place where it waits before making a call again, or
#: makes a later round of one: no MCP tool name holds a null character.
_WAIT = "\0wait"
#: The checks a call no answer came for is held in, as it may act at any later time.
_HELD_LATE = frozenset({"policy", "flow", "task"})
#: The seconds before a call is first made again, the factor each later wait takes, and the cap.
_FIRST_WAIT, _WAIT_FACTOR, _LONGEST_WAIT = 0.1, 2.0, 5.0


def paced(attempt: int) -> float:
    """Return the seconds a run waits before making a call again the ``attempt``-th time.

    A retry assumes its tool's error clears within the attempts the runner makes (Cimatti et al.
    2003, §2.3), and a server rate limits its tools' calls (MCP 2026-07-28, server tools,
    Security Considerations), so calls made again at once keep true the refusal they answer.
    Each wait doubles the last, 0.1 s first and 5 s at most, as the clients of remote services
    pace theirs by default.
    """
    return min(_FIRST_WAIT * _WAIT_FACTOR ** (attempt - 1), _LONGEST_WAIT)


class ToolError(Exception):
    """A tool answered with an error: an MCP result with ``isError`` set."""


class UnansweredError(ToolError):
    """A call no result answered: it timed out, or the server answered with a protocol error.

    An error block reads it as any tool error, and it is retried as one. The call may have
    acted and returned anything, its result lost (Mansoor et al. 2026, §4.1), so each policy
    then holds every state the call may have reached, a transition reading its result taken
    possibly (`valgebra_planning.policy.Monitor.unread`), where an error the tool answered with
    reaches none. A call that timed out may still be running, so it is held from then on as one
    that acts at any later time, until a call that ``settles`` it is answered (`RunRules`); one
    that is ``over``, the server having answered with a protocol error, acts no more. One that was
    not ``sent``, no connection having been opened to its server, is held as an error is.
    """

    def __init__(self, message: str = "", *, over: bool = False, sent: bool = True) -> None:
        super().__init__(message)
        self.over, self.sent = over, sent


class UnsentCallError(Exception):
    """A call its caller did not send: an argument holds a number its server would read as null.

    The mcp SDK writes an infinity or NaN as null, so the call sent would carry another value
    than the one the run held to its checks. The message names where, never the value.
    """


class RefusedResultError(Exception):
    """A tool's result its caller refused before handing it back.

    The message is the tool's name alone: the refused value reaches no reader through it. The
    caller refused it against the tool's output schema, or, with ``number``, for a number past
    the float range, which JSON writes no text for: ``number`` says where, as the proxy does.
    """

    def __init__(self, tool: str, *, number: str | None = None) -> None:
        super().__init__(tool)
        self.number = number


@dataclass(frozen=True, slots=True)
class Refusal:
    """Which check ended a run.

    One of `inputs`, `arguments`, `flow`, `task`, `policy`, `given`, `result`, `closed`, `finite`,
    `postcondition`, `echoed`, `minted`, `goal`, `error`, `raised`, `read`, `ended` or `canceled`:
    `task` is a rule the task names, a constant, a fresh reading or an input the return is read
    from; `closed` is a result inside the output schema its server declares and outside its closed
    reading, `finite` one holding a number its client reads as null, `postcondition` a read
    outside what a postcondition of the library says it shows, `echoed` a field that repeats
    another value than the argument the library says it repeats, and `minted` a value a tool
    returned twice at a field the library says it mints.

    ``tool`` is the tool the check was on, where it was on one. ``lapsed`` says a policy broke by
    the time that passed alone: without its lapses the same calls keep it. ``refused`` says an
    `error` was a refusal, its text in the set ``refusal_texts`` gives its tool. ``lost`` names the
    tool of a call that a policy or a fresh reading was held to where no answer came for it and it
    may act yet: a proof takes each call as over.
    """

    check: str
    tool: str | None = None
    retried: bool = False
    lapsed: bool = False
    refused: bool = False
    lost: str | None = None


#: How a run ends, as `Run.outcome` reads it.
Outcome = Literal["returned", "stopped", "refused", "error", "ended", "canceled"]

#: A call the interpreter asks of its driver: the tool's name and the arguments it is given.
_Asked = tuple[str, dict[str, Any]]
_T = TypeVar("_T")


@dataclass(frozen=True, slots=True)
class _Raised(NoResult):
    """What a driver hands back for a call that raised: the exception `_Runner.attempts` reads."""

    error: Exception


#: A walk of the interpreter: it yields each call it asks, is sent the call's result or what it
#: raised as `_Raised`, and returns what it ends in.
_Steps = Generator[_Asked, Any, _T]


class _Origin(NamedTuple):
    """Where a value a run holds came from, as a flow rule reads it.

    ``name`` is a task input's, or the tool of the call that returned it; ``made`` is that
    call's place among the calls made, ``-1`` for an input, and ``arguments`` what it was given.
    ``read`` is the task inputs it was read from: an input its own, a call's result every input
    its arguments were, as the verifier reads a value's lineage, and ``carried`` what it carries of
    each flow rule, none where no rule reads it. A loop's item came from the call that returned
    the array.
    """

    name: str
    made: int = -1
    arguments: Mapping[str, Any] | None = None
    read: frozenset[str] = frozenset()
    carried: tuple[Carried, ...] = ()


#: The values a run holds by name, each beside where it came from. A name holds the value its
#: own path bound: a failed call binds nothing, and a loop's body binds nothing past it.
_Env = dict[str, tuple[Any, _Origin]]


@dataclass(frozen=True, slots=True)
class Run:
    """What a run returned or where it stopped, and every contract it broke on the way.

    `outcome` reads how it ended, and `ok` whether it returned with nothing broken; read either
    before ``value``, which holds a different thing for each outcome:

    - ``returned``: ``value`` is the value returned, ``stopped`` and ``refused`` are None;
    - ``stopped``: ``value`` is the value the program stopped on, the one its plan leaves
      uncovered, and ``stopped`` the reference holding it;
    - ``refused``: a check broke with contracts enforced, ``refused`` names it, ``why`` says
      which, and ``value`` is None;
    - ``error``: a tool answered with an error no block handles, ``stopped`` names the call,
      ``error`` holds its text where it lies in the set the library names for the tool, and
      ``value`` is None;
    - ``ended``: the program ended an iteration outside a loop, and ``value`` is None;
    - ``canceled``: `arun` was canceled, ``stopped`` names the call it was making and
      each obligation a policy may leave pending, and ``value`` is None.

    With ``enforce=False`` a run may return with ``broken`` holding every check it broke:
    its outcome is ``returned`` and it is not ``ok``.
    """

    value: Any
    stopped: str | None
    broken: tuple[str, ...]
    #: The broken check that ended the run before it went on, when contracts are enforced.
    refused: str | None = None
    #: Which check ended the run, for `blame`; one field, so a run nothing ends pays for one.
    why: Refusal | None = None
    #: The text of the error no block handled, where it lies in the set the library names for
    #: the tool under ``"errorTexts"``, as a proxy passes one on; None for any other.
    error: str | None = None
    #: Each obligation a policy may hold open where the run ended, as ``a grasp is released may
    #: hold holding``. A call refused was not made, and one that raised, that was canceled or whose
    #: result was refused may have acted and returned anything. Empty for a run that is `ok`.
    pending: tuple[str, ...] = ()

    @property
    def outcome(self) -> Outcome:
        """Return how the run ended."""
        if self.refused is not None:
            return "refused"
        if self.why is not None and self.why.check == "error":
            return "error"
        ending: dict[str | None, Outcome] = {"ended": "ended", "canceled": "canceled"}
        if self.why is not None and self.why.check in ending:
            return ending[self.why.check]
        return "returned" if self.stopped is None else "stopped"

    @property
    def ok(self) -> bool:
        """Return whether the run returned a value and broke no check on the way."""
        return self.outcome == "returned" and not self.broken


@dataclass(slots=True)
class _Late:
    """The calls of a run no answer came for, each of which may act at any later time."""

    #: The tools whose lost calls each tool ends, and those called whatever a lost call may do.
    settles: Mapping[str, frozenset[str]] = field(default_factory=dict)
    preempts: frozenset[str] = frozenset()
    #: The last call of each tool that is lost.
    lost: dict[str, _orders.Sent] = field(default_factory=dict)
    #: The call being made, where it is held beside others: one is lost, or it goes on in rounds.
    out: _orders.Sent | None = None

    def yet(self, moves: Callable[[str, frozenset[str]], bool]) -> str | None:
        """Return what a refusal says of the first lost call ``moves`` holds of, or None."""
        return next((_late(t) for t, call in self.lost.items() if moves(t, call.hints)), None)


@dataclass(slots=True)
class _Runner:
    contracts: Mapping[str, Contract]
    tools: Mapping[str, Callable[..., Any]]
    task: Task
    #: Each policy's monitor, beside one with its lapses left out where it has any: what the walk
    #: proved.
    monitors: list[tuple[Monitor, Monitor | None]]
    enforce: bool
    broken: list[str] = field(default_factory=list)
    postconditions: tuple[Postcondition, ...] = ()
    flows: tuple[Flow, ...] = ()
    #: The sets the library names, which a test reads by name.
    sets: Mapping[str, Slot] | None = None
    #: The set each tool's error text lies in to be kept, compiled from ``"errorTexts"``.
    error_texts: Mapping[str, Validator[Any]] = field(default_factory=dict)
    #: The set each tool's refusal text lies in, compiled from ``"refusalTexts"``: an error
    #: there ends the attempts of a retry.
    refusal_texts: Mapping[str, Validator[Any]] = field(default_factory=dict)
    #: The seconds waited before a call is made again, by the attempt (`paced`).
    pause: Callable[[int], float] = paced
    #: The last call made that may act, where it returned: its tool, arguments and result.
    last: tuple[str, dict[str, Any], Any] | None = None
    #: How many calls were made, each attempt of a retried one counted.
    made: int = 0
    #: The place and tool of the last call made that may act, whatever it answered, and, for a
    #: fresh rule naming the calls that withdraw it, of the last of those, by the rule's name.
    acted: tuple[int, str] = (-1, "")
    withdrawn: dict[str, tuple[int, str]] = field(default_factory=dict)
    #: Whether a flow rule reads what a value was read from, one without ``only``, and whether
    #: one reads the tests a call is made under.
    labels: bool = False
    implicit: bool = False
    #: The tests on the path to this point, as an implicit rule reads them.
    tested: frozenset[Tested] = frozenset()
    #: The tests what follows each loop, and its body from the second item on, runs under, by the
    #: id of the loop's node and the case: the verifier's (`exit_tests`), read for an implicit rule.
    exited: Mapping[int, Mapping[Cells, frozenset[Tested]]] = field(default_factory=dict)
    #: The guards a policy reads each tool's result by, where ``exited`` is read, and the cell
    #: each result on the path lies in: the case of the run.
    guards: Mapping[str, tuple[Validator[Any], ...]] = field(default_factory=dict)
    cells: Cells = ()
    #: What each call returned at a field its tool mints (`Contract.returned_again`).
    minted: set[tuple[str, tuple[str, ...], object]] = field(default_factory=set)
    #: The calls held beside the one being made, None where the run was given no rule on them and
    #: each of its calls was answered at once.
    late: _Late | None = None

    def breaks(
        self, message: str, check: str, tool: str | None = None, *, lapsed: bool = False
    ) -> Run | None:
        """Record a broken check; return the run it ends when contracts are enforced."""
        self.broken.append(message)
        if self.enforce:
            held = self.late.lost if self.late and check in _HELD_LATE else ()
            why = Refusal(check, tool, lapsed=lapsed, lost=next(iter(held), None))
            return Run(None, None, tuple(self.broken), message, why)
        return None

    def policed(self, step: Callable[[Monitor], bool], tool: str | None = None) -> Run | None:
        """Take one step of every policy; return the run the first one broken ends.

        The walk reads no time, so it proves a policy with its lapses left out, and that monitor
        is stepped beside the timed one: a policy only the timed one breaks, broke by its lapse.
        """
        pairs = iter(self.monitors)
        for monitor, untimed in pairs:
            broke = step(monitor)
            kept = untimed is not None and not step(untimed)
            if broke:
                refused = self.breaks(monitor.violations[-1], "policy", tool, lapsed=kept)
                if refused is not None:
                    # Each other policy reads the event too: what it holds is what the run leaves.
                    for after, _ in pairs:
                        step(after)
                    return refused
        return None

    def every(self) -> list[Monitor]:
        """Return each monitor the run steps, the timed one of each policy and the other."""
        return [monitor for pair in self.monitors for monitor in pair if monitor is not None]

    def given(self, inputs: Mapping[str, Any]) -> Run | None:
        """Check each input the task names against its set; return the run a broken one ends."""
        for var, slots in self.task.held.items():
            whole = next(slot for slot in slots if slot.path == ())
            if var not in inputs:
                message = f"the input {var} the task names is not given"
            elif not whole.values.is_valid(inputs[var]):
                detail = failures(
                    whole.values,
                    inputs[var],
                    declared(whole.schema),
                    whole.root,
                    asserted=whole.asserted,
                )
                message = f"the input {var} lies outside the task's ({detail})"
            else:
                continue
            refused = self.breaks(message, "inputs")
            if refused is not None:
                return refused
        return None

    def block(self, block: Block, env: _Env) -> _Steps[Run | None]:
        """Run a block; return the run it ends, or None where an iteration of a loop ends."""
        for call in block.calls:
            outcome = yield from self.call(call, env)
            if outcome is None or isinstance(outcome, Run):
                return outcome
            env = outcome
        end = block.end
        if isinstance(end, Return):
            return self.returning(end, env)
        if isinstance(end, Stop):
            return self.settled() or Run(_read(env, end.ref), str(end.ref), tuple(self.broken))
        if isinstance(end, Next):
            return None
        if isinstance(end, For):
            return (yield from self.loop(end, env))
        return (yield from self.branch(end, env))

    def returning(self, end: Return, env: _Env) -> Run:
        """Check a return: its value inside the goal, read from each input the task requires."""
        value = _read(env, end.ref)
        if not self.task.goal.is_valid(value):
            detail = failures(
                self.task.goal,
                value,
                declared(self.task.goal_schema),
                self.task.goal_schema,
                asserted=self.task.asserted,
            )
            refused = self.breaks(f"returned a value outside the goal ({detail})", "goal")
            if refused is not None:
                return refused
        for var in sorted(self.task.reads - env[end.ref.variable][1].read):
            refused = self.breaks(f"return {end.ref} is not read from {var}", "task")
            if refused is not None:
                return refused
        return self.settled() or Run(value, None, tuple(self.broken))

    def loop(self, end: For, env: _Env) -> _Steps[Run | None]:
        """Run a loop's body for each item, then what follows; a body ending the run ends it.

        Whether the body runs is a test on the array. What follows, and the body from its second
        item on, runs only where no iteration ended the run, so it runs under each test a path
        of the body that may end the run is under, the array's among them, whichever paths the
        iterations took (Debenedetti et al. 2025, §7), and under none of a body no path of which
        a run reaches ends it: the verifier's reading (`exit_tests`).
        """
        items = _read(env, end.ref)
        origin = env[end.ref.variable][1]
        before, cells, exited = self.tested, self.cells, self.exits(end)
        for index, item in enumerate(items if isinstance(items, list) else ()):
            # From the second item on, the body runs only where no iteration ended the run.
            self.tested = self.under(before, origin) | (exited if index else frozenset())
            self.cells = cells
            ended = yield from self.block(end.body, {**env, end.item: (item, origin)})
            if ended is not None:
                return ended
        self.tested, self.cells = before | exited, cells
        return (yield from self.block(end.after, env))

    def exits(self, end: For) -> frozenset[Tested]:
        """Return the tests what follows a loop runs under, in the run's case.

        The verifier's walk read the loop in each case of the cells of the results a policy
        reads, and a run is in the case its results lie in; where the walk read the loop in no
        case the run is in, the run takes every case's, each test any of them read.
        """
        cases = self.exited.get(id(end), {})
        found = cases.get(self.cells)
        return frozenset[Tested]().union(*cases.values()) if found is None else found

    def settled(self) -> Run | None:
        """Check each policy where the run ends; return the run a pending state ends."""
        return self.policed(_orders.closing if self.late and self.late.lost else Monitor.ended)

    def call(self, call: Call, env: _Env) -> _Steps[_Env | Run | None]:
        """Make one call; return the values held after it, the run it ended, or None (`block`)."""
        contract = self.contracts[call.tool]
        arguments = {
            name: ref.value if isinstance(ref, Const) else _read(env, ref)
            for name, ref in call.bindings
        }
        refused = self.admitted(call, contract, arguments, env)
        if refused is not None:
            return refused
        made = yield from self.attempts(call, contract, arguments, env)
        if made is None or isinstance(made, Run):
            return made
        result = _owned(made[0])
        # The call that answered is the last one made: an error block's calls end no result.
        read = [env[ref.variable][1].read for _, ref in call.bindings if isinstance(ref, Ref)]
        carried = self.labeled(call, arguments, env) if self.labels else ()
        origin = _Origin(call.tool, self.made - 1, arguments, frozenset().union(*read), carried)
        refused = self.returned(call, contract, arguments, result) or self.shows(
            call, arguments, result
        )
        if refused is not None:
            return refused
        if "readOnlyHint" not in contract.hints:
            self.last = (call.tool, arguments, result)
        if guards := self.guards.get(call.tool):
            self.cells = (
                *self.cells,
                (id(call), tuple(guard.is_valid(result) for guard in guards)),
            )
        return {**env, call.result: (result, origin)}

    def shows(self, call: Call, arguments: dict[str, Any], result: Any) -> Run | None:
        """Check a read a postcondition covers: its result inside what the read shows.

        A postcondition covers a call to its ``read`` on arguments equal, as JSON values, to
        those its ``after`` was given at each pair, where that ``after`` is the last call made
        that may act and returned a result inside ``when``. One of ``after``'s acting covers
        none here: a call that returned may not have acted, and whether it did is never seen.
        """
        if self.last is None:
            return None
        tool, given, returned = self.last
        for post in self.postconditions:
            if post.acted or post.read != call.tool or post.after != tool:
                continue
            if not post.when.is_valid(returned):
                continue
            if any(
                mine not in arguments
                or theirs not in given
                or json_key(arguments[mine]) != json_key(given[theirs])
                for mine, theirs in post.given
            ):
                continue
            if not post.shows.is_valid(result):
                detail = failures(
                    post.shows,
                    result,
                    declared(*post.schemas),
                    post.schemas[1],
                    asserted=post.asserted,
                )
                message = f"{call.tool} returned a value outside {post.name} ({detail})"
                refused = self.breaks(message, "postcondition", call.tool)
                if refused is not None:
                    return refused
        return None

    def returned(
        self, call: Call, contract: Contract, arguments: dict[str, Any], result: Any
    ) -> Run | None:
        """Check a call's result: its set, what its tool mints, then each policy's step on it."""
        # Where the contract declares no output set the result is still a JSON value: the cells
        # partition the JSON values, so a proof says nothing of any other.
        values = ANY_JSON if contract.returns is None else contract.returns
        if not values.is_valid(result):
            if inspect.iscoroutine(result):
                # A coroutine handed back unawaited never runs: closed, it is never scheduled.
                result.close()
            check = "result"
            if contract.returns is None:
                outside = "the JSON values"
            elif contract.declared is not None and contract.declared.is_valid(result):
                outside, check = "its output schema read closed", "closed"
            elif contract.inferred:
                outside = "the output schema inferred from observed calls"
            else:
                outside = "its contract"
            detail = contract.refused(result, result=True)
            message = f"{call.tool} returned a value outside {outside} ({detail})"
            refused = self.breaks(message, check, call.tool)
            if refused is not None:
                return self.unread(call, arguments, refused)
        if contract.echoes or contract.mints:
            refused = self.belied(contract, arguments, result)
            if refused is not None:
                return self.unread(call, arguments, refused)
        if self.late is not None and self.late.out is not None:
            return self.landed(self.late, self.late.out, result)
        return self.policed(
            lambda monitor: monitor.returned(call.tool, arguments, result, contract.hints),
            call.tool,
        )

    def belied(self, contract: Contract, arguments: dict[str, Any], result: Any) -> Run | None:
        """Refuse a result that shows a claim of the library false, of a field echoed or minted."""
        other = contract.about_another(result, arguments)
        if other is not None and (refused := self.breaks(other, "echoed", contract.name)):
            return refused
        again = contract.returned_again(result, self.minted)
        return None if again is None else self.breaks(again, "minted", contract.name)

    def unread(self, call: Call, arguments: dict[str, Any], refused: Run) -> Run:
        """Return ``refused``, each policy held where a result of the call may have left it."""
        self.erred(call, arguments, "unread")
        return refused

    def recorded(self, late: _Late, tool: str, arguments: dict[str, Any]) -> _orders.Sent:
        """Return the call to ``tool`` as the one ``late`` holds, placed as the next one made."""
        out = late.out = _orders.Sent(
            tool,
            arguments,
            self.contracts[tool].hints,
            self.every(),
            settles=late.settles.get(tool, frozenset()),
            place=self.made + 1,
        )
        return out

    def beside(self, tool: str, arguments: dict[str, Any]) -> tuple[_Late, _orders.Sent]:
        """Return the call being made as one held beside others, each policy past its step on it."""
        late = self.late = self.late or _Late()
        out = late.out
        if out is None:
            out = self.recorded(late, tool, arguments)
            _orders.overlapped(out)
        return late, out

    def landed(self, late: _Late, by: _orders.Sent, result: Any) -> Run | None:
        """End each lost call ``by`` settles as it answered with ``result``, then step on it.

        A lost call it settles acts no more. A value read before ``by`` was made may have been
        read before the lost call acted, so a rule naming the lost call takes none.
        """
        late.out = None
        over = {t: call for t, call in late.lost.items() if by.settling(t, call.gone)}
        if over:
            for flow in self.flows:
                for tool, call in over.items():
                    if flow.withdrawn_by and flow.withdraws(tool, call.hints):
                        self.withdrawn[flow.name] = (self.made - 1, tool)
            late.lost = {t: call for t, call in late.lost.items() if t not in over}
            refused = self.policed(lambda monitor: _orders.settled(monitor, by), by.tool)
            if refused is not None:
                return refused
        return self.policed(lambda monitor: _orders.ended(monitor, by, "result", result), by.tool)

    def admitted(
        self, call: Call, contract: Contract, arguments: dict[str, Any], env: _Env
    ) -> Run | None:
        """Check a call before it is made: its arguments, each flow rule, then each policy's step.

        The order is the one a proxy reads them in. A call to a tool the run was not given is none a
        policy steps on.
        """
        tool = call.tool
        if not contract.accepts.is_valid(arguments):
            detail = contract.refused(arguments)
            refused = self.breaks(f"{tool} refuses its arguments ({detail})", "arguments", tool)
            if refused is not None:
                return refused
        for message in self.flowing(call, arguments, env):
            refused = self.breaks(message, "flow", tool)
            if refused is not None:
                return refused
        for message in self.tasked(call, arguments, env):
            refused = self.breaks(message, "task", tool)
            if refused is not None:
                return refused
        if tool not in self.tools:
            return self.ungiven(tool)
        if self.late is not None and self.late.lost:
            return self.raced(self.late, tool, arguments)
        refused = self.policed(
            lambda monitor: monitor.observe(tool, arguments, contract.hints), tool
        )
        if refused is not None:
            self.unmade()
        return refused

    def unmade(self) -> None:
        """Hold each policy where it was before the call it read last, which is not made."""
        for monitor, _ in self.monitors:
            monitor.unmade()

    def ungiven(self, tool: str) -> Run:
        """Return the run a call to a tool the run was not given ends, enforced or not."""
        message = f"{tool} is no tool the run was given"
        self.broken.append(message)
        return Run(None, None, tuple(self.broken), message, Refusal("given", tool))

    def raced(self, late: _Late, tool: str, arguments: dict[str, Any]) -> Run | None:
        """Step each policy on a call made while a lost one may act, in every order of the two."""
        out, ordered = self.recorded(late, tool, arguments), tool not in late.preempts
        return self.taken(lambda monitor: _orders.sent(monitor, out, ordered=ordered), tool)

    def taken(
        self, step: Callable[[Monitor], tuple[bool, Callable[[], None]]], tool: str
    ) -> Run | None:
        """Take a step of every policy as `policed` does, each taken back where one refuses it."""
        backs = []

        def stepped(monitor: Monitor) -> bool:
            broke, back = step(monitor)
            backs.append(back)
            return broke

        refused = self.policed(stepped, tool)
        if refused is not None:
            for back in backs:
                back()
        return refused

    def tasked(self, call: Call, arguments: dict[str, Any], env: _Env) -> list[str]:
        """Return each rule of the task the call breaks, as its message.

        The verifier holds each call to a tool to the constant its task fixes for an argument,
        and each argument the task reads fresh to a value returned after every call before it
        that may act; a run holds the same on the values: the constant as a JSON value, and the
        value's own call made after the last one that may act, a constant being no reading.
        """
        broken = []
        for tool, argument, value in self.task.constants:
            if tool == call.tool and (
                argument not in arguments or json_key(arguments[argument]) != json_key(value)
            ):
                broken.append(f"{place(tool, (argument,))} is not the task's {Const.of(value)}")
        bound = dict(call.bindings)
        for tool, argument in self.task.fresh:
            ref = bound.get(argument)
            if tool != call.tool or ref is None:
                continue
            if isinstance(ref, Const):
                broken.append(f"{place(tool, (argument,))} is a constant, no reading")
                continue
            at, acting = self.acted
            if at > env[ref.variable][1].made:
                broken.append(f"{place(tool, (argument,))} reads {ref}, returned before {acting}")
            elif self.late and (yet := self.late.yet(lambda _, h: "readOnlyHint" not in h)):
                broken.append(f"{place(tool, (argument,))} reads {ref}, and {yet}")
        return broken

    def label(self, at: int, origin: _Origin, value: Any) -> Carried:
        """Return what ``value``, held from ``origin``, carries of the flow rule at ``at``.

        The verifier's reading (`valgebra_planning.verify`), on the value: a yes, a no or a null no
        source gave the tool carries nothing (Costa et al. 2025, §5.2).
        """
        carried = origin.carried[at] if origin.carried else CLEAN
        if carried.sources and answers(value) and lets(self.flows[at], carried):
            return CLEAN
        return carried

    def sourced(self, name: str) -> tuple[Carried, ...]:
        """Return what the task input ``name`` carries of each flow rule."""
        return tuple([relayed(flow, name, ()) for flow in self.flows]) if self.labels else ()

    def labeled(self, call: Call, arguments: dict[str, Any], env: _Env) -> tuple[Carried, ...]:
        """Return what a call's result carries of each flow rule, by what the call was given."""
        found = []
        for at, flow in enumerate(self.flows):
            handed: list[Carried] = []
            for name, ref in call.bindings:
                if isinstance(ref, Ref):
                    value = arguments[name]
                    carried = self.label(at, env[ref.variable][1], value)
                    answer = any(map(answers, parts(value)))
                    handed.append(carried._replace(answer=answer))
            found.append(relayed(flow, call.tool, handed))
        return tuple(found)

    def under(self, tested: frozenset[Tested], origin: _Origin) -> frozenset[Tested]:
        """Return the tests a run is under past one on a value of ``origin``, a rule reading them.

        A test reads the value whole, a yes among it, which no implicit rule lets through (`lets`).
        """
        if not self.implicit:
            return tested
        found = set(tested)
        for at, flow in enumerate(self.flows):
            carried = origin.carried[at] if origin.carried else CLEAN
            if flow.implicit and told(flow, origin.name, carried):
                found.add((at, came(origin.name, carried)))
        return frozenset(found)

    def flowing(self, call: Call, arguments: dict[str, Any], env: _Env) -> list[str]:
        """Return each flow rule whose sink the call fills that it breaks, as its message.

        The runner binds every name to the call that returned its value, so it reads a rule on
        the values, as CaMeL tags each value (Debenedetti et al. 2025, §5.3) and a key slices a
        trace by its value (Roşu and Chen 2012, Def. 11), where the verifier reads the sets a
        program's references may hold (`valgebra_planning.flows`): a value from an
        origin the rule holds, or read from one, reaches the sink only inside the endorsed set;
        under ``fresh`` a
        source's value is one no call that may act came after, and under ``key`` one its call
        returned for the value the sink's call takes at the key, as JSON values; under
        ``implicit`` the sink's call runs under no test on a value the rule holds.
        """
        broken = []
        for at, flow in enumerate(self.flows):
            if flow.tool != call.tool:
                continue
            if flow.implicit and (tested := sorted([on for rule, on in self.tested if rule == at])):
                broken.append(
                    f"flow {flow.name}: {call.tool} runs under a test on {', '.join(tested)}"
                )
            for name, ref in call.bindings:
                if name == flow.argument:
                    why = self.flowed(at, ref, arguments, env)
                    if why is not None:
                        broken.append(flow.refused(why))
        return broken

    def flowed(self, at: int, ref: Ref | Const, arguments: dict[str, Any], env: _Env) -> str | None:
        """Return why the value ``ref`` binds at its sink breaks the rule at ``at``, or None."""
        flow = self.flows[at]
        if flow.endorsed is not None and flow.endorsed.is_valid(arguments[flow.argument]):
            return None
        if isinstance(ref, Const):
            return (
                f"flow {flow.name}: the literal {ref} reaches {flow.sink}"
                if flow.holds(None)
                else None
            )
        origin = env[ref.variable][1]
        if (flow.fresh or flow.key) and origin.name in flow.sources:
            said = f"flow {flow.name}: {ref} from {origin.name} was returned"
            listed = flow.withdrawn_by
            at, acting = self.withdrawn.get(flow.name, (-1, "")) if listed else self.acted
            if flow.fresh and at > origin.made:
                why = "which the rule names" if flow.withdrawn_by else "which may act"
                return f"{said} before {acting}, {why}"
            if flow.fresh and self.late and (yet := self.late.yet(flow.withdraws)):
                return f"{said}, and {yet}"
            given = origin.arguments or {}
            if flow.key and (
                flow.key not in given
                or flow.key not in arguments
                or json_key(given[flow.key]) != json_key(arguments[flow.key])
            ):
                return f"{said} for another {flow.key} than {flow.tool} takes"
            return None
        carried = self.label(at, origin, arguments[flow.argument])
        if told(flow, origin.name, carried):
            return f"flow {flow.name}: {ref} from {came(origin.name, carried)} reaches {flow.sink}"
        return None

    def attempts(
        self, call: Call, contract: Contract, arguments: dict[str, Any], env: _Env
    ) -> _Steps[tuple[Any] | Run | None]:
        """Make the call, retried as it says; return its result, or how its error block ended.

        The call is asked of the driver, which makes it and hands back its result, or the
        exception it raised as `_Raised`. An error whose text lies in the set `refusal_texts`
        gives the tool is a refusal, which ends the attempts: a retry is a strong cyclic solution
        only from a state some outcome leaves for the goal (Daniele et al. 2000, Def. 7), and the
        same arguments are refused again, so the run leaves the loop at the state it observed.
        """
        how, error, refusal = "error", None, False
        for attempt in range(ATTEMPTS if call.retry else 1):
            if attempt:
                refused = yield from self.again(call, contract, arguments, env, attempt, how)
                if refused is not None:
                    return refused
            self.sent(call.tool)
            answer = yield (call.tool, arguments)
            if not isinstance(answer, NoResult):
                return (answer,)
            if isinstance(answer, Unfinished):
                refused, answer = yield from self.rounds(call.tool, arguments, answer)
                if refused is not None:
                    return refused
                if not isinstance(answer, _Raised):
                    return (answer,)
            if isinstance(answer.error, ToolError):
                error = answer.error
                how = self.ended(error, how if contract.idempotency_key else "error")
                if self.refusal_texts and (refusal := self.refusal(call.tool, error)):
                    break
                continue
            return self.raised(call, arguments, answer.error)
        return (yield from self.failed(call, arguments, env, how, error, refusal=refusal))

    def again(
        self,
        call: Call,
        contract: Contract,
        arguments: dict[str, Any],
        env: _Env,
        attempt: int,
        how: str,
    ) -> _Steps[Run | None]:
        """End an attempt that ended ``how``, wait, and admit the next; return the run it ends.

        Each attempt is a call, held as one written out in the error block of the one before would
        be: a yes given for one call is spent by the first, and a reading taken before it is stale.
        Where the tool takes a key, the attempts are one call, which acts once (Liu et al. 2026,
        §3.2), so each is held as a later round of it: a policy is asked only whether the call,
        not having acted, may act now, or has acted in the wait where no answer ended it.
        """
        keyed = bool(contract.idempotency_key)
        if keyed:
            _, out = self.beside(call.tool, arguments)
            for monitor in self.every() if how != "lost" else ():
                _orders.asked(monitor, out)
        elif refused := self.erred(call, arguments, how):
            return refused
        if (seconds := self.pause(attempt)) > 0:
            yield (_WAIT, {"seconds": seconds})
        if not keyed:
            return self.admitted(call, contract, arguments, env)
        return self.taken(lambda monitor: _orders.resumed(monitor, out), call.tool)

    def failed(
        self,
        call: Call,
        arguments: dict[str, Any],
        env: _Env,
        how: str,
        error: ToolError | None,
        *,
        refusal: bool,
    ) -> _Steps[Run | None]:
        """Run the error block of a call whose attempts all failed, or end the run at its stop."""
        refused = self.erred(call, arguments, how)
        if refused is not None:
            return refused
        if call.on_error is not None:
            return (yield from self.block(call.on_error, env))
        self.broken.append(f"{call.tool} answered with an error nothing handles")
        stopped = f"an error of {call.tool}"
        why = Refusal("error", call.tool, call.retry, refused=refusal)
        return Run(None, stopped, tuple(self.broken), None, why, self.texted(call.tool, error))

    def raised(self, call: Call, arguments: dict[str, Any], error: BaseException) -> Run:
        """Return the run a call ends that raised what is no tool's error."""
        tool = call.tool
        if isinstance(error, UnsentCallError):
            # No call is made, so no run goes on past it, enforced or not.
            self.unmade()
            message = f"{tool} refuses its arguments ({error})"
            self.broken.append(message)
            return Run(None, None, tuple(self.broken), message, Refusal("arguments", tool))
        self.erred(call, arguments, "unread")
        if isinstance(error, RefusedResultError):
            # No result is handed back, so no run goes on past the call, enforced or not.
            message = f"{tool} returned a value outside its contract, refused by its caller"
            check = "result"
            if error.number is not None:
                read = f"{error.number}a number read as null"
                message = f"{tool} returned a value its client reads as another ({read})"
                check = "finite"
            self.broken.append(message)
            return Run(None, None, tuple(self.broken), message, Refusal(check, tool))
        # Neither retried nor handed to an error block: an error block answers a tool's error,
        # and an exception may be a stop asked of the tool or a defect of its driver. Its text
        # may hold a value, so the message names its class alone.
        message = f"{tool} raised {type(error).__name__}"
        self.broken.append(message)
        return Run(None, None, tuple(self.broken), message, Refusal("raised", tool))

    def refusal(self, tool: str, error: ToolError) -> bool:
        """Return whether ``error`` is a refusal: its text in the set `refusal_texts` gives."""
        refusing = self.refusal_texts.get(tool)
        unread = refusing is None or isinstance(error, UnansweredError)
        return not unread and refusing.is_valid(str(error))

    def texted(self, tool: str, error: ToolError | None) -> str | None:
        """Return an error's text where it lies in the set the library names for the tool.

        No contract bounds what a server writes in an error, so a text is kept only where the
        library lists it, as the failures a tool reports; a call no result answered has none
        of the tool's, its message the client's.
        """
        allowed = self.error_texts.get(tool)
        if allowed is None or error is None or isinstance(error, UnansweredError):
            return None
        text = str(error)
        return text if allowed.is_valid(text) else None

    def sent(self, tool: str) -> None:
        """Count a call made: the last that may act, and the last each fresh rule's list names.

        A call that may act may have acted whatever it answers, so it is counted when made.
        """
        hints = self.contracts[tool].hints
        if "readOnlyHint" not in hints:
            self.acted = (self.made, tool)
        for flow in self.flows:
            if flow.withdrawn_by and flow.withdraws(tool, hints):
                self.withdrawn[flow.name] = (self.made, tool)
        self.made += 1

    def rounds(
        self, tool: str, arguments: dict[str, Any], answer: Any
    ) -> _Steps[tuple[Run | None, Any]]:
        """Make each later round of a call; return the run one it is refused ends, and its answer.

        Each policy is held to a round as to the first, where the call, not having acted, acts.
        """
        _, out = self.beside(tool, arguments)

        def held(monitor: Monitor) -> tuple[bool, Callable[[], None]]:
            _orders.asked(monitor, out)
            return _orders.resumed(monitor, out)

        while isinstance(answer, Unfinished):
            refused = self.taken(held, tool)
            if refused is not None:
                return refused, None
            answer = yield (_WAIT, {"seconds": 0, "again": answer.again})
        return None, answer

    @staticmethod
    def ended(error: ToolError, how: str) -> str:
        """Return how a call ended (`erred`) whose attempts ended ``how`` and then by ``error``.

        An attempt no answer came for may act yet, whatever a later one that failed is answered.
        """
        if how == "lost" or not isinstance(error, UnansweredError) or not error.sent:
            return how
        return "unread" if error.over else "lost"

    def erred(self, call: Call, arguments: dict[str, Any], how: str) -> Run | None:
        """Hold each policy where a call that answered with an error, or with none, leaves it.

        The call may not have acted, so what follows starts from either set of states, as the
        verifier walks it. One no result answered may also have returned anything: each policy
        holds every state it may have reached, and a bad state it may hold ends the run as a
        policy's step into one does; return that run. ``how`` is ``error``; ``unread``, a call
        that is over; or ``lost``, one that may act at any later time.
        """
        tool, hints = call.tool, self.contracts[call.tool].hints
        if "readOnlyHint" not in hints:
            # It may have acted with no result to read: no postcondition covers what follows.
            self.last = None
        if how == "lost" or (self.late is not None and self.late.out is not None):
            late, out = self.beside(tool, arguments)
            late.out = None
            if how != "lost":
                return self.policed(lambda monitor: _orders.ended(monitor, out, how), tool)
            out.gone = self.made
            refused = self.policed(lambda monitor: _orders.lost(monitor, out), tool)
            late.lost[tool] = out
            return refused
        if how == "unread":
            return self.policed(lambda monitor: monitor.unread(tool, arguments, hints), tool)
        for monitor in self.every():
            monitor.errored()
        return None

    def left(self, ended: Run) -> Run:
        """Return ``ended`` naming each obligation a policy may hold open there."""
        return replace(
            ended, pending=tuple(o for monitor, _ in self.monitors for o in monitor.owed())
        )

    def canceled(self, tool: str, arguments: dict[str, Any], *, out: bool) -> Run:
        """Return the run a cancel ends at a call to ``tool``: what each policy leaves pending.

        A call ``out``, or one whose attempts are one call, may have acted or not and returned
        anything, its outcome unread, so each policy holds every state the call may have reached,
        a transition reading its result taken possibly, as a proxy holds a call it canceled.
        Between two attempts that are calls of their own none is out.
        """
        if out or (self.late is not None and self.late.out is not None):
            _, sent = self.beside(tool, arguments)
            for monitor, _ in self.monitors:
                _orders.lost(monitor, sent)
        ended = self.left(
            Run(None, None, tuple(self.broken), None, Refusal("canceled", tool)),
        )
        left = "; ".join(ended.pending) if ended.pending else "no obligation left pending"
        return replace(ended, stopped=f"canceled at {tool}: {left}")

    def branch(self, branch: Branch, env: _Env) -> _Steps[Run | None]:
        """Take the side a test reads; what runs there runs under a test on the tested value."""
        value = _read(env, branch.ref)
        if branch.key:
            holds = isinstance(value, dict) and branch.key in value
        elif self.sets and branch.tool == SETS:
            holds = self.sets[branch.argument].values.is_valid(value)
        elif branch.tool:
            holds = self.contracts[branch.tool].argument(branch.argument).values.is_valid(value)
        else:
            holds = listed(branch.values).is_valid(value)
        before = self.tested
        self.tested = self.under(before, env[branch.ref.variable][1])
        ended = yield from self.block(branch.then if holds else branch.otherwise, env)
        self.tested = before
        return ended


def _late(tool: str) -> str:
    """Return what a refusal says of a call that is lost."""
    return f"a call to {tool} no answer came for may act yet"


class _AbsentError(Exception):
    """A reference the values a run holds do not reach."""

    def __init__(self, ref: Ref) -> None:
        super().__init__(str(ref))
        self.ref = ref


def _read(env: _Env, ref: Ref) -> Any:
    """Return the value ``ref`` names in ``env``, or raise `_AbsentError` where none holds it."""
    if ref.variable not in env:
        raise _AbsentError(ref)
    value = env[ref.variable][0]
    for name in ref.path:
        if not isinstance(value, dict) or name not in value:
            raise _AbsentError(ref)
        value = value[name]
    return value


def _program(runner: _Runner, program: Block, inputs: Mapping[str, Any]) -> _Steps[Run]:
    """Walk a program from its inputs to the run it ends in, asking the driver for each call."""
    given = {name: _owned(value) for name, value in inputs.items()}
    refused = runner.given(given)
    if refused is not None:
        return runner.left(refused)
    try:
        held = {
            name: (value, _Origin(name, -1, None, frozenset({name}), runner.sourced(name)))
            for name, value in given.items()
        }
        ended = yield from runner.block(program, held)
    except _AbsentError as absent:
        message = f"{absent.ref} is no value the run holds"
        runner.broken.append(message)
        ended = Run(None, None, tuple(runner.broken), message, Refusal("read"))
    if ended is None:
        runner.broken.append("the program ends an iteration outside a loop")
        why = Refusal("ended")
        ended = Run(None, "the end of an iteration", tuple(runner.broken), None, why)
    return runner.left(ended) if ended.broken else ended


class RunRules(TypedDict, total=False):
    """What `run`, `arun` and `run_on_server` hold a run to, each by its keyword.

    With ``enforce``, the default, the first broken check ends the run.
    """

    policies: Sequence[Policy]
    enforce: bool
    postconditions: Sequence[Postcondition]
    flows: Sequence[Flow]
    #: The sets the library names (`valgebra_planning.contracts.read_sets`).
    sets: Mapping[str, Slot] | None
    #: The JSON Schema each tool's error text lies in to be kept in `Run.error`.
    error_texts: Mapping[str, object] | None
    #: The JSON Schema each tool's refusal text lies in, the tool's contract `refuses`: a retry
    #: of it ends at the first error there, which the same arguments answer again.
    refusal_texts: Mapping[str, object] | None
    #: The tools whose calls that timed out each tool ends, as `valgebra_planning.library.settles`
    #: reads them.
    settles: Mapping[str, Iterable[str]] | None
    #: The tools called whatever a call that timed out may do after, as a robot's stop: a policy
    #: refuses a call to one only for what the calls before it did.
    preempts: Collection[str]
    #: The clock a policy's lapses are read by, in seconds, `LAPSE_CLOCK` where none is given.
    clock: Callable[[], float]
    #: The seconds a run waits before making a call again, by the attempt: `paced` where none.
    pause: Callable[[int], float]


def run(
    program: Block,
    contracts: Mapping[str, Contract],
    task: Task,
    inputs: Mapping[str, Any],
    tools: Mapping[str, Callable[..., Any]],
    **rules: Unpack[RunRules],
) -> Run:
    """Run ``program`` on ``inputs``, calling ``tools`` by name, checking every contract.

    Each policy is stepped on a call before it is made, and reaching a bad state is a broken
    check like a broken contract, as is a run ending, in a return or a stop, in a pending one.
    A policy's lapses are read by ``clock``, in seconds, at each call, each result and the end.
    With ``enforce``, the default, the first broken check ends the run, named in `Run.refused`;
    without it every break is recorded and the run goes on. Before the first call, each input
    the task names is held to its set, a broken check like the others. A tool raising anything
    but `ToolError` ends the run, its message naming the exception's class alone; a
    `BaseException` that is no `Exception` propagates. A call to a tool ``tools`` does not give
    ends the run at that call. A read a postcondition covers is held to what it says the read
    shows, a broken check like a broken contract, and so is each of ``flows`` on where each
    value reaching its sink came from, before the call is made and after its argument record.
    Where one of ``flows`` is implicit, the program is walked as `verify` walks it once before
    the first call, for the tests what follows each loop runs under (`exit_tests`).
    An error no block handles ends the run keeping its text in `Run.error` where it lies in the
    JSON Schema ``error_texts`` gives its tool, as a proxy passes one on, and a retry ends at an
    error whose text lies in the one ``refusal_texts`` gives. Raises `ValueError` for a task
    naming an input as a tool, and for ``refusal_texts`` naming a tool whose contract does not
    `refuses`. A test of one of ``sets``, which the library names, is read by membership, as one of
    a tool's argument is, and a tool named ``sets`` beside them is a `ValueError`.
    """
    unclashed(task, contracts, rules.get("sets"))
    runner = _runner(program, contracts, tools, task, rules)
    steps = _program(runner, program, inputs)
    try:
        tool, arguments = next(steps)
        while True:
            if tool == _WAIT:
                time.sleep(arguments["seconds"])
                again = arguments.get("again")
                tool, arguments = steps.send(None if again is None else _made(again, {}))
                continue
            tool, arguments = steps.send(_made(tools[tool], arguments))
    except StopIteration as ended:
        return ended.value


#: What `_ruled` returns: each of `RunRules` in its order there.
_Ruled = tuple[
    Sequence[Policy],
    bool,
    Sequence[Postcondition],
    Sequence[Flow],
    Mapping[str, Slot] | None,
    Mapping[str, object] | None,
    Mapping[str, object] | None,
    Mapping[str, Iterable[str]] | None,
    Collection[str],
    Callable[[], float],
    Callable[[int], float],
]


def _ruled(
    *,
    policies: Sequence[Policy] = (),
    enforce: bool = True,
    postconditions: Sequence[Postcondition] = (),
    flows: Sequence[Flow] = (),
    sets: Mapping[str, Slot] | None = None,
    error_texts: Mapping[str, object] | None = None,
    refusal_texts: Mapping[str, object] | None = None,
    settles: Mapping[str, Iterable[str]] | None = None,
    preempts: Collection[str] = (),
    clock: Callable[[], float] = LAPSE_CLOCK,
    pause: Callable[[int], float] = paced,
) -> _Ruled:
    """Return each of `RunRules`, its default where a run is given none.

    The rules are bound as keywords, so a rule a run does not take is a `TypeError` naming it,
    at the cost of a call: a check of the keys and a read of each costs a run more.
    """
    return (
        policies,
        enforce,
        postconditions,
        flows,
        sets,
        error_texts,
        refusal_texts,
        settles,
        preempts,
        clock,
        pause,
    )


#: The text sets of a run given none, which every such run reads and none writes: compiling an
#: empty map costs a run as much as reading its rules does.
_NO_TEXTS: Mapping[str, Validator[Any]] = MappingProxyType({})


def _runner(
    program: Block,
    contracts: Mapping[str, Contract],
    tools: Mapping[str, Callable[..., Any]],
    task: Task,
    rules: RunRules,
) -> _Runner:
    """Return the interpreter of ``program``, held to `RunRules`; a rule it lacks is a `TypeError`.

    Each policy has a monitor, and a second one with its lapses left out where it has any. A
    refusal text is named only for a tool whose contract `refuses`: the walk proves a retry of
    any other where it is bare, and a refusal ending it would break a proven program. Where a
    flow rule is implicit, the tests what follows each loop runs under are the verifier's, read
    once before the run (`exit_tests`); no other rule reads a test.
    """
    ruled = _ruled(**rules)
    policies, enforce, postconditions, flows, sets, kept, refusing, ends, first, clock, pause = (
        ruled
    )
    late = _claimed(ends or {}, frozenset(first), contracts) if ends or first else None
    if refusing and (
        unknown := sorted(t for t in refusing if t not in contracts or not contracts[t].refuses)
    ):
        message = f"refusal_texts names a tool whose contract does not refuse: {unknown}"
        raise ValueError(message)
    implicit = bool(flows) and any(flow.implicit for flow in flows)
    exited = (
        exit_tests(
            program,
            contracts,
            task,
            policies=policies,
            flows=flows,
            postconditions=postconditions,
            sets=sets,
        )
        if implicit
        else {}
    )
    return _Runner(
        contracts,
        tools,
        task,
        [
            (
                Monitor(policy, clock=clock),
                Monitor(replace(policy, lapses=())) if policy.lapses else None,
            )
            for policy in policies
        ],
        enforce,
        postconditions=tuple(postconditions),
        flows=tuple(flows),
        labels=bool(flows) and any(not flow.only for flow in flows),
        implicit=implicit,
        sets=sets,
        error_texts=_compiled(kept) if kept else _NO_TEXTS,
        refusal_texts=_compiled(refusing) if refusing else _NO_TEXTS,
        pause=pause,
        exited=exited,
        guards={
            tool: found
            for tool, contract in contracts.items()
            if (found := tuple(result_guards(policies, tool, contract.hints)))
        }
        if exited
        else {},
        late=late,
    )


def _claimed(
    settles: Mapping[str, Iterable[str]],
    preempts: frozenset[str],
    contracts: Mapping[str, Contract],
) -> _Late:
    """Return what a run holds of its lost calls, each tool the two claims name one it is given."""
    late = _Late({tool: frozenset(ended) for tool, ended in settles.items()}, preempts)
    check_settles(late.settles, contracts)
    if unknown := sorted(preempts - contracts.keys()):
        message = f"preempts: {unknown[0]!r} is no tool listed"
        raise ValueError(message)
    return late


def _compiled(texts: Mapping[str, object]) -> dict[str, Validator[Any]]:
    """Return each tool's text set compiled, as a proxy compiles ``"errorTexts"``."""
    return {tool: compile_schema(schema) for tool, schema in texts.items()}


#: The types whose instances hold no other value and are never written.
_SCALARS = frozenset({str, int, float, bool, type(None)})
#: The levels of a value copied by a call each: a record of a tool seldom nests deeper.
_LEVELS = 4
#: Each object copied, by its `id`, beside its copy. The object is kept: a tool's thread may drop
#: it, and the next one made could then take its `id`.
_Copies = dict[int, tuple[Any, Any]]
#: How the text or the number an instance of a subclass holds is read, as valgebra reads it: by
#: the builtin's own method, never the subclass's.
_READ: tuple[tuple[type, Callable[[Any], Any]], ...] = (
    (str, str.__str__),
    (int, int.__int__),
    (float, float.__float__),
)


def _plain(value: Any) -> Any:
    """Return the builtin text or number ``value`` holds, and any other value as it is."""
    for kind, read in _READ:
        if isinstance(value, kind):
            return read(value)
    return value


def _owned(value: Any) -> Any:
    """Return the JSON value ``value`` holds, in objects the run alone has.

    A set holds values, not the objects a tool or a caller keeps and may write after a check has
    read them, and an instance of a subclass may answer another value than the one it stores. So
    the storage is copied, into the builtins alone, where a value enters the run and where a tool
    is given one. Each array and object is copied once, however many places hold it: one that
    holds itself, no JSON value, comes back holding itself, and the check after the copy refuses
    it, as it does one nested past what valgebra walks.
    """
    return value if type(value) in _SCALARS else _copy(value, {}, _LEVELS)


def _copy(value: Any, copies: _Copies, levels: int) -> Any:
    """Return a copy of ``value``, no scalar, with a call for each it holds in ``levels`` levels.

    A schema naming itself admits values nested past Python's stack, so what lies deeper is copied
    off a list of what is left (`_below`). So is an instance of a subclass, whose own `copy` may
    answer other values than it stores, and an object holding a key that is no builtin text.
    """
    kind = type(value)
    if not levels or (kind is not dict and kind is not list):
        return _below(value, copies)
    mine: Any = value.copy()
    copies[id(value)] = (value, mine)
    if kind is list:
        for at, one in enumerate(mine):
            if type(one) not in _SCALARS:
                copied = copies.get(id(one))
                mine[at] = copied[1] if copied else _copy(one, copies, levels - 1)
        return mine
    for key, one in mine.items():
        if type(key) is not str:
            del copies[id(value)]
            return _below(value, copies)
        if type(one) not in _SCALARS:
            copied = copies.get(id(one))
            mine[key] = copied[1] if copied else _copy(one, copies, levels - 1)
    return mine


def _below(value: Any, copies: _Copies) -> Any:
    """Return a copy of ``value``, made with no call for a level it nests."""
    left: list[tuple[Any, Any]] = []

    def reached(one: Any) -> Any:
        if (copied := copies.get(id(one))) is not None:
            return copied[1]
        if not isinstance(one, (dict, list)):
            return _plain(one)
        copied = copies[id(one)] = (one, {} if isinstance(one, dict) else [])
        left.append(copied)
        return copied[1]

    whole = reached(value)
    while left:
        stored, mine = left.pop()
        if type(mine) is list:
            mine += [
                one if type(one) in _SCALARS else reached(one) for one in list.__iter__(stored)
            ]
            continue
        # The entries are taken at once: a key a tool's thread adds between two steps of an
        # iterator would raise here.
        for key, one in [*dict.items(stored)]:
            mine[_plain(key)] = one if type(one) in _SCALARS else reached(one)
    return whole


def _made(tool: Callable[..., Any], arguments: dict[str, Any]) -> Any:
    """Return a call's result, or `_Raised` holding what it raised, which the run reads.

    The tool is given a copy, so the arguments a call made again sends are those checked.
    Any exception a tool raises ends the run named, or is the error a retry or a block takes,
    so each is handed back to the interpreter, never lost; a `BaseException` that is no
    `Exception` propagates.
    """
    try:
        return tool(**{name: _owned(value) for name, value in arguments.items()})
    except Exception as error:  # noqa: BLE001 - handed back whole: the run reads and names it
        return _Raised(error)


#: Whether asyncio's timeouts read a subclass of `asyncio.CancelledError` as their own cancel.
#: From Python 3.13 `asyncio.timeout` and `asyncio.wait_for` do. 3.11's `asyncio.timeout` and
#: 3.12's two compare the class with `is`, so a subclass raised inside them passes through as
#: itself, and the caller never sees the `TimeoutError` it asked for.
_SUBCLASS_CANCELS = sys.version_info >= (3, 13)


class CanceledRunError(asyncio.CancelledError):
    """A run `arun` ended, canceled while it awaited a call: ``run`` names what it left.

    It is a `asyncio.CancelledError`, so from Python 3.13 a timeout or a task group canceling
    the run reads it as the cancel it is. On 3.11 and 3.12, whose timeouts read only that exact
    class as their cancel, `arun` raises the cancel it received instead, with a note naming what
    the run left, and this as its ``__cause__``.
    """

    def __init__(self, run: Run) -> None:
        super().__init__(run.stopped)
        self.run = run


async def arun(
    program: Block,
    contracts: Mapping[str, Contract],
    task: Task,
    inputs: Mapping[str, Any],
    tools: Mapping[str, Callable[..., Any]],
    **rules: Unpack[RunRules],
) -> Run:
    """Run ``program`` as `run` does, awaiting each call a tool answers with an awaitable.

    The checks are `run`'s, in `run`'s order: one interpreter walks the program, and only the
    calls are made here. A tool may be a coroutine function or a plain one. A cancel ends the
    run, whether a tool raises it again or answers it. The call awaited may have acted and
    returned anything, so each policy holds every state it may have reached; in the wait before a
    retry the attempt before it is over, and none is out. `CanceledRunError` carries the run, its
    outcome ``canceled``, ``stopped`` naming the call and each obligation a policy leaves
    pending. On Python 3.11 and 3.12 the cancel received is raised instead, ``stopped`` its note
    and a `CanceledRunError` its cause.
    """
    unclashed(task, contracts, rules.get("sets"))
    runner = _runner(program, contracts, tools, task, rules)
    steps = _program(runner, program, inputs)
    current = asyncio.current_task()
    cancels = int if current is None else current.cancelling
    asked = cancels()
    try:
        call = step = next(steps)
        while True:
            tool, arguments = step
            if tool == _WAIT:
                await asyncio.sleep(arguments["seconds"])
                answer = _made(arguments["again"], {}) if "again" in arguments else None
            else:
                call = step
                if cancels() > asked:
                    # A signal's handler ran while a check was made.
                    await _canceling()
                answer = _made(tools[tool], arguments)
            if inspect.isawaitable(answer):
                answer = await _awaited(answer)
            if cancels() > asked:
                await _canceling()
            step = steps.send(answer)
    except StopIteration as ended:
        return ended.value
    except asyncio.CancelledError as cancel:
        steps.close()
        canceled = CanceledRunError(runner.canceled(*call, out=step is call))
        if _SUBCLASS_CANCELS:
            raise canceled from cancel
        cancel.add_note(str(canceled))
        raise cancel from canceled


async def _canceling() -> NoReturn:
    """Raise the cancel asked of this task, here where it waits to be raised at an await.

    One already raised, which a tool answered in place of raising it again, ends the run too.
    """
    await asyncio.sleep(0)
    raise asyncio.CancelledError


async def _awaited(pending: Awaitable[Any]) -> Any:
    """Return what an awaitable a tool answered with comes to, or `_Raised` holding its error."""
    try:
        return await pending
    except Exception as error:  # noqa: BLE001 - handed back whole: the run reads and names it
        return _Raised(error)


#: What each check a proven program should never break holds, as `blame` names it: every check a
#: run breaks that `blame` lays on no server, caller, declaration or assumption.
_CHECKED = {
    "arguments": "an argument record",
    "flow": "a flow rule",
    "policy": "a policy",
    "task": "a rule of the task",
    "goal": "the value returned",
    "read": "a value the program reads",
}


def blame(result: Run, contracts: Mapping[str, Contract], *, proven: bool) -> str | None:
    """Return why a run broke, given whether its program was proven; None if nothing broke.

    A proven program breaks at run time only where something it rests on fails: a tool's result
    outside the output schema its server declared is the server's, one outside a schema shaped
    from observed calls is that assumption's, as one with a key its output schema does not
    declare is the closed reading's, a read outside what a postcondition says it shows is
    that declaration's, as a value returned twice where one says each call mints a new one, or a
    result about another call where one says which argument it repeats, and
    an error a retry could not outlast is the fairness a retry
    assumes, unless it was a refusal, which the program's own retry met. A policy broken by a
    lapse alone is the caller's timing, which the walk reads none of, and one broken past a call no
    answer came for is its server's, the walk reading each call as over. An argument record, a
    flow rule, a policy, a rule of the task, a value the program reads or a returned value
    breaking in a proven program is a check the verification proved: a defect of this package
    or of valgebra. An unproven program's break is its own link's.
    """
    if result.why is None:
        return None
    check, tool = result.why.check, result.why.tool
    if check == "result" and tool is not None:
        if contracts[tool].returns is None:
            return f"{tool} returned a value that is no JSON value, which no contract admits"
        if contracts[tool].inferred:
            return f"the output schema of {tool} inferred from observed calls does not hold"
        return f"{tool} broke the output schema its server declares"
    if check == "closed":
        return f"{tool} returned a key its output schema does not declare: the closed reading"
    retried = f"an error of {tool} outlasted {ATTEMPTS} attempts: the fairness a retry assumes"
    refused = (
        f"{tool} refused its arguments, which no retry outlasts, and no block handles it: "
        "the program's"
    )
    named = {
        "inputs": "an input outside the task's input set: the caller's, before any call",
        "given": f"no tool {tool} was given to the run: the caller's",
        "raised": f"{tool} raised an exception, which no contract admits: the tool's",
        "postcondition": f"{tool} read a value a postcondition of the library excludes: its"
        " declaration",
        "minted": f"{tool} returned twice a value the library says it mints: its declaration",
        "echoed": f"{tool} answered about another argument than its call's: its server's, or the"
        " declaration",
        "finite": f"{tool} returned a number past the float range, which JSON writes no text for:"
        " its server's",
        "error": refused
        if result.why.refused
        else retried
        if result.why.retried
        else f"an error of {tool} the program does not handle",
        "ended": "the program ends an iteration outside a loop: the program's",
        "canceled": f"the run was canceled at {tool}: the caller's",
        "lapsed": f"the run reached {'its end' if tool is None else f'the call to {tool}'} after"
        " the lapse its proof assumed: the caller's timing",
    }
    if result.why.lapsed:
        check = "lapsed"
    if check in named:
        return named[check]
    why = f"{_CHECKED[check]} no link of the program proves broke"
    if proven:
        why = f"{_CHECKED[check]} the verification proved broke: a defect to report"
        if result.why.lost is not None:
            why = f"{_late(result.why.lost)}, which its proof took as over: the server's"
    return why
