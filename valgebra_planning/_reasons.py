"""Why a search found no program: the bound, and what keeps the goal out of its reach.

`_reason` claims no program only of those the search writes. It names each argument a tool the
goal needs takes that only a tested input fills, what meets the goal past the search's tests and
levels (`_past_the_search`), and whether no path returns at any bound (`_never`).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

from valgebra_planning._distance import NEVER
from valgebra_planning._reach import _awaited, _callable, _feeding, _meets
from valgebra_planning._search import (
    MAX_BINDINGS,
    _deciding,
    _Ending,
    _endorsing,
    _guard_tests,
    _recorded,
    _Search,
    _State,
    _telling,
)
from valgebra_planning._valgebra import Validator, compile_schema, complement, intersection
from valgebra_planning.contracts import (
    RESULT_DEPTH,
    Contract,
    Slot,
    Task,
    apart,
    declared_slot,
    inside,
    is_record,
    item_slots,
    record_of,
)
from valgebra_planning.flows import Flow
from valgebra_planning.mining import SlotKey, Types
from valgebra_planning.policy import Policy, _taken
from valgebra_planning.program import (
    Block,
    Branch,
    Call,
    Const,
    For,
    Ref,
    member,
    place,
    sided,
)
from valgebra_planning.verify import Verification


def _spent(searches: Sequence[_Search]) -> str:
    """Return why a search that expanded every state it may found no program: what it sought."""
    spent = next(one for one in searches if one.expanded == one.most)
    bound, weak = cast("tuple[int, bool]", spent.seeking or searches[0].seeking)
    return (
        f"no program found in the {spent.expanded:,} states the search may expand, spent seeking a "
        f"{'weak' if weak else 'strong'} program of at most {bound} calls and tests a path: "
        "whether one exists is not known; a larger `expand`, a smaller `depth` or fewer tools "
        "may find one"
    )


def _unreturned(verification: Verification) -> str:
    """Return what the reason says of a program no return of which valgebra proves reached.

    Its first return valgebra proves no value reaches is named, else its first it proves
    neither of, with the references a test on the way narrowed.
    """
    notes = [
        *(
            (note, "valgebra proves no value meets")
            for note in verification.unreached
            if not note.stops
        ),
        *(
            (note, "valgebra proves neither some value meets nor none does")
            for note in verification.unproven
        ),
    ]
    note, proves = notes[0]
    return (
        f"; one it writes returns {note.returned} past the tests of "
        f"{', '.join(note.tested)}, which {proves}"
    )


def _reason(
    cut: int,
    depth: int,
    contracts: Mapping[str, Contract],
    task: Task,
    mattering: frozenset[str],
    listed: Mapping[str, Contract],
    *,
    weak: bool,
    never: bool,
    policies: Sequence[Policy],
    sets: Mapping[str, Slot] | None = None,
    flows: Sequence[Flow] = (),
    unreturned: Verification | None = None,
) -> str:
    """Return why a search found no program: the bound, and what keeps the goal out of reach.

    It claims no program only of those the search writes, and no strong one where ``weak`` is
    not asked: a planner may say no weak solution exists where its search is complete (Cimatti
    et al. 2003, Thm. 3.8), and this one writes no loop, no constant the task does not fix and
    no read past the levels it reads, so a program the critic proves may lie outside it.

    Beside the bound, it names each required argument of a tool of ``listed`` the goal needs
    (`_needed`), callable or not, that only a tested input fills. Then it names those of a tool
    only a policy names, callable or not where the policy goes on by its call (`_awaited`), and
    how the task may give one it holds no value for, and each flow rule that holds every value an
    argument may take (`_held_back`). Then it names each
    optional argument a policy's guard waits for that nothing gives (`_unnamed_options`), and each
    result field that meets the
    goal and lies outside it and lists no members, which the search tests into the goal on none
    (`_Search.observed`). A field that meets the goal past the levels of a result the search reads,
    or in a value that may be no object, is one a program may read and the search does not
    (`_beyond`): a program reaching the goal through it exists past what the search writes, so the
    reason names it and says so.

    Where the weak search wrote a program no return of which valgebra proves reached
    (``unreturned``), it claims none of those it writes returns on an execution valgebra
    proves, and names one's return and whether valgebra proves no value meets the tests on the
    way to it or leaves that open. A tool whose result feeds the goal and valgebra proves
    empty is named last (`Contract.empty`).

    Where the count of steps to a return is none from the start on every pass (``never``,
    `_never`), no path the search writes returns at any bound, so the reason says no deeper
    search finds one whether the bound cut a path or not, and reads no binding.
    """
    none = f"no {'' if weak else 'strong '}program the search writes"
    if unreturned is not None:
        none += " returns on an execution valgebra proves"
    if never:
        reason = f"{none}: no path it writes returns at any bound, so no deeper search finds one"
    elif cut:
        reason = (
            f"{none} within the bound of {depth} calls and tests, which cut paths short of the "
            "goal: whether a deeper search finds one is not known"
        )
    else:
        reason = (
            f"{none}: no path reached the bound of {depth}, so no deeper search finds one from "
            f"the first {MAX_BINDINGS} bindings of each call the search tries"
        )
    if unreturned is not None:
        reason += _unreturned(unreturned)
    needed = _needed(listed, task)
    sourceless = _sourceless(listed, task, needed)
    if tested := [name for name, met in sourceless if met]:
        reason += (
            f"; no tool's result guarantees a value for {', '.join(tested)}, which a task "
            "input fills only under a test"
        )
    if unmet := [name for name, met in sourceless if not met]:
        opening = "nor for" if tested else "no tool's result guarantees a value for"
        reason += f"; {opening} {', '.join(unmet)}, which no value the task holds meets"
    # A tool nothing can call is no longer among the contracts, and the one a policy waits for.
    awaited = _feeding_them(listed, task, _awaited(policies, listed))
    named = (frozenset(contracts) | awaited) - mattering - needed
    beside = _sourceless(listed, task, named)
    if beside:
        opening = "nor for" if sourceless else "no tool's result guarantees a value for"
        reason += (
            f"; {opening} {', '.join(name for name, _ in beside)}, of tools only a policy names, "
            "whose results lead to no goal"
        )
    if missing := [name for name, met in (*sourceless, *beside) if not met]:
        reason += (
            f"; the task may fix {missing[0]} among its `constants`, or take an input that fills it"
        )
    reason += _held_back(listed, task, flows, mattering, sets)
    reason += _unnamed_options(listed, task, policies, needed)
    return reason + _past_the_search(contracts, task, mattering, listed, policies, sets or {})


def _unsettled(settlers: Sequence[_Ending]) -> str:
    """Return the clause of a reason naming each policy that kept a path from stopping.

    A path ends only where no policy holds an obligation open, and the search of ``settlers``, if
    one was made, found no calls that settle it from there (`_Search.stopping`).
    """
    return "".join(
        f"; policy {settler.policies[at].name} holds {' or '.join(sorted(states))} where a path "
        "would stop, and no calls the search writes settle it"
        for settler in settlers
        for at, states in sorted(settler.owed.items())
    )


def _held_back(
    listed: Mapping[str, Contract],
    task: Task,
    flows: Sequence[Flow],
    mattering: frozenset[str],
    sets: Mapping[str, Slot] | None,
) -> str:
    """Return the clauses naming each flow rule that refuses every value its sink may take.

    A value is one of an input or of a tool's result whose set meets the argument, a field a key
    test opens among them. One the search tests into the set the rule endorses is not refused
    (`_endorsing`), so the clause says of a rule endorsing a set why no test puts a value there. A
    sink a call may leave out, or one the task fixes, keeps no call from being made.
    """
    said = ""
    fixed = {(tool, argument) for tool, argument, _ in task.constants}
    slots = [slot for held in task.held.values() for slot in held]
    for contract in listed.values():
        slots += contract.returned()
    for flow in flows:
        if flow.tool not in mattering or (flow.tool, flow.argument) in fixed:
            continue
        sink = listed[flow.tool].argument(flow.argument)
        taken = sink.values
        # The tool's own result is had past a call of it alone, which takes one of the others.
        given = [s for s in slots if s.tool != flow.tool and _meets(s.values, taken)]
        if not sink.required or not all(flow.holds(slot.tool) for slot in given):
            continue
        why = ""
        if flow.endorsed is not None:
            if _endorsing(listed, (flow,), sets) or inside(taken, flow.endorsed) == "subset":
                continue
            why = (
                ", and the call under a test of it"
                if flow.implicit
                else " outside its endorsed set, which no test names: name it in `sets.json`"
            )
        names = ", ".join(sorted({place(slot.tool, slot.path) for slot in given}))
        said += f"; flow {flow.name} refuses {flow.sink} all it may take, {names}{why}"
    return said


def _typed_apart(listed: Mapping[str, Contract], task: Task, types: Types | None) -> str:
    """Return the clauses naming each argument mined types part from all whose set fits it.

    Two slots no call showed one value in are of two types, so a log whose agent rounded what it
    read before it passed it on parts a distance measured from a distance reached for.
    """
    if types is None:
        return ""
    said = ""
    fixed = {(tool, argument) for tool, argument, _ in task.constants}
    sources: list[tuple[SlotKey, str, Validator[Any]]] = [
        (("input", name, one.path), str(Ref(name, one.path)), one.values)
        for name, slots in task.held.items()
        for one in slots
    ]
    sources += [
        (("result", name, one.path), place(name, one.path), one.values)
        for name, contract in listed.items()
        for one in contract.returned()
    ]
    for name in sorted(_needed(listed, task)):
        for argument in listed[name].arguments:
            target: SlotKey = ("argument", name, argument.path)
            if not argument.required or (name, argument.path[0]) in fixed:
                continue
            fitting = [one for one in sources if _meets(one[2], argument.values)]
            if fitting and not any(types.agree(one[0], target) for one in fitting):
                names = ", ".join(sorted(one[1] for one in fitting))
                said += (
                    f"; the calls seen show no value of {names} passed to "
                    f"{place(name, argument.path)}, so the `types` mined from them part the two: a "
                    "call passing one on as it was read joins them"
                )
    return said


def _unnamed_options(
    listed: Mapping[str, Contract],
    task: Task,
    policies: Sequence[Policy],
    needed: frozenset[str],
) -> str:
    """Return the clauses naming each optional argument a guard waits for that nothing gives.

    The search leaves an optional argument out where the task fixes it nowhere and no input the
    task reads fills it, so a guard requiring one, as a yes asked about the pick, is met by no call
    it writes.
    """
    said = ""
    fixed = {(tool, argument) for tool, argument, _ in task.constants}
    read = [slot.values for name in sorted(task.reads) for slot in task.held[name]]
    named = set()
    for policy in policies:
        for step in policy.transitions:
            contract = listed.get(step.tool)
            if contract is None:
                continue
            if not any(
                _refused(policy, step.source, listed[name])
                and not _refused(policy, step.target, listed[name])
                for name in needed
            ):
                continue
            for slot in contract.arguments:
                key = slot.path[0]
                lacking = complement(compile_schema({"required": [key]}))
                if (
                    slot.required
                    or (step.tool, key) in fixed
                    or (policy.name, step.tool, key) in named
                    or any(one.relation_to(slot.values) == "subset" for one in read)
                    or not apart(intersection(contract.accepts, lacking), step.guard)
                ):
                    continue
                named.add((policy.name, step.tool, key))
                said += (
                    f"; policy {policy.name} waits for a call to {step.tool} that names {key}, an "
                    "optional argument the search leaves out: the task may fix it among its "
                    "`constants`, or read an input that fills it"
                )
    return said


def _never(searches: Sequence[_Search], start: _State) -> bool:
    """Return whether no path any pass of any search writes from ``start`` returns, at any bound.

    The count of each pass is admissible, as the bound's is (`Distances`): a count of none holds
    only where no path of any length reaches a return (Canonaco et al. 2026, §5.4), so no program
    the search writes exists at any bound, cut or not. The count of the paths an error starts is
    none on the same states: the two hold alike once no step adds more. It reads each weak pass
    of the search toward each goal the task accepts, a later goal's among them, and no binding:
    the strong pass opens no field a weak one does not, so its count is no lower.
    """
    for one in searches:
        for asks in one.passes():
            one.asks = asks
            left = one.left()
            if left.least(left.held(one.fed(start), start.policed)) != NEVER:
                return False
    return True


def _given(searches: Sequence[_Search], start: _State) -> str:
    """Return the clause of a reason naming each input a test alone would put inside the goal.

    The tests for arguments part an input's cells by the arguments taking them, so some leave it
    inside the goal where every cell the same arguments take lies there. The search returns none
    left there so (`_Search.barred`), where the critic proves a program that does.
    """
    first = searches[0]
    goal = first.goal.union(*(one.goal for one in searches))
    takes = [
        first.taken(contract, slot)
        for contract in first.contracts.values()
        for slot in contract.arguments
    ]

    def left_inside(cells: frozenset[int]) -> bool:
        parts: dict[tuple[bool, ...], set[int]] = {}
        for cell in cells:
            parts.setdefault(tuple(cell in taken for taken in takes), set()).add(cell)
        return not cells <= goal and any(part <= goal for part in parts.values())

    named = sorted(str(ref) for ref, cells in first.held(start) if left_inside(cells))
    if not named:
        return ""
    lies = f"{named[0]} lies" if len(named) == 1 else f"each of {', '.join(named)} lies"
    return (
        f"; {lies} inside the goal only past a test of it for an argument, and the search returns "
        "no input a test alone puts there, where a program written elsewhere may"
    )


def _past_the_search(
    contracts: Mapping[str, Contract],
    task: Task,
    mattering: frozenset[str],
    listed: Mapping[str, Contract],
    policies: Sequence[Policy],
    sets: Mapping[str, Slot],
) -> str:
    """Return the clauses of a reason naming what meets the goal and the search does not read.

    They are the fields `_reason` names past the search's tests and levels, then those in an
    item of an array (`_in_items`), the guards a policy allows a tool the goal needs past and
    the search does not test (`_untested_guards`), and the optional arguments only an input the
    task does not read fills (`_unread_inputs`): each a form a program written elsewhere may take
    and the search does not write, true of the library at every bound. Last, each tool whose
    result feeds the goal and valgebra proves empty (`Contract.empty`).
    """
    beyond, untold = _beyond(listed, task)
    found: list[str] = []
    near = _near_the_goal(contracts, task, mattering)
    if fields := [name for name in near if name not in contracts]:
        meets = fields[0] if len(fields) == 1 else f"each of {', '.join(fields)}"
        found.append(
            f"; {meets} meets the goal and lies outside it, and lists no members a test into "
            "the goal could name"
        )
    if wholes := [name for name in near if name in contracts]:
        found.append(
            f"; the whole result of {' or '.join(wholes)} meets the goal and lies outside it, and "
            "no test of the members its fields list puts it there"
        )
    if beyond:
        meets = beyond[0] if len(beyond) == 1 else f"each of {', '.join(beyond)}"
        found.append(
            f"; {meets} meets the goal and lies past the {RESULT_DEPTH} levels of a result the "
            "search reads, where a program written elsewhere may read it"
        )
    if untold:
        meets = untold[0] if len(untold) == 1 else f"each of {', '.join(untold)}"
        found.append(
            f"; {meets} meets the goal where present, in a value that may be no object: a key is "
            "tested of an object alone, and the search writes no test that tells one apart"
        )
    if items := _in_items(listed, task):
        meets = items[0] if len(items) == 1 else f"each of {', '.join(items)}"
        found.append(
            f"; {meets} meets the goal in an item of an array, and the search writes no loop, "
            "where a program written elsewhere may read it"
        )
    needed = _needed(listed, task)
    found += _untested_guards(listed, needed, policies, sets)
    found += _unread_inputs(listed, task, needed)
    if empty := sorted(name for name in _feeding(listed, [task.goal]) if listed[name].empty()):
        found.append(
            f"; valgebra proves no value is a result of {', '.join(empty)}, which no program calls"
        )
    return "".join(found)


def _beyond(listed: Mapping[str, Contract], task: Task) -> tuple[list[str], list[str]]:
    """Return each field of a callable tool's result that meets the goal and no search reads.

    First those past `RESULT_DEPTH`, below a field a result guarantees or a test of a key opens,
    then those a value that may be no object declares, which no key is tested of
    (`valgebra_planning.contracts.is_record`) and no test of its members tells from one.
    """
    found: dict[str, list[tuple[str, bool]]] = {}
    for name, contract in listed.items():
        guaranteed = {slot.path for slot in contract.results}
        openings = contract.optional()
        opened = [slot for opening in openings for slot in opening.opened]
        told = {opening.path for opening in openings if opening.members}
        fields = [
            (place(field.tool, field.path), deep)
            for slot in (*contract.results, *opened)
            if (deep := len(slot.path) == RESULT_DEPTH)
            or not (is_record(slot) or slot.path in told)
            for key in slot.declared()
            if (*slot.path, key) not in guaranteed
            and (field := declared_slot(slot, key)) is not None
            and _meets(field.values, task.goal)
        ]
        if fields:
            found[name] = fields
    callable_ = _callable(listed, task, frozenset(found))
    named = sorted(one for name, fields in found.items() if name in callable_ for one in fields)
    return [name for name, deep in named if deep], [name for name, deep in named if not deep]


def _in_items(listed: Mapping[str, Contract], task: Task) -> list[str]:
    """Return each place in an item of an array a callable tool's result holds that meets the goal.

    The search writes no loop, so a program returning a value an item holds, as `for item in
    c1.items: return item.label`, is one written elsewhere. The places are the item and the fields
    it guarantees (`item_slots`) and those its record declares, of an array a result guarantees or
    a test of a key opens, each written as a note writes it, the array's place, ``[]`` for its
    item and the steps below (`valgebra_planning.meaning`).
    """
    found: dict[str, set[str]] = {}
    for name, contract in listed.items():
        opened = (slot for opening in contract.optional() for slot in opening.opened)
        places: set[str] = set()
        for array in (*contract.results, *opened):
            items = item_slots(array)
            declared = (
                field
                for item in items
                for key in item.declared()
                if (field := declared_slot(item, key)) is not None
            )
            places.update(
                place(name, array.path)
                + "[]"
                + "".join(map(member, slot.path[len(array.path) + 1 :]))
                for slot in (*items, *declared)
                if _meets(slot.values, task.goal)
            )
        if places:
            found[name] = places
    callable_ = _callable(listed, task, frozenset(found))
    return sorted(one for name, places in found.items() if name in callable_ for one in places)


def _untested_guards(
    listed: Mapping[str, Contract],
    needed: frozenset[str],
    policies: Sequence[Policy],
    sets: Mapping[str, Slot],
) -> list[str]:
    """Return a clause for each guard on a result a call of a tool the goal needs waits on.

    A guard on a result the search writes a test of lists members, a `const` or an `enum` a
    property at a time (`valgebra_planning.policy.listings`), or is one a test of a set the
    library names proves met, or unmet (`valgebra_planning._search._deciding`). Any other that
    some results of the tool alone meet it takes possibly at most, so a call the policy allows on
    one side of the guard and refuses on the other is one the search makes on no path, and a
    program testing the guard, as `if "approved" in c1:`, is written elsewhere. A guard is named
    where its transition starts in a state the policy may reach and leads to one it does not
    refuse in.
    """
    found: list[str] = []
    for policy in policies:
        reached = {policy.initial}
        pending = [policy.initial]
        while pending:
            state = pending.pop()
            for transition in policy.transitions:
                if transition.source == state and transition.target not in reached:
                    reached.add(transition.target)
                    pending.append(transition.target)
        untested = (
            transition
            for transition in policy.transitions
            if transition.result is not None
            and transition.tool
            and transition.source in reached
            and transition.target not in policy.bad
            and _guard_tests(transition) is None
            and _partly(listed.get(transition.tool), transition.result)
        )
        for transition in untested:
            source, target = transition.source, transition.target
            tests = _deciding(listed[transition.tool], transition, sets)
            proven = {met for test in tests for met in test.met}
            for met, waiting, going in (("surely", source, target), ("never", target, source)):
                tools = [
                    name
                    for name in sorted(needed)
                    if _refused(policy, waiting, listed[name])
                    and not _refused(policy, going, listed[name])
                ]
                if not tools or met in proven:
                    continue
                allowed = met == "surely"
                first, then = ("refuses", "allows") if allowed else ("allows", "refuses")
                found.append(
                    f"; policy {policy.name} {first} {', '.join(tools)} in {source} and {then} "
                    f"{'it' if len(tools) == 1 else 'them'} past a guard on a result of "
                    f"{transition.tool} that lists no members and no set the library names proves "
                    f"{'met' if allowed else 'unmet'}, which the search takes possibly at most, "
                    "where a program written elsewhere may test it"
                )
    return found


def _partly(contract: Contract | None, guard: Validator[Any]) -> bool:
    """Return whether a program may hold results of a tool, and some alone may meet ``guard``."""
    whole = contract.returns if contract is not None else None
    return whole is not None and _taken(whole, guard) == "possibly"


def _refused(policy: Policy, state: str, contract: Contract) -> bool:
    """Return whether a call of the tool in ``state`` may take ``policy`` to a bad state."""
    stepped = policy.step(
        frozenset({state}),
        contract.name,
        contract.accepts,
        contract.hints,
        answers=contract.returns,
    )
    return bool(stepped & policy.bad)


def _unread_inputs(listed: Mapping[str, Contract], task: Task, needed: frozenset[str]) -> list[str]:
    """Return a clause for each tool the goal needs that only an input the task does not read fills.

    The search writes an optional argument where the task fixes it or an input the task reads
    fills it, and a tool valgebra proves to take no record of its required arguments alone is
    called on no path without one. An input the task holds and does not read that lies inside
    such an argument is named, as the program written elsewhere may pass it.
    """
    found: list[str] = []
    for name in sorted(one for one in needed if _takes_no_bare_call(listed[one])):
        for argument in listed[name].arguments:
            filling = [
                variable
                for variable, slots in sorted(task.held.items())
                if any(one.values.relation_to(argument.values) == "subset" for one in slots)
            ]
            if not argument.required and filling and not set(filling) & task.reads:
                fill = "fills" if len(filling) == 1 else "fill"
                found.append(
                    f"; {name} takes no call without an optional argument, and only "
                    f"{', '.join(filling)}, which the task does not read, {fill} "
                    f"{place(name, argument.path)}: the search writes an optional argument from "
                    "an input the task reads alone"
                )
    return found


def _takes_no_bare_call(contract: Contract) -> bool:
    """Return whether valgebra proves a tool takes no record of its required arguments alone."""
    required = {one.path[0]: one.values for one in contract.arguments if one.required}
    return not contract.plain and apart(record_of(required, closed=True), contract.accepts)


def _needed(contracts: Mapping[str, Contract], task: Task) -> frozenset[str]:
    """Return the tools the goal needs: those whose results meet it, and those feeding them.

    A tool feeds one the goal needs where its result meets a required argument of it that no
    task input fills whole; an argument an input fills needs no tool, so a tool whose result
    could fill it keeps no goal out, as a walk's status could fill a say's text.
    """
    return _feeding_them(
        contracts,
        task,
        [
            name
            for name, contract in contracts.items()
            if any(_meets(slot.values, task.goal) for slot in contract.results)
        ],
    )


def _feeding_them(
    contracts: Mapping[str, Contract], task: Task, pending: list[str]
) -> frozenset[str]:
    """Return the tools ``pending`` and each that feeds one of them, or one that does."""
    held = [slot.values for slots in task.held.values() for slot in slots]
    needed: set[str] = set()
    while pending:
        name = pending.pop()
        if name in needed:
            continue
        needed.add(name)
        for argument in contracts[name].arguments:
            if not argument.required or any(
                value.relation_to(argument.values) == "subset" for value in held
            ):
                continue
            pending += [
                other
                for other, contract in contracts.items()
                if any(_meets(slot.values, argument.values) for slot in contract.results)
            ]
    return frozenset(needed)


def _near_the_goal(
    contracts: Mapping[str, Contract], task: Task, mattering: frozenset[str]
) -> list[str]:
    """Return each value of a result that meets the goal, lies outside it and no test puts there.

    A field lists no members a test names, and a record none in its fields that put it there.
    """
    return sorted(
        place(slot.tool, slot.path)
        for name, contract in contracts.items()
        if name in mattering
        for slot in contract.results
        if (slot.path or is_record(slot))
        and _meets(slot.values, task.goal)
        and slot.values.relation_to(task.goal) != "subset"
        and _telling(slot, task.goal) is None
        and slot.path not in _recorded(contract, task.goal)
    )


def _literal(block: Block, literals: Mapping[Ref, Any]) -> Block:
    """Return ``block`` with each reference a constant is held under written as its literal."""
    if not literals:
        return block
    calls = tuple(
        Call(
            call.tool,
            tuple(
                (name, Const.of(literals[ref]) if isinstance(ref, Ref) and ref in literals else ref)
                for name, ref in call.bindings
            ),
            call.result,
            call.retry,
            None if call.on_error is None else _literal(call.on_error, literals),
        )
        for call in block.calls
    )
    end = block.end
    if isinstance(end, Branch):
        end = sided(end, _literal(end.then, literals), _literal(end.otherwise, literals))
    elif isinstance(end, For):
        end = For(end.ref, end.item, _literal(end.body, literals), _literal(end.after, literals))
    return Block(calls, end)


def _sourceless(
    contracts: Mapping[str, Contract], task: Task, among: frozenset[str]
) -> list[tuple[str, bool]]:
    """Return each required argument of a tool of ``among`` only a tested task input may reach.

    The search fills an argument from a value the program holds, never a constant (`call`). An
    argument no result a tool guarantees meets, and no value held fills whole, is filled only by
    testing a task input into it: a free-text name tested into `left|right`, which names a
    constant the task does not give. Each is returned with whether a value the task holds meets
    it, so a test can narrow one into it; where none does, nothing the task holds fills it. A
    field a result declares and does not guarantee is a value a program holds under a test of
    its key (`_Search.shown`).
    """
    held = [slot.values for slots in task.held.values() for slot in slots]
    results = [slot.values for contract in contracts.values() for slot in contract.returned()]
    fixed = {(tool, (argument,)) for tool, argument, _ in task.constants}
    return sorted(
        (place(slot.tool, slot.path), any(_meets(value, slot.values) for value in held))
        for name, contract in contracts.items()
        if name in among
        for slot in contract.arguments
        if slot.required
        and (slot.tool, slot.path) not in fixed
        and not any(_meets(value, slot.values) for value in results)
        and not any(value.relation_to(slot.values) == "subset" for value in held)
    )
