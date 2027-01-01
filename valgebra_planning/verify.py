"""Every link of a program, asked of valgebra alone.

A link is an inclusion a program rests on: a reference inside the argument it fills, a call's
whole argument record inside the tool's input set where the arguments are related, and the
returned reference inside the goal. Each is asked of valgebra with the set the reference lies in
at that point of the program, narrowed by every test on the way there, and nothing else, not the
cells, not the search: the belief execution along a path (Bertoli et al. 2006, Def. 3.4), each
reference's set read apart from the others'. A program whose every link is proven and on which
no path stops is a strong solution, applicable at each call and inside the goal at the end of
each path (Bertoli et al. 2006, Thm. 3.5). The theorem is proven of finite conditional plans,
which hold no loop (Bertoli et al. 2006, Def. 2.8); a loop over an array, which holds finitely
many items, unrolls each run to one such plan, and the walk reads its body once for every item
(`_Walk.loop`), a belief holding each unrolling's, so the reading holds of each: a step of this
package's own. A refuted link carries a value outside the inclusion
where one is found among the examples given, the constants a test on the way narrowed the
reference to, and the values drawn from its own schema. A value found that way refutes an
undecided link too, since a concrete member is a proof.
"""

from __future__ import annotations

import copy
import itertools
import json
import math
import random
from collections.abc import Callable, Collection, Hashable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from typing import Any, Literal, NamedTuple

from valgebra_planning import _instances as instances
from valgebra_planning._carried import (
    ANSWER,
    CLEAN,
    HOLDS_ANSWER,
    Carried,
    Tested,
    came,
    lets,
    relayed,
    told,
)
from valgebra_planning._facts import (
    Ended,
    Places,
    reheld,
    rekeyed,
    remade,
    version_of,
)
from valgebra_planning._instances import Instances, Mint, Past, Placed
from valgebra_planning._valgebra import (
    ARRAY,
    OBJECT,
    Unsupported,
    Validator,
    anything,
    compile_schema,
    complement,
    intersection,
    json_key,
    nothing,
    union,
)
from valgebra_planning.contracts import (
    ATTEMPTS,
    Contract,
    Postcondition,
    Slot,
    Stream,
    Task,
    annotated,
    apart,
    emptiness,
    field_slot,
    formatted,
    having,
    inside,
    item_slots,
    listed,
    minted,
    named_fields,
    parting,
    placed,
    record_of,
    replayed,
    retry_assumptions,
    selecting,
    sides,
    unclashed,
    unread,
    unread_below,
    within,
)
from valgebra_planning.flows import Flow
from valgebra_planning.policy import Cells, Policy, result_guards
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
    counted,
    counting,
    place,
)

__all__ = [
    "Breach",
    "Gap",
    "Link",
    "Parted",
    "Sameness",
    "Tie",
    "Unproven",
    "Unreached",
    "Verdict",
    "Verification",
    "WalkError",
    "verify",
]

Verdict = Literal["proven", "refuted", "undecided"]

#: How many blocks one walk reads. A program past the reader's own bounds is refused before; one
#: inside them reads each block of its paths once, and again for each fact a policy tells apart.
MAX_WALKED = 65536
#: What the assumption a link names for a `format` it does not read starts with.
UNREAD = "no validator asserts "
#: How many values are drawn from a reference's schema in search of a counterexample.
DRAWS = 40
#: How many values a loop's item is proven held on as templates, and how many records lacking
#: a key are tried for an item.
_BUILT = 4
#: How many values `_Walk.made` makes of one base, and how many items it places in an array.
_MADE = 8
_TWO = 2
#: How many argument records a call's link tries for a witness, and reads at most where the
#: schemas list every record the call can make (`_Walk.listing`).
_RECORDS = 64
#: No value is found.
_NONE: Any = object()
#: How many references a walk reads values under are kept (`_ref`).
_REFS = 1024
#: How deep a field is read for a tie at a return (`_Walk.tied`): a root and two levels of it.
_TIED_DEPTH = 2


class WalkError(ValueError):
    """A program whose paths and the cases on them are more than a walk reads.

    They take more than ``most`` blocks, or, with None, more of Python's stack than the caller left.
    """

    def __init__(self, line: int, most: int | None = None) -> None:
        why = (
            "Python's stack holds no more of the program's walk: each call whose result a policy "
            "reads holds what follows it"
            if most is None
            else f"the program is read in more than {most} blocks: a call whose result a policy "
            "reads parts a path in cases, and a loop in a loop is read again for each state the "
            "outer one may be in"
        )
        super().__init__(f"line {line}: {why}; make fewer such calls in a row")


@dataclass(frozen=True, slots=True)
class Link:
    """One inclusion a program rests on, where it sits, and what valgebra says of it.

    ``where`` names the branches leading to it, ``then`` and ``else`` joined by dots, the
    empty string being the top. ``counterexample`` holds the value refuting it, when one is
    found.
    """

    where: str
    claim: str
    verdict: Verdict
    counterexample: tuple[Any, ...] = ()
    #: What the verdict rests on beside the contracts, never a proof: an output schema inferred
    #: from observed calls or read closed, the annotation hints a policy or a retry reads. The
    #: verdict is valgebra's over the contracts and these.
    assumed: tuple[str, ...] = ()
    #: The line of the statement the walk read when it made the link, as the program's text
    #: writes it: a call, a test, a loop, a return or a stop. 0 where the program was read from
    #: no text, as the planner's are. It is no part of what the link says.
    line: int = field(default=0, compare=False)


@dataclass(frozen=True, slots=True)
class Gap:
    """A path the program stops on, and the reference it leaves uncovered there."""

    where: str
    ref: str
    #: Whether valgebra proves the value stopped on inside a set the task tolerates there.
    tolerated: bool = False
    #: Whether the program holds a value there a stop could name: not where an error no block
    #: handles ends a path holding none.
    held: bool = True


class Tie(NamedTuple):
    """A return and the other values the program holds there that lie in the goal too."""

    #: Where the return stands, as a link names it.
    where: str
    #: The value returned, as the program writes it.
    returned: str
    #: Each other value held there inside the goal, in the order the walk reads them.
    others: tuple[str, ...]


class Sameness(NamedTuple):
    """What an undecided link of a policy with ``per`` turns on: whether two values are one.

    A policy with ``per`` is read for each value its argument takes, and two calls may pass one
    value under two names (`valgebra_planning._instances.turning`).
    """

    #: The argument the policy names in ``per``, or those of several it turns on, in parentheses,
    #: each value then beside the others of its call.
    per: str
    #: A value a call passed there, as the program writes it, "" where the path passes more than
    #: the policy is read apart for.
    value: str
    #: The other values passed there that it turns on, in the order the program passes them.
    others: tuple[str, ...]
    #: Whether the policy holds for ``value`` where it is the value one of ``others`` held, and
    #: not where it is none of theirs; else the reverse.
    one: bool
    #: Where one tool returned each of them at one field, and the library may say the tool returns
    #: a new value there at each call (`valgebra_planning.contracts.minting`): the tool and field.
    mint: tuple[str, str] | None = None


class Breach(NamedTuple):
    """What breaks a policy on a path: the call that takes it to a bad state, or a debt at its end.

    A path that ends in a pending state owes the call that leaves it, and names no tool.
    """

    #: The policy's name.
    policy: str
    #: The bad states the call takes it to, or the pending ones the path ends in.
    states: tuple[str, ...]
    #: The tool called, "" at the end of a path.
    tool: str
    #: The line of the call, or of the end; 0 in a program built rather than read.
    line: int
    #: The value whose instance it is, under a policy with ``per``: the argument and what the
    #: program passes there.
    of: str
    #: Each call that leads from the states before to where the call, or the end, keeps the policy.
    ways: tuple[str, ...]
    #: Why the policy holds, in its author's words.
    reason: str


class Parted(NamedTuple):
    """A test against constants where Python's equality and a run's may part on a value tested.

    Python holds a boolean equal to the number it behaves as, and a run compares as JSON does
    (`valgebra_planning.contracts.parting`); the critic refuses the test at its line.
    """

    #: The test's line, 0 in a program built rather than read.
    line: int
    #: The value tested, as the program writes it.
    tested: str


class Unreached(NamedTuple):
    """A return or a stop no execution reaches, and the values tested on the way that leave it none.

    Its link holds of no value, so it holds vacuously, as a property of every request holds
    where no request is sent (Kupferman and Vardi 1999, §1): the end is noted beside the
    verdict and changes none, since every run of the program meets every link. A test every value
    meets guards nothing, and a stop on its other side shows it. A call on the way whose result
    valgebra proves empty leaves the end none as well, with no test.
    """

    #: Where the end stands, as a link names it, or the side holding it where the walk did not
    #: enter the side: the first place a walk left it unreached.
    where: str
    #: The value returned or stopped on, as the program writes it.
    returned: str
    #: Each reference a test on the way narrowed, of the value valgebra proves none meets them.
    tested: tuple[str, ...]
    #: The tool a call on the way calls whose result valgebra proves empty (`Contract.empty`),
    #: or empty where tests leave the end no value.
    tool: str = ""
    #: Whether the program stops there rather than returns.
    stops: bool = False


class Unproven(NamedTuple):
    """A return valgebra proves neither some execution reaches nor none does: it counts for none.

    That some execution returns is an existential claim, and a belief holding more values than
    any run establishes none (Godefroid 2014, §7), as a graph of abstract states verifies only
    what holds on every path (Graf and Saidi 1997, §1): a return counts only where valgebra
    proves a value meets every test on the way (`Verification.weak`). Where it proves that of
    no value the return is `Unreached`; here it proves neither, and the return is noted beside
    the verdict, which it changes only by not counting.
    """

    #: Where the return stands, as a link names it: the first place a walk left it unproven.
    where: str
    #: The value returned, as the program writes it.
    returned: str
    #: Each reference a test on the way narrowed, of the values valgebra does not prove some
    #: value meets together: a loop's item with its holders and the other items of them.
    tested: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Verification:
    """The links of a program and the gaps it leaves."""

    links: tuple[Link, ...]
    gaps: tuple[Gap, ...]
    #: Where each return some execution reaches stands: one under a test valgebra proves no
    #: value meets is left out.
    returns: tuple[str, ...] = ()
    #: For a link reading a field where its presence is not shown, by its place in ``links``,
    #: the path to the first key the record there may lack, that key last: the record above it
    #: is the one a key test reads.
    lacking: Mapping[int, tuple[str, ...]] = field(default_factory=dict)
    #: The links refuting a binding where valgebra proves no value the reference may hold lies
    #: in the argument, by their place in ``links``: no test of the value narrows it in.
    apart: frozenset[int] = frozenset()
    #: Where asked, each return at which another value the program holds lies in the goal: the
    #: goal does not tell that value from the one returned (`_Walk.tied`).
    tied: tuple[Tie, ...] = ()
    #: Each return and each stop no execution reaches, on any path the walk takes to it: the tests
    #: on the way leave a value valgebra proves has no member, so a return is left out of
    #: ``returns`` and a stop out of ``gaps``.
    unreached: tuple[Unreached, ...] = ()
    #: Each test against constants where the value tested may hold a boolean where a constant
    #: holds the number it behaves as, or that number where it holds the boolean, by its line.
    parted: tuple[Parted, ...] = ()
    #: Each return valgebra proves no execution reaches, nor any, on every path the walk takes to
    #: it: the return is left out of ``returns`` and out of ``unreached``.
    unproven: tuple[Unproven, ...] = ()
    #: For an undecided link of a policy with ``per``, by its place in ``links``, the values it
    #: turns on, where whether two are one is what leaves it open.
    sameness: Mapping[int, Sameness] = field(default_factory=dict)
    #: For any other link of a policy not proven, by its place in ``links``, what breaks it.
    broken: Mapping[int, Breach] = field(default_factory=dict)

    @property
    def proven(self) -> bool:
        """Return whether every link is proven and no path stops."""
        return not self.gaps and all(link.verdict == "proven" for link in self.links)

    @property
    def verified(self) -> bool:
        """Return whether every link is proven, whatever paths stop."""
        return all(link.verdict == "proven" for link in self.links)

    @property
    def weak(self) -> bool:
        """Return whether the program reaches the goal on some path and stops only as tolerated.

        Every link is proven, valgebra proves some execution returns, and each stop is on a value
        the task tolerates there: a weak solution, one reaching the goal on some execution
        (Cimatti et al. 2003, Def. 2.10), whose every other end the task accepts. A return counts
        only where valgebra proves a value meets every test on the way (`returns`): one no
        execution reaches is proven of no value (`unreached`), and one valgebra proves neither of
        counts for nothing either (`unproven`), since a belief holding more values than any run
        establishes no execution (Godefroid 2014, §7).
        """
        return self.verified and bool(self.returns) and all(gap.tolerated for gap in self.gaps)

    def count(self, verdict: Verdict) -> int:
        """Return how many links read ``verdict``."""
        return sum(link.verdict == verdict for link in self.links)


class _Held(NamedTuple):
    """The set a reference lies in at a point of a program, and the slot it came from."""

    values: Validator[Any]
    origin: Slot
    #: Where the value is a loop's item: the array it is read from.
    loop: _Loop | None = None
    #: Whether the value is a call's result narrowed, to one case of a split on a policy's
    #: result guard or by a postcondition, so a branch none of its values reaches is no path.
    case: bool = False
    #: The postconditions a call's result was narrowed by, each link over it naming them.
    assumed: tuple[str, ...] = ()
    #: The value's version: each call's result, each loop's item and each task input is one, so
    #: two references read one value where their roots hold one version, on the path walked.
    version: int = 0
    #: The version of the call that returned the value, a loop's item's being its array's, an
    #: input's its own: what a flow rule reading when and for what a value was returned reads.
    returned: int = 0
    #: The constants a test on the way narrowed the value to, each a value it may hold there.
    shown: tuple[Any, ...] = ()


# A record no code compares, unpacks or prints is a plain class: Python defines one in a twentieth
# of a named tuple's instructions, at each import, and builds and reads it in half its time.
class _Given:
    """What a call was given, as a rule reading its result asks.

    ``env`` is what the program held where it made the call, in which a key names what an argument
    read (`_Walk.keyed`), and ``bound`` the set each argument held.
    """

    __slots__ = ("bound", "call", "env")

    def __init__(self, call: Call, env: Mapping[Ref, _Held], bound: Mapping[str, _Held]) -> None:
        self.call, self.env, self.bound = call, env, bound


@lru_cache(maxsize=_REFS)
def _ref(variable: str, path: tuple[str, ...] = ()) -> Ref:
    """Return the reference a walk reads a value under, one kept for each name and path."""
    return Ref(variable, path)


# A walk builds one at each call that may act: a frozen class sets each field through `object`.
@dataclass(slots=True, eq=False, repr=False)
class _Attempt:
    """A call on the path that answered with an error and may have acted.

    ``keys`` is what each argument read, as a key compares it (`_Walk.keyed`), and ``record``
    the set each held: a later call to ``tool`` may be made on the same values, a retry of it,
    unless at some argument both take the two sets are disjoint. ``across`` is the loop on an
    earlier iteration of which it was made, where a later iteration checks a call against it.
    """

    tool: str
    keys: tuple[tuple[str, _Key], ...]
    record: tuple[tuple[str, Validator[Any]], ...]
    across: _Across | None = None


class _Across:
    """A loop an attempt outlived an iteration of: its array, and its item.

    ``loop`` is the array's reference and what the program held then, ``array`` the set held
    for the array, and ``item`` the item's value.
    """

    __slots__ = ("array", "item", "loop")

    def __init__(self, loop: _Loop, array: Validator[Any], item: _Held) -> None:
        self.loop, self.array, self.item = loop, array, item


class _Loop:
    """The array a loop reads its item from, the item's name, and what the program held then."""

    __slots__ = ("array", "env", "item")

    def __init__(self, array: Ref, item: str, env: Mapping[Ref, _Held]) -> None:
        self.array, self.item, self.env = array, item, env


@dataclass(slots=True, eq=False, repr=False)
class _Claims:
    """What a walk reads of the fields a library says its tools mint (`Contract.mints`).

    ``twins`` is the place of each policy whose instances have a twin reading no claim, kept past
    the policies' own in `_Path.instances`. Two values one tool minted at one field are two, as two
    blocks one site allocates are (Balakrishnan and Reps 2006, §3).
    """

    twins: tuple[int, ...]
    #: The tool that returned each version of a result it mints a field of.
    minters: dict[int, Contract] = field(default_factory=dict)
    #: Each claim two keys were told apart by in the step under way.
    telling: set[str] = field(default_factory=set)

    def twin(self, at: int, held: _Instanced) -> Instances | None:
        """Return the twin of the instances of policy ``at``, None where it has none."""
        if at not in self.twins:
            return None
        return held[len(held) - len(self.twins) + self.twins.index(at)]

    def mint(self, key: Hashable) -> Mint | None:
        """Return the field of a tool that minted what ``key`` holds, or None where none did."""
        if isinstance(key, Mint):
            return key
        if not isinstance(key, tuple):
            return None
        version, path = key
        contract = self.minters.get(version)
        return None if contract is None or path not in contract.mints else Mint(contract.name, path)

    def told(self, one: Hashable, other: Hashable) -> bool:
        """Return whether one mint gave the values of two keys, noting the claim they are two by."""
        source = self.mint(one)
        if source is None or source != self.mint(other):
            return False
        self.telling.add(minted(source.tool, source.path))
        return True

    def leaning(self, ones: Instances) -> Instances:
        """Return ``ones`` naming each claim its keys were told apart by since the last asked."""
        if not self.telling or ones.rests is None:
            return ones
        ones = ones._replace(rests=ones.rests | self.telling)
        self.telling.clear()
        return ones


@dataclass(slots=True, eq=False, repr=False)
class _Walk:
    contracts: Mapping[str, Contract]
    task: Task
    examples: Mapping[str, Sequence[Any]]
    errors: bool
    policies: tuple[Policy, ...]
    flows: tuple[Flow, ...]
    links: list[Link] = field(default_factory=list)
    #: `Verification.lacking` and `Verification.apart`, by the place of each link, as the walk
    #: finds them.
    missing: dict[int, tuple[str, ...]] | None = None
    disjoint: set[int] | None = None
    #: `Verification.sameness` and `Verification.broken`, as the walk finds them.
    alike: dict[int, Sameness] | None = None
    broken: dict[int, Breach] | None = None
    #: The call each trail read shows broke a policy, by the policy's place and the trail's id.
    broke: dict[tuple[int, int], tuple[_Trail, _Breaking | None]] | None = None
    #: Whether some call passed a policy's ``per`` argument a value the walk cannot name.
    unnamed: bool = False
    #: The policy states, instances and attempts each iteration of the loop being walked ends in.
    ends: list[_End] | None = None
    #: What each case held at the places the walk ``ends`` is of reached.
    walked: Places[None] | None = None
    #: What each silent walk of a loop's body held at its start, and what it left.
    silent: Places[Ended] | None = None
    #: The last version held before the body being walked that what follows its loop reads.
    born: int = 0
    #: Whether the walk is a silent one, whose links nothing reads: it asks valgebra of none.
    quiet: bool = False
    #: Whether a rule or a postcondition reads which calls came after a value, and what a call of
    #: each tool ages (`_Walk.outdated`).
    ages: bool = False
    outdates: dict[str, frozenset[str | None]] = field(default_factory=dict)
    #: What the calls of each loop's iterations aged, by the version its mark holds, and each
    #: question left for the end of the walk, by the place of its link: its line, and the values
    #: held under each test it is in.
    marked: dict[int, tuple[_Aging, ...]] = field(default_factory=dict)
    left_for: dict[int, tuple[Callable[[], None], int, list[dict[Ref, _Held]]]] = field(
        default_factory=dict
    )
    #: How many blocks the walk read, at most `MAX_WALKED`.
    blocks: int = 0
    #: The tests each path that ends the run inside the loop being walked is under.
    exits: list[frozenset[Tested]] | None = None
    #: The tests what follows each loop, and its body from the second item on, is walked under,
    #: by the id of the loop's node and the case the walk reached it in, over every walk reaching
    #: it: a silent walk's are a subset of those the walk read aloud records. None where no run
    #: asks for them (`exit_tests`).
    exited: dict[int, dict[Cells, frozenset[Tested]]] | None = None
    gaps: list[Gap] = field(default_factory=list)
    #: The values drawn for each value holding a loop's array, by the set held for it; drawn
    #: apart from `rng`, so a witness drawn elsewhere is the same with loops or without.
    drawn: dict[int, tuple[_Held, list[Any]]] = field(default_factory=dict)
    builder: Stream | None = None
    #: What every other witness is drawn from: the state the first draw leaves the seed's stream
    #: in, and the stream, made at the second draw. Most programs need neither.
    state: Any = None
    rng: Stream | None = None
    seed: int = 0
    postconditions: tuple[Postcondition, ...] = ()
    #: The sets the library names, which a test reads by name (`_Walk.named`).
    sets: Mapping[str, Slot] | None = None
    #: Each return's `Tie`, where the walk is asked for them; None where it is not.
    ties: list[Tie] | None = None
    #: What each call was given, by its result's version, and what a result or a task input
    #: carries of a rule, by the rule's place and its version, made at the first one read.
    given: dict[int, _Given] = field(default_factory=dict)
    labels: dict[tuple[int, int], Carried] | None = None
    #: The array `_Walk.twice` found for a loop, by the loop and whether its items are equal.
    witnessed: dict[tuple[_Across, bool], tuple[Any, ...]] = field(default_factory=dict)
    #: How many versions were given out: a version names one value on every path.
    versions: int = 0
    #: Each task input's version, to the input's name, and each loop item's version, to the
    #: version of the call that returned its array.
    inputs: dict[int, str] = field(default_factory=dict)
    items: dict[int, int] = field(default_factory=dict)
    #: Where each return some execution reaches stands (`Verification.returns`).
    returns: list[str] = field(default_factory=list)
    #: The line of the statement being read, which each link added carries (`Link.line`).
    line: int = 0
    #: What the program holds on each side of a test or a loop the walk is on, the innermost last.
    within: list[dict[Ref, _Held]] = field(default_factory=list)
    #: Each return some execution reaches, by its node's id, and each a walk left unreached or
    #: unproven, at the first place it was: those no walk reaches are `Verification.unreached`,
    #: or `Verification.unproven` where a walk left them unproven.
    reaching: set[int] = field(default_factory=set)
    left: dict[int, _Unwalked] = field(default_factory=dict)
    unproven: dict[int, Unproven] = field(default_factory=dict)
    #: Each test against constants Python's equality and a run's may part on (`Parted`).
    parted: dict[Parted, None] = field(default_factory=dict)
    #: Each state left with no call that a call read so far, in order: what a loop's body added.
    awaits: list[_Awaited] = field(default_factory=list)
    #: What each key a `per` argument held was first passed as, in the order of the calls: what it
    #: was bound in, the binding, and the line of the call. A test of another path may have narrowed
    #: that set, so two keys are asked apart by what the path holds, `_Walk.lying`.
    first: dict[Hashable, tuple[_Held, Ref | Const, int]] = field(default_factory=dict)
    #: What the program held where a name was last bound again, by the version it held before. The
    #: walk is depth first, so on a path where the name is bound again it is that path's.
    past: dict[int, Mapping[Ref, _Held]] = field(default_factory=dict)
    #: What the walk reads of the fields a library says its tools mint, None where it says none.
    claims: _Claims | None = None

    @property
    def lapsing(self) -> tuple[Policy, ...]:
        """Return the policies with moves no call makes, whose states past any are walked too."""
        return tuple(policy for policy in self.policies if policy.uncalled)

    def initial(self) -> _States:
        """Return the states a program starts in."""
        return tuple(frozenset({p.initial}) for p in (*self.policies, *self.lapsing))

    def initial_instances(self) -> _Instanced:
        """Return the instances a program starts with (`instances.initial`), then each one's twin.

        Where a tool mints a field, each policy's instances have a twin reading no such claim, its
        ``rests`` None: a link rests on the claim where the two part (`_Walk.obeyed`).
        """
        first = instances.initial(self.policies)
        if not first:
            return first
        for contract in self.contracts.values():
            if contract.mints:
                break
        else:
            return first
        twins = {at: ones._replace(rests=None) for at, ones in enumerate(first) if ones is not None}
        self.claims = _Claims(tuple(twins))
        return (*first, *twins.values())

    def stepped(
        self,
        env: Mapping[Ref, _Held],
        path: _Path,
        contract: Contract,
        record: Validator[Any],
        keys: tuple[Any, ...],
        result: Validator[Any] | None = None,
    ) -> tuple[_States, _Instanced]:
        """Return the states a call leaves, each policy's and each lapsing one's whatever time.

        A policy with ``per`` steps its instances (`_Walk.instance_step`), ``keys`` holding what
        the call's argument holds for each, told apart by what ``env`` holds, and its states are
        every state of them.
        """
        every, answers = len(self.policies), contract.returns
        call = contract.name, record, contract.hints
        if not path.instances:
            stepped = tuple(
                policy.step(held, *call, result, answers=answers, late=at >= every)
                for at, (policy, held) in enumerate(
                    zip((*self.policies, *self.lapsing), path.states, strict=True)
                )
            )
            return stepped, ()
        states, instances = [], []
        for at, (policy, held) in enumerate(
            zip((*self.policies, *self.lapsing), path.states, strict=True)
        ):
            if at >= every:
                states.append(policy.step(held, *call, result, answers=answers, late=True))
                continue
            ones = path.instances[at]
            if ones is None:
                states.append(policy.step(held, *call, result, answers=answers))
            else:
                ones = self.instance_step(env, policy, ones, keys[at], contract, record, result)
                states.append(ones.every())
            instances.append(ones)
        if self.claims is not None:
            instances += [
                twin
                and self.instance_step(
                    env, self.policies[at], twin, keys[at], contract, record, result
                )
                for at, twin in zip(self.claims.twins, path.instances[every:], strict=True)
            ]
        return tuple(states), tuple(instances)

    def instance_step(
        self,
        env: Mapping[Ref, _Held],
        policy: Policy,
        ones: Instances,
        key: Any,
        contract: Contract,
        record: Validator[Any],
        result: Validator[Any] | None,
    ) -> Instances:
        """Return a policy's instances once a call is made, its argument holding ``key``."""
        call, answers = (contract.name, record, contract.hints), contract.returns

        def step(states: frozenset[str]) -> frozenset[str]:
            return policy.step(states, *call, result, answers=answers, instance=True)

        def loose(states: frozenset[str]) -> frozenset[str]:
            return policy.step(states, *call, result, answers=answers)

        if self.claims is None or ones.rests is None:
            return instances.stepped(ones, key, step, loose, partial(self.apart, env))
        told = partial(self.told_apart, env)
        return self.claims.leaning(instances.stepped(ones, key, step, loose, told))

    def told_apart(self, env: Mapping[Ref, _Held], one: Hashable, other: Hashable) -> bool:
        """Return whether two keys hold two values, by their sets or where one mint gave both.

        Two calls returned them at a field their tool mints, as two blocks a program allocates are
        two (Balakrishnan and Reps 2006, §3): an assumption the instances then rest on
        (`_Claims.leaning`).
        """
        if self.apart(env, one, other):
            return True
        return one != other and self.claims is not None and self.claims.told(one, other)

    def apart(self, env: Mapping[Ref, _Held], one: Hashable, other: Hashable) -> bool:
        """Return whether two keys hold two values on every run reaching a point that holds ``env``.

        Their sets there are proven apart. A test narrows the belief of its own side and of no
        other (Bertoli et al. 2006, Def. 3.4), so what one path proves apart may be one value on
        another, and where two paths meet a key is read in what both hold (`_Walk.joined`).
        """
        if one == other:
            return False
        if isinstance(one, Const) and isinstance(other, Const):
            return json_key(one.value) != json_key(other.value)
        first, second = self.lying(env, one), self.lying(env, other)
        return first is not None and second is not None and apart(first, second)

    def lying(self, env: Mapping[Ref, _Held], key: Any) -> Validator[Any] | None:
        """Return the set the value ``key`` names lies in on the path holding ``env``.

        A name bound again on the way holds another value, so its key is read in what the path held
        before that. None where the path shows no such value, as for the mint of a loop's past ones.
        """
        if key not in self.first:
            return None
        held, ref, _ = self.first[key]
        if isinstance(ref, Const):
            return held.values
        # The key of a reference is the version of the value its name held there, and its path.
        root = env.get(_ref(ref.variable))
        if root is None or root.version != key[0]:
            env = self.past.get(key[0], {})
        read = self.resolve(env, ref).held
        return None if read is None else read.values

    def joined(
        self, env: Mapping[Ref, _Held], one: Instances | None, other: Instances | None
    ) -> Instances | None:
        """Return the instances either of two paths may hold (`instances.joined`).

        ``env`` is what the program held before they parted: a key one path alone met is told
        apart on the other by a set holding its value on both.
        """
        if self.claims is None or one is None or other is None or one.rests is None:
            return instances.joined(one, other, partial(self.apart, env))
        both = instances.joined(one, other, partial(self.told_apart, env))
        return both and self.claims.leaning(both)

    def instance_keys(
        self, call: Call, env: Mapping[Ref, _Held], bound: Mapping[str, _Held]
    ) -> tuple[Any, ...]:
        """Return what a call's ``per`` argument holds for each policy: a key, or none at all.

        A key is what a binding reads, one version at one path or one literal (`_Walk.keyed`), and
        a policy of several arguments takes the set of them the call carries (`instances.carried`).
        """
        bindings = dict(call.bindings)
        keys: list[Any] = []
        for policy in self.policies:
            per = policy.per
            if isinstance(per, tuple):
                given = {
                    n: self.instance_key(env, bindings, bound, n) for n in per if n in bindings
                }
                keys.append(instances.carried(per, given))
            elif not per:
                keys.append(None)
            elif per not in bindings:
                keys.append(instances.NO_VALUE)
            else:
                keys.append(self.instance_key(env, bindings, bound, per))
        return tuple(keys)

    def instance_key(
        self,
        env: Mapping[Ref, _Held],
        bindings: Mapping[str, Ref | Const],
        bound: Mapping[str, _Held],
        name: str,
    ) -> Any:
        """Return the key of what a call passes ``name``, `instances.UNNAMED` for no reference."""
        if name not in bound:
            self.unnamed = True
            return instances.UNNAMED
        key = self.keyed(env, bindings[name])
        if key not in self.first:
            self.first[key] = bound[name], bindings[name], self.line
        return key

    def awaiting(
        self, states: _States, call: Call, contract: Contract, record: Validator[Any]
    ) -> frozenset[_Awaited]:
        """Return each state left with no call, held where a call its policy reads or its result is.

        A wait on the result is one a proof rests on unless the lapse changes nothing the result
        leads to: an assumption whose removal leaves the verdict standing is held vacuously
        (Kupferman and Vardi 1999, Def. 2, Thm. 1), so it is not named (`_Walk.rests_on`). An event
        the host reports is read so before the call too.
        """
        found: list[_Awaited] = []
        for policy, held in zip(self.policies, states, strict=False):
            if not policy.uncalled:
                continue
            reading = [t for t in policy.transitions if t.reads(contract.name, contract.hints)]
            sent = policy.sent(held, contract.name, record, contract.hints)
            found += [
                (policy.name, what, state)
                for what, reached, returned in (
                    (f"each attempt of {call.tool}" if call.retry else call.tool, held, False),
                    (f"the result of {call.tool}", sent, True),
                )
                for state in sorted(reached)
                if any((t.result is not None) == returned for t in reading)
                and (
                    (
                        policy.lapse(state) is not None
                        and (not returned or self.rests_on(policy, state, contract, record))
                    )
                    or self.unheard(policy, state, contract, record)
                )
            ]
        self.awaits += found
        return frozenset(found)

    @staticmethod
    def rests_on(policy: Policy, state: str, contract: Contract, record: Validator[Any]) -> bool:
        """Return whether a proof rests on a call's result arriving before ``state`` lapses.

        Where the lapse is taken first, the result steps from its target. It does not rest on
        the timing where the target has no lapse of its own, since a state entered earlier comes
        due earlier, and the result leads from it only to states it leads to from ``state``,
        none bad or pending: the walk holds each already, and the verdict stands without the
        assumption (Kupferman and Vardi 1999, Def. 2, Thm. 1). It errs toward naming the wait.
        """
        lapse = policy.lapse(state)
        if lapse is None or policy.lapse(lapse.target) is not None:
            return True
        call, answers = (contract.name, record, contract.hints), contract.returns
        late = policy.answered(frozenset({lapse.target}), *call, answers=answers)
        if late & (policy.bad | policy.pending):
            return True
        return not late <= policy.answered(frozenset({state}), *call, answers=answers)

    @staticmethod
    def unheard(policy: Policy, state: str, contract: Contract, record: Validator[Any]) -> bool:
        """Return whether a proof rests on no event being reported from ``state`` before a call.

        It rests on none where the call, or its result, leads from each state the events lead to
        only where it leads from ``state``.
        """
        told = policy.due(
            frozenset({step.target for step in policy.reports if step.source == state})
        )
        if not told:
            return False
        call, answers = (contract.name, record, contract.hints), contract.returns
        late = policy.step(told, *call, answers=answers)
        return not late <= policy.step(frozenset({state}), *call, answers=answers)

    def version(self, contract: Contract | None = None) -> int:
        """Return a version no value has yet, a result's of ``contract`` where a call returns it.

        A rule reading when and for what a value was returned reads facts of the value, as CaMeL
        tags each value with its provenance (Debenedetti et al. 2025, §5.3), and a name may hold
        another value on another path. So each call's result, loop item and task input is a
        version of its own, held beside the value on the path that bound it, the belief that
        path walks (Bertoli et al. 2006, Def. 3.4): a failed call binds none, and a branch's or a
        loop's body's bindings stay on their path.
        """
        self.versions += 1
        if contract is not None and self.claims is not None and contract.mints:
            self.claims.minters[self.versions] = contract
        return self.versions

    def lineage(self, returned: int) -> set[str]:
        """Return the task inputs the value a version names was read from.

        An input's version is its own; a call's result was read from every input its arguments
        were, through the versions they read (`_Walk.given`), and a loop's item from what its
        array was.
        """
        seen, inputs, pending = set(), set(), [returned]
        while pending:
            version = pending.pop()
            if version in seen:
                continue
            seen.add(version)
            if version in self.inputs:
                inputs.add(self.inputs[version])
            if version in self.items:
                pending.append(self.items[version])
            if version in self.given:
                made = self.given[version]
                call, env = made.call, made.env
                keys = [self.keyed(env, ref) for _, ref in call.bindings]
                pending += [key[0] for key in keys if isinstance(key, tuple)]
        return inputs

    def keyed(self, env: Mapping[Ref, _Held], ref: Ref | Const | None) -> _Key:
        """Return what a binding reads, as a key compares it (`_Key`).

        One version read at one path is one value, and so is one literal: the slice of the trace
        a key's value names (Roşu and Chen 2012, Def. 11). A literal is the JSON value it writes,
        as the runner compares a key, so `1` and `1.0` are one key (`_canonical`).
        """
        if ref is None:
            return None
        if isinstance(ref, Const):
            return _equated(ref.text)
        root = env.get(_ref(ref.variable))
        return None if root is None else (root.version, ref.path)

    def add(
        self,
        where: str,
        claim: str,
        verdict: Verdict,
        counterexample: tuple[Any, ...] = (),
        assumed: tuple[str, ...] = (),
    ) -> None:
        """Add a link, carrying the line of the statement the walk reads.

        A link not proven of the values held is proven where a test on the way left one of them no
        member: an action is applicable in a belief where it is in each of its states (Bertoli et
        al. 2006, Def. 3.1), and the belief there holds none. The link is built here, once: a
        frozen `Link` costs as much to copy as to build.
        """
        if self.quiet:
            return
        if verdict != "proven" and self.unentered(self.within):
            verdict, counterexample = "proven", ()
        self.links.append(Link(where, claim, verdict, counterexample, assumed, self.line))

    def block(
        self, block: Block, env: dict[Ref, _Held], where: str, path: _Path, start: int = 0
    ) -> None:
        """Walk ``block`` from the call at ``start`` on."""
        self.blocks += 1
        if self.blocks > MAX_WALKED:
            raise WalkError(self.line, MAX_WALKED)
        # Each statement's line is the walk's while it is read, and the holder's again after.
        holder = self.line
        try:
            self.statements(block, env, where, path, start)
        except RecursionError:
            raise WalkError(self.line) from None
        finally:
            self.line = holder

    def statements(
        self, block: Block, env: dict[Ref, _Held], where: str, path: _Path, start: int
    ) -> None:
        for index in range(start, len(block.calls)):
            call = block.calls[index]
            self.line = call.line or self.line
            cases = self.call(call, env, where, path)
            if self.returns_none(call, where):
                rest = Block(block.calls[index + 1 :], block.end)
                self.unwalked(rest, where, (), call.tool)
                return
            if len(cases) > 1:
                self.cases(block, index + 1, cases, _join(where, f"case:{call.result}"))
                return
            env, path = cases[0]
        self.ending(block.end, env, where, path)

    def cases(
        self, block: Block, start: int, cases: Sequence[tuple[dict[Ref, _Held], _Path]], where: str
    ) -> None:
        """Walk what follows a call in each case of its result that no walk read there before.

        A case holding what one walked from this place held adds each link that one added, each
        gap and each end, so it is walked no more: the walk is as long as the facts met at each
        call a policy reads, where the paths double at each (Naeem and Lhoták 2008, §4).
        """
        walked = self.places()
        for number, (env, path) in enumerate(cases):
            before, met = self.blocks, walked.met(self, block, env, path, start)
            if met is not None and met.left is not None:
                continue
            self.block(block, env, f"{where}:{number}", path, start)
            if met or walked.long(self, before):
                walked.leave(met or walked.stretch(self, block, env, path, start), None)

    def places(self) -> Places[None]:
        """Return the places the walk reached, held from the first case a policy tells apart on.

        A run reads the tests that follow a loop by the case it is in (`exit_tests`), so its walk
        holds a place reached in two cases as two.
        """
        if self.walked is None:
            self.walked = Places(self.exited)
        return self.walked

    def returns_none(self, call: Call, where: str) -> bool:
        """Return whether valgebra proves no value is a result of the call (`Contract.empty`).

        No execution goes on past the call but through its error. Where the walk reads none, the
        call is executable in no state (Cimatti et al. 2003, Def. 2.1), a link refuted.
        """
        contract = self.contracts.get(call.tool)
        if contract is None or not contract.empty():
            return False
        erring = (self.errors or contract.refuses) and not call.retry
        if call.on_error is None and not erring:
            claim = f"{call.tool} returns a value"
            self.add(where, claim, "refuted", assumed=_resting(contract))
        return True

    def ending(
        self,
        end: Return | Stop | Branch | For | Next,
        env: dict[Ref, _Held],
        where: str,
        path: _Path,
    ) -> None:
        if not isinstance(end, Next):
            self.line = end.line or self.line
        if self.quiet and isinstance(end, Return | Stop):
            self.ended(path, env)
        elif isinstance(end, Return):
            self.returning(end, env, where, path)
        elif isinstance(end, Stop):
            # A stop hands back the value it names, which the run reads as it reads a return's.
            self.held(env, end.ref, where)
            if empty := self.emptied(env):
                self.unwalked(end, where, empty)
            else:
                self.gaps.append(Gap(where, str(end.ref), self.tolerated(env, end.ref)))
                self.reaching.add(id(end))
            self.obeyed(where, path)
            self.ended(path, env)
        elif isinstance(end, Next):
            if self.ends is not None:
                self.ends.append((path.states, path.instances, path.acted, path, env, path.trail))
            else:
                # Outside a loop no iteration ends: the run breaks there, as `run` reads it.
                self.misread(where, "next ends an iteration of a loop")
        elif isinstance(end, For):
            self.loop(end, env, where, path)
        else:
            self.branch(end, env, where, path)

    def returning(self, end: Return, env: dict[Ref, _Held], where: str, path: _Path) -> None:
        """Add a return's links: its value held and inside the goal; keep it where it is reached."""
        before = env
        env, held = self.reading(before, end.ref, where)
        if held is not None and env is before:
            claim = f"return {end.ref} <= goal"
            self.inclusion(where, claim, end.ref, held, self.task.goal, env)
            if (asserted := self.task.formatted()) is not None:
                self.unread(env, end.ref, held, asserted, "the goal")
        if held is not None:
            unmet, unproven = self.reach(env)
            if unmet is not None:
                # A value's belief holds the beliefs of the items read from it, at any depth.
                tested = _narrowed(env, lambda variable: unmet in _chain(env, variable))
                self.unwalked(end, where, tested)
            elif unproven is not None:
                one = set(_chain(env, unproven))
                tested = _narrowed(env, lambda variable: not one.isdisjoint(_chain(env, variable)))
                self.unproven.setdefault(id(end), Unproven(where, str(end.ref), tested))
            else:
                self.returns.append(where)
                self.reaching.add(id(end))
            if self.ties is not None and (others := self.tied(end, env)):
                self.ties.append(Tie(where, str(end.ref), others))
        if self.task.reads:
            root = env.get(_ref(end.ref.variable))
            read = set() if root is None else self.lineage(root.returned)
            for var in sorted(self.task.reads):
                verdict: Verdict = "proven" if var in read else "refuted"
                claim = f"return {end.ref} is read from {var}"
                self.add(where, claim, verdict)
        self.obeyed(where, path)
        self.ended(path, env)

    def tolerated(self, env: dict[Ref, _Held], ref: Ref) -> bool:
        """Return whether the task tolerates a stop on ``ref`` here.

        It does where valgebra proves every whole value the stopped reference's root may hold
        here, met with each field tested on the way, inside the set the task gives for the tool
        or input it came from. A loop's item is read as no whole value of its tool: a stop on it
        is never tolerated.
        """
        root = env.get(_ref(ref.variable))
        if root is None or root.loop is not None:
            return False
        allowed = dict(self.task.stops).get(root.origin.tool)
        if allowed is None:
            return False
        return inside(self.belief(env, ref.variable), allowed) == "subset"

    def loop(self, end: For, env: dict[Ref, _Held], where: str, path: _Path) -> None:
        """Walk a loop's body for an arbitrary item, the policies at a fixpoint; then what follows.

        No value crosses iterations, the reader refusing a text that would carry one, so one walk
        over the item's set holds for every item. The body may run any number of times, so the
        states a policy may be in when it starts are taken to a fixpoint, the states being finite,
        but where the program writes the count (`_Walk.unrolled`). How many times it runs is the
        array's, so its calls run under a test on the array's source (Debenedetti et al. 2025,
        §5.4). What follows runs only where no iteration ended the run, the returns in the body
        being terminal states of the program (Cimatti et al. 2003, Def. 2.10), so it runs under
        every test a path ending the run in the body is under, the array's source among them: an
        early exit is a test, as a statement after an operation that may end a run early depends on
        what that operation read (Debenedetti et al. 2025, §7). The item's name binds the item
        alone: nothing the program held under that name, nor any field of it, is read in the body.
        The item keeps the array it is read from, so a question its set leaves open is asked of
        every item of the array, `_Walk.asked`.

        A body that may act runs after its own action from the second item on, so every value
        held before the loop, the item among them, is read before a call that may act there, and
        after the loop too (Mansoor et al. 2026, §4.1): the body and what follows are walked with
        each of them stale where an iteration that acts may go on (`_Walk.aged`). Where valgebra
        proves the array holds one item at most, no second iteration runs, and the body is walked
        on the path that reached the loop. An attempt an iteration leaves, a call that answered
        with an error and whose handler ran out, may have acted, so the next iteration and what
        follows the loop make their calls after it (`_Walk.carried`).
        """
        env = self.counted(end, env)
        held = self.held(env, end.ref, where)
        if held is None:
            return
        if inside(held.values, ARRAY) != "subset":
            # Python walks a string's characters and an object's keys, and a run walks an
            # array's items alone: the two agree on an array.
            claim = f"{end.ref} is an array, whose items `for` reads"
            self.inclusion(where, claim, end.ref, held, ARRAY, env)
        elif apart(held.values, _HOLDING):
            # No iteration runs, so the body is on no path, as a side no value of a case reaches:
            # its belief is empty (Bertoli et al. 2006, Def. 3.4).
            self.unwalked(end.body, _join(where, f"for:{end.item}"), (end.ref,))
            self.followed(end, path, [])
            self.block(end.after, env, where, path)
            return
        # A key read in the body is one value in one iteration: its version is newer than this.
        born, looped = self.versions, _Loop(end.ref, end.item, env)
        inner = self.entered(end, held, env, looped)
        body_at = _join(where, f"for:{end.item}")
        # A count the program writes was read from nothing, so a loop on one is no test of a value.
        tested = path.tested if end.times else self.under(path, held)
        first = _rebound(path, end.item)
        path, body, mark = self.aged(end, first, held, born)
        body = body._replace(tested=tested)
        states, entry, read = path.states, path.instances, len(self.awaits)
        holding, kept, start = states, entry, body
        if self.policies:
            settled = self.unrolled if end.times > 1 else self.settled
            holding, kept, start = settled(end, env, inner, body_at, body, born, held.values)
        made, carried = self.carried(end, looped, inner, body_at, body, held)
        if self.policies or carried:
            body = start._replace(acted=path.acted | carried)
        body = self.repeated_tests(end.body, inner, body_at, body, held)
        ends, exits = self.iterate(end.body, inner, body_at, body, silent=False)
        after = self.followed(end, path, exits)
        passed = env
        if exits:
            lefts = [left for *_, left, _ in ends if not self.emptied(left)]
            env, passed = self.passed(end, held, env, inner, lefts)
        awaited = path.awaited.union(self.awaits[read:])
        turned = _turned(path, ends) if self.policies else None
        aging = path.aging if mark is None else path.aging + self.found(mark, ends, end.ref, held)
        # What the iterations left a value in holds where the array holds an item, which a loop on
        # it after this one shows: the two sides are walked apart for it.
        split = passed is not env and _reads_again(end.after, end.ref)
        empty, some = (env, states, entry), (passed, holding, kept)
        sides = self.sides(end.ref, held, empty, some, split=split)
        for label, (values, at, instanced) in sides:
            here = where if len(sides) == 1 else _join(where, f"{label}:{end.item}")
            side = path._replace(
                states=at,
                instances=instanced,
                acted=path.acted | made,
                awaited=awaited,
                tested=after,
                trail=turned,
                aging=aging,
            )
            if label == "empty" and len(sides) > 1:
                # The side where the array held no item runs after no call the body made.
                side = side._replace(
                    acted=path.acted,
                    stale=first.stale,
                    last=first.last,
                    observed=first.observed,
                    withdrawn=first.withdrawn,
                    aging=first.aging,
                )
            self.within.append(values)
            self.block(end.after, values, here, side)
            self.within.pop()

    def counted(self, end: For, env: dict[Ref, _Held]) -> dict[Ref, _Held]:
        """Return ``env`` with the array a loop over `range` reads, a value the program writes.

        Its set holds one array, so the body runs, and more than once where the count is over 1.
        """
        if not end.times:
            return env
        version, slot = self.version(), _counted(end.times)
        return {**env, end.ref: _Held(slot.values, slot, version=version, returned=version)}

    def aged(
        self, end: For, path: _Path, held: _Held, born: int
    ) -> tuple[_Path, _Path, _Aging | None]:
        """Return ``path`` past an iteration that went on, what the body is walked on, and a mark.

        A call that may act makes stale what an iteration after it holds, the values of no version
        past ``born``, and one runs only past an iteration that ended no run: read as if a path
        leaving a loop went on, a use no run makes is told as an error (Naeem and Lhoták 2008,
        §5). What the paths of a body going on age is read off its text, and the mark stands for
        it until the walk of the body tells on which and under what tests (`_Walk.found`). Each
        call ages every value held, and no name bound in an iteration is read past it, so one
        iteration is the fixpoint. No second one runs on an array of one item at most.
        """
        made = _going(end.body, self.outdated) if self.ages else None
        if not made:
            return path, path, None
        mark = _Aging(made, born)
        after = path._replace(last=None, observed=frozenset()) if None in made else path
        if apart(held.values, _TWICE):
            return after, path, mark
        return after, after._replace(aging=(*path.aging, mark)), mark

    def found(
        self, mark: _Aging, ends: Sequence[_End], array: Ref, held: _Held
    ) -> tuple[_Aging, ...]:
        """Return what ``mark`` stands for, read off the ``ends`` of the iterations that went on.

        An iteration no run takes ages nothing, and one under a test does in the runs that meet
        it: a value held before the loop is in one set in every iteration, and ``array`` holds an
        item. A test of the item, or of a value the iteration read, tells nothing of the next.
        """
        born = mark.returned
        aged: dict[_Aging, None] = {}
        for *_, path, env, _ in ends:
            by = _ACTING if path.stale > born else _NOTHING
            if path.withdrawn:
                by = by.union([name for name, at in path.withdrawn if at > born])
            made = [_Aging(by, born, ())] if by else []
            made += [one for one in path.aging if one.returned > born and not self.missed(one, env)]
            if not made or self.unentered((env,)):
                # A value's tests may leave it a member and the whole result none, one of a field
                # its schema rules out beside the others, or of an item and of its array.
                continue
            tests = [
                (ref, left.version, left.values)
                for ref, left in env.items()
                if left.values is not left.origin.values
            ]
            tests.append((array, held.version, _HOLDING))
            for one in made:
                # A loop in this one told what an iteration of its own aged, and under what tests.
                tested = [test for test in (*(one.tested or ()), *tests) if test[1] <= born]
                aged[_Aging(one.by, born, (*tested,))] = None
        self.marked[born] = found = tuple(aged)
        return found

    def outdated(self, tool: str) -> frozenset[str | None]:
        """Return what a call of ``tool`` ages, as `_Aging.by` names it."""
        by = self.outdates.get(tool)
        if by is None:
            contract = self.contracts.get(tool)
            hints = frozenset() if contract is None else contract.hints
            by = _NOTHING if "readOnlyHint" in hints else _ACTING
            for flow in self.flows:
                if flow.withdraws(tool, hints):
                    by |= {flow.name}
            self.outdates[tool] = by
        return by

    def missed(self, aging: _Aging, env: Mapping[Ref, _Held]) -> bool:
        """Return whether valgebra proves no run on ``env`` made the iteration ``aging`` is of.

        Such a run holds each value held since before the loop in what the iteration's tests left
        it in, and in what ``env`` does.
        """
        both = dict(env)
        for ref, version, values in aging.tested or ():
            if (held := both.get(ref)) is not None and held.version == version:
                both[ref] = held._replace(values=intersection(held.values, values))
        return self.unentered((both,))

    def since(self, path: _Path, env: Mapping[Ref, _Held], by: str | None, returned: int) -> bool:
        """Return whether version ``returned`` is after each call on the way that ``by`` names."""
        if returned <= (path.stale if by is None else dict(path.withdrawn)[by]):
            return False
        for one in path.aging:
            if returned > one.returned:
                continue
            for each in self.marked[one.returned] if one.tested is None else (one,):
                if by in each.by and not self.missed(each, env):
                    return False
        return True

    def later(self, path: _Path, returned: int, ask: Callable[[], None]) -> None:
        """Ask what reads the calls since version ``returned``, now or at the end of the walk.

        It is left where a loop around it is one whose iterations' calls the walk has still to
        tell (`_Walk.found`): the body is walked once, and its links stand in the same order.
        """
        for one in path.aging:
            if one.tested is None and returned <= one.returned:
                self.left_for[len(self.links)] = ask, self.line, [*self.within]
                self.links.append(_LATER)
                return
        ask()

    def finish(self) -> None:
        """Ask what was left for the end of the walk, each in its place among the links.

        A rule reading both `fresh` and `key` answers in one link or in two, so what is kept by
        the place of a link moves with it.
        """
        if not self.left_for:
            return
        links, self.links, moved = self.links, [], []
        disjoint, self.disjoint = self.disjoint or (), set()
        for at, link in enumerate(links):
            moved.append(len(self.links))
            if at in self.left_for:
                ask, self.line, self.within = self.left_for[at]
                ask()
            else:
                self.links.append(link)
        self.disjoint.update([moved[at] for at in disjoint])
        self.missing = {moved[at]: each for at, each in (self.missing or {}).items()}
        self.alike = {moved[at]: each for at, each in (self.alike or {}).items()}
        self.broken = {moved[at]: each for at, each in (self.broken or {}).items()}

    def passed(
        self,
        end: For,
        held: _Held,
        env: dict[Ref, _Held],
        inner: Mapping[Ref, _Held],
        ended: Sequence[Mapping[Ref, _Held]],
    ) -> tuple[dict[Ref, _Held], dict[Ref, _Held]]:
        """Return the values held past a loop whose body may end the run, on each of its sides.

        What follows the loop runs only where each iteration took a path of the body ending no
        run, whose tests narrow what they read (Bertoli et al. 2006, Def. 3.4); ``ended`` is what
        each such path leaves held. So every item of the array lies in what one of them leaves the
        item in, whatever the array holds. Where it holds an item, each value held before the loop
        lies in what one of them leaves it in too, the array itself among them where the body
        loops on it again: the second values are those. The first are too of an array proven to
        hold an item.
        """
        item = _ref(end.item)
        read = inner[item]
        # A name the body bound again is another value, of a version of its own.
        items = [
            self.belief(left, end.item)
            if item in left and left[item].version == read.version
            else read.values
            for left in ended
        ]
        if all(one is not read.values for one in items):
            every = Validator([union(*items)])
            held = held._replace(values=intersection(held.values, every))
            env = {**env, end.ref: held}
        tested = {}
        for ref, before in inner.items():
            # A path binding the name again leaves its fields unread: it narrowed none of them.
            lefts = [left.get(ref, before) for left in ended] if ref in env else []
            if lefts and all(
                one.version == env[ref].version and one.values is not before.values for one in lefts
            ):
                values = intersection(env[ref].values, union(*[one.values for one in lefts]))
                tested[ref] = env[ref]._replace(values=values)
        passed = {**env, **tested} if tested else env
        return passed if apart(held.values, _EMPTY) else env, passed

    def entered(
        self, end: For, held: _Held, env: dict[Ref, _Held], looped: _Loop
    ) -> dict[Ref, _Held]:
        """Return what the program holds in a loop's body, its item beside what it held before."""
        item = self.element(held)
        inner = _unbound(env, end.item, self.past)
        if end.ref in inner and _reads_again(end.body, end.ref):
            # An iteration runs only where the array holds an item, which narrows it for a loop
            # reading it again (Bertoli et al. 2006, Def. 3.4).
            inner[end.ref] = held._replace(values=intersection(held.values, _HOLDING))
        # The item is a value of its own, returned by the call that returned its array.
        version, returned = self.version(), held.returned
        inner[_ref(end.item)] = _Held(item.values, item, looped, version=version, returned=returned)
        self.items[version] = returned
        return inner

    def settled(
        self,
        end: For,
        env: Mapping[Ref, _Held],
        inner: dict[Ref, _Held],
        where: str,
        path: _Path,
        born: int,
        array: Validator[Any],
    ) -> tuple[_States, _Instanced, _Path]:
        """Return each policy's states and instances once a loop's body ran, and what it starts on.

        They are taken to a fixpoint from the first iteration's, which is the last where ``array``,
        the set of the loop's, holds one item at most. Elsewhere an iteration past the first starts
        where an earlier one left a policy, and the path the body is walked on holds both, with the
        calls that moved a policy up to there.
        """
        first, once = path, apart(array, _TWICE)
        holding, kept = _untaken(path)
        while True:
            ends, _ = self.iterate(end.body, inner, where, path, silent=True)
            grown, widened = self.passing(end, inner, ends, born, array, (holding, kept))
            if once:
                return grown, widened, first
            trail = _turned(path, ends)
            if grown == holding and widened == kept:
                reach, reaching = self.either(env, first, grown, widened)
                start = first._replace(states=reach, instances=reaching, trail=trail)
                return grown, widened, start
            holding, kept = grown, widened
            path = path._replace(states=grown, instances=widened, trail=trail)

    def unrolled(
        self,
        end: For,
        env: Mapping[Ref, _Held],
        inner: dict[Ref, _Held],
        where: str,
        path: _Path,
        born: int,
        array: Validator[Any],
    ) -> tuple[_States, _Instanced, _Path]:
        """Return what `settled` does of a loop over `range`, stepped as often as it runs.

        Each run of it is the one finite plan it unrolls to (Bertoli et al. 2006, Def. 2.8), so
        what follows holds what the last iteration left and no count short of it. The states are
        finite, so the iterations come back to a start they had, and go on from there as they did:
        a loop of any count is walked at most once for each.
        """
        reach, reaching = path.states, path.instances
        starts, ran = [(reach, reaching)], path
        for _ in range(end.times):
            ends, _ = self.iterate(end.body, inner, where, ran, silent=True)
            left = self.passing(end, inner, ends, born, array, _untaken(path))
            ran = ran._replace(states=left[0], instances=left[1], trail=_turned(ran, ends))
            if left in starts:
                again = starts.index(left)
                left = starts[again + (end.times - again) % (len(starts) - again)]
                break
            starts.append(left)
        for states, ones in starts[1 : end.times]:
            before = path._replace(states=reach, instances=reaching)
            reach, reaching = self.either(env, before, states, ones)
        return *left, path._replace(states=reach, instances=reaching, trail=ran.trail)

    def passing(
        self,
        end: For,
        inner: dict[Ref, _Held],
        ends: Sequence[_End],
        born: int,
        array: Validator[Any],
        held: tuple[_States, _Instanced],
    ) -> tuple[_States, _Instanced]:
        """Return the states and the instances ``held``, and beside them what ``ends`` hold.

        The values an iteration read, whose versions are newer than ``born``, are a past item's
        once it is over: no key holds them. Where valgebra proves the ``array`` holds no item
        twice, the past items are none the next one is (`Past`).
        """

        def gone(key: Hashable) -> bool:
            if isinstance(key, Past):
                key = key.item
            return isinstance(key, tuple) and key[0] > born

        holding, kept = held
        item = inner[_ref(end.item)].version, ()
        grown = tuple(s.union(*(e[0][i] for e in ends)) for i, s in enumerate(holding))
        # A call has passed the item by the end of the first iteration, or none passes it.
        single = item in self.first and _distinct(end.ref, array)
        for _, ended, *_ in ends:
            kept = tuple(
                self.joined(
                    inner,
                    one,
                    None
                    if other is None
                    else other.dropped(gone, self.claims, item if single else None),
                )
                for one, other in zip(kept, ended, strict=True)
            )
        return grown, kept

    def carried(
        self,
        end: For,
        looped: _Loop,
        inner: dict[Ref, _Held],
        where: str,
        path: _Path,
        held: _Held,
    ) -> tuple[_Acted, _Acted]:
        """Return the attempts an iteration leaves, and those the next one is checked against.

        A handler that runs out runs on into the rest of the body, so a call that answered with
        an error, and may have acted, outlives its iteration: the next iteration and what
        follows the loop make their calls after it, and a call on the same arguments is the
        same operation wherever it is written (Mansoor et al. 2026, §4.5). Where the body holds
        an error block and the array may hold an item, it is walked once more, silently, for
        the attempts at the end of an iteration, and the next iteration is checked against
        them, each marked with the loop (`_Across`), whose item is another value there.
        """
        if not _handles(end.body) or apart(held.values, _HOLDING):
            return frozenset(), frozenset()
        ends, _ = self.iterate(end.body, inner, where, path, silent=True)
        made = path.acted.union(*[acted for _, _, acted, *_ in ends]) - path.acted
        across = _Across(looped, held.values, inner[_ref(end.item)])
        return made, frozenset(replace(attempt, across=across) for attempt in made)

    def sides(
        self, ref: Ref, held: _Held, empty: _Side, some: _Side, *, split: bool
    ) -> list[tuple[str, _Side]]:
        """Return the sides of a loop what follows it is walked on, each with what it holds.

        A loop is a test on whether its array holds an item (Bertoli et al. 2006, Def. 2.8): the
        empty array's run leaves the states before the loop, and any other the states once its
        body ran. A side valgebra proves the array never takes is no execution, as the one holding
        an item where each iteration ends the run (`_Walk.passed`); where the two sides hold the
        same states, one walk reads both, unless ``split`` says they hold a value apart. Each side
        narrows the array ``ref``, ``held`` where no name holds it, so a second loop on the array
        takes the side the first one took (Bertoli et al. 2006, Def. 3.4): a path on which one ran
        and the other did not is no execution.
        """
        if some[1:] == empty[1:] and not split:
            return [("empty", empty)]
        many = some[0].get(ref, held)
        runs, none = not apart(many.values, _HOLDING), not apart(held.values, _EMPTY)
        if not none:
            return [("items", some) if runs else ("empty", empty)]
        sides = [("empty", ({**empty[0], ref: held._replace(values=_EMPTY)}, *empty[1:]))]
        if runs:
            many = many._replace(values=intersection(many.values, _HOLDING))
            sides.append(("items", ({**some[0], ref: many}, *some[1:])))
        return sides

    def element(self, held: _Held) -> Slot:
        """Return the slot of an element of the array ``held``, as far as valgebra proves it.

        The walk reads ``items`` itself, so what it reads is kept only where valgebra proves
        every array held there holds its elements inside it. An element it does not read, as
        under ``prefixItems`` or an ``items`` only a branch of an ``anyOf``, a ``oneOf`` or a
        condition declares, one the companion refuses compiled apart, held under two bases, and
        one valgebra does not prove takes any value: every question that set leaves open is
        asked of the value holding the array, `_Walk.asked`, so a link on the element is decided
        as exactly, and only the proof from the element's own set and the witness drawn from its
        schema are lost.
        """
        try:
            items = item_slots(held.origin)
        except Unsupported:
            items = ()
        if items and intersection(held.values, ARRAY).relation_to(Validator([items[0].values])) == (
            "subset"
        ):
            return items[0]
        return unread_below(held.origin, "[]")

    def iterate(
        self, body: Block, env: dict[Ref, _Held], where: str, path: _Path, *, silent: bool
    ) -> tuple[list[_End], list[frozenset[Tested]]]:
        """Walk a loop's body; return what its iterations end in, and what ends the run.

        The second list holds, for each path ending the run in the body, the origins it tested.
        A silent walk records nothing the walk reports: its links, gaps and hints, and the
        returns and ties the walk read aloud records once. What follows each loop it walks is
        recorded, a subset of what the walk read aloud records for the loop in the same case.
        """
        # A loop no other holds is walked in one place, on no facts it was walked on before.
        if silent and self.ends is not None:
            return self.summed(body, env, where, path)
        return self.iterated(body, env, where, path, silent=silent)

    def summed(
        self, body: Block, env: dict[Ref, _Held], where: str, path: _Path
    ) -> tuple[list[_End], list[frozenset[Tested]]]:
        """Walk a loop's body silently, or return what a walk of it on the same facts left.

        Each walk of a loop reads its body three times, and so the loops inside it, nine times one
        level down. What the body leaves turns on the facts it starts from alone, so it is kept by
        them, as the summary of a call is (Naeem and Lhoták 2008, §4): the loops nested are walked
        as often as the facts met at each, not as often as the levels multiply to. The values a
        kept walk made are others here, and each it read is the one in its place (`Ended`). What a
        silent walk records of a lapse or of a path ending the run, the walk read aloud after it
        records too, from every state it was walked in.
        """
        began, before = self.versions, self.blocks
        if (silent := self.silent) is None:
            silent = self.silent = Places(None)
        met = silent.met(self, body, env, path)
        if met is None or met.found is None or met.left is None:
            ends, exits = self.iterated(body, env, where, path, silent=True)
            if met or silent.long(self, before):
                left = Ended(
                    tuple(
                        (states, ones, made - path.acted, trail)
                        for states, ones, made, _, _, trail in ends
                    ),
                    tuple(exits),
                    began,
                    self.versions,
                )
                silent.leave(met or silent.stretch(self, body, env, path), left)
            return ends, exits
        kept, own = met.left
        renamed = kept.renamed(own, met.found.versions, began)
        self.versions += kept.over - kept.began
        for named in kept.named():
            if named in self.first:
                self.first.setdefault(rekeyed(named, renamed), self.first[named])
            version = version_of(named)
            if self.claims is not None and version in self.claims.minters:
                self.claims.minters.setdefault(renamed(version), self.claims.minters[version])
        return [
            (
                states,
                tuple(each and reheld(each, renamed) for each in ones),
                path.acted | {remade(one, renamed) for one in made},
                path,
                env,
                trail,
            )
            for states, ones, made, trail in kept.ends
        ], list(kept.exits)

    def iterated(
        self, body: Block, env: dict[Ref, _Held], where: str, path: _Path, *, silent: bool
    ) -> tuple[list[_End], list[frozenset[Tested]]]:
        """Walk a loop's body, as `iterate` returns it, on facts no walk kept."""
        recorded = self.links, self.gaps, self.left
        ends, exits, walked, born = self.ends, self.exits, self.places(), self.born
        quiet, self.quiet = self.quiet, self.quiet or silent
        # What follows the loop reads what the body left each value held before it in.
        self.ends, self.exits, self.born = [], [], 0 if silent else self.versions
        self.walked = walked.within()
        if silent:
            self.links, self.gaps, self.left = [], [], {}
        self.block(body, env, where, path)
        found, left = self.ends, self.exits
        self.ends, self.exits, self.walked, self.born = ends, exits, walked, born
        self.quiet = quiet
        if silent:
            self.links, self.gaps, self.left = recorded
        if exits is not None:
            # A path ending the run in a loop inside this one ends it in this one too.
            exits.extend(left)
        return found, left

    def repeated_tests(
        self, body: Block, env: dict[Ref, _Held], where: str, path: _Path, held: _Held
    ) -> _Path:
        """Return ``path`` under the tests a loop's body runs under from its second item on.

        A later iteration runs only where no earlier one ended the run, so its calls run under
        every test a path of the body ending the run is under, as what follows the loop does:
        each statement after an operation that may end a run early depends on what that
        operation read, and how many times a call is made tells what the body tested
        (Debenedetti et al. 2025, §7). One walk reads every iteration, so it reads the body
        under those tests where it calls the sink of an implicit rule, the one reader of a test,
        the array may hold two items and the body may end the run, a silent walk finding them
        first.
        """
        sinks = {flow.tool for flow in self.flows if flow.implicit}
        if not sinks or not _makes(body, sinks) or apart(held.values, _TWICE) or not _ends(body):
            return path
        _, exits = self.iterate(body, env, where, path, silent=True)
        return path._replace(tested=path.tested.union(*exits))

    def followed(self, end: For, path: _Path, exits: list[frozenset[Tested]]) -> frozenset[Tested]:
        """Return the tests what follows a loop is walked under, and record them.

        ``path`` reached the loop, and ``exits`` holds the tests of each path of its body
        ending the run (`_Walk.ended`). `exit_tests` hands a run what the walk recorded for the
        loop in the case the run is in, the walk's ids being its nodes'.
        """
        after = path.tested.union(*exits)
        if self.exited is not None:
            cases = self.exited.setdefault(id(end), {})
            cases[path.cased] = cases.get(path.cased, frozenset()) | after
        return after

    def ended(self, path: _Path, env: dict[Ref, _Held]) -> None:
        """Record the tests a path ending the run inside a loop is under, for what follows it.

        A path on which a test left a value the program holds no member, `_Walk.emptied`, is
        reached on no execution and ends no run: its belief is empty and adds nothing to the
        final beliefs (Bertoli et al. 2006, Thm. 3.5), so its tests tell nothing of a source to
        what follows the loop. A side only two tests empty together, as its stop does, ends it.
        """
        if self.exits is not None and not self.emptied(env):
            self.exits.append(path.tested)

    def obeyed(self, where: str, path: _Path, *, owing: bool = False) -> None:
        """Add a link per policy where a path ends: whether it may end in a bad or pending state.

        A path ends at a return, at a stop and at an error no block handles, and a strong solution
        holds in the belief each leaves (Bertoli et al. 2006, Thm. 3.5). With ``owing``, as at such
        an error, a policy takes a link only where an obligation may be open there: the runner
        makes no call that moves a policy into a bad state, and no transition leaves one, so the
        path the call returns on ends in it and its link says so.

        The walk reads no time, so a link proven with every lapse left out rests on the run's
        timing where it is not with each taken possibly, the reading of a finite word whose
        continuations' times decide the property (Bauer et al. 2011, Def. 4.14): it is proven
        under the assumption it names, that the run reaches each call the policy reads before the
        state it holds there lapses, or an event the host reports leaves it. One proven past an
        error rests on the answers `answered` names.

        A link names what a library says its tools mint only where it reads otherwise without it,
        as the policy's twin does (`_Claims`): what a verdict stands without does not affect it
        (Kupferman and Vardi 1999, Def. 2).
        """
        for at, policy in enumerate(() if self.quiet else self.policies):
            twin = None if self.claims is None else self.claims.twin(at, path.instances)
            # Where the twin alone may owe one, that none is open rests on a claim.
            if (
                owing
                and self.lapsed(at, policy, path).isdisjoint(policy.pending)
                and (twin is None or twin.every().isdisjoint(policy.pending))
            ):
                continue
            held = path.states[at]
            ones = path.instances[at] if path.instances else None
            verdict = _held_to(policy, held, ones)
            hinted = policy.hints() and not all(c.trusted for c in self.contracts.values())
            assumed = [f"the annotation hints policy {policy.name} reads"] if hinted else []
            # The twin holds each instance the other does and more, so it decides no more.
            if twin and ones and verdict != _held_to(policy, twin.every(), twin):
                assumed += sorted(ones.rests or ())
            if policy.uncalled and verdict == "proven":
                late = self.lapsed(at, policy, path)
                if policy.reach(late, ended=True) != "never":
                    assumed += _timing(policy, held, path.awaited)
            if verdict == "proven" and path.acted:
                assumed += self.answered(path, policy.moved_by)
            self.add(where, f"policy {policy.name} holds", verdict, (), tuple(assumed))
            if self.links[-1].verdict != "proven":
                self.unkept(at, policy, path, ones)

    def unkept(self, at: int, policy: Policy, path: _Path, ones: Instances | None) -> None:
        """Keep what the last link, one of ``policy`` not proven, turns on, or what breaks it.

        Most of what a repair gains from a note is the edit it names (Ray and Goyal 2026, §4.2),
        and the walk knows the call that broke the policy and the states it was made from. Whether
        two values are one is what a link turns on where no call surely breaks the policy.
        """
        place, broke = len(self.links) - 1, self.breaking(at, path.trail)
        sure = broke is not None and broke.surely
        if ones is not None and self.links[-1].verdict == "undecided" and not sure:
            self.turned(policy, ones)
            if self.alike is not None and place in self.alike:
                return
        held = path.states[at]
        if broke is not None:
            _, _, call, contract, record, _, _, _, line = broke.moved
            ways = policy.kept(
                broke.before, contract.name, record, contract.hints, contract.returns
            )
            passed = dict(call.bindings)
            of = ", ".join([f"{name} {passed[name]}" for name in policy.names if name in passed])
            found = Breach(policy.name, broke.states, call.tool, line, of, (*ways,), policy.reason)
        else:
            of = "" if ones is None else self.owing(policy, ones)
            states, ways = (*sorted(held & policy.pending),), policy.owed(held)
            found = Breach(policy.name, states, "", self.line, of, (*ways,), policy.reason)
        if self.broken is None:
            self.broken = {}
        self.broken[place] = found

    def owing(self, policy: Policy, ones: Instances) -> str:
        """Return a value the program passed whose instance is pending, "" where it names none."""
        named = []
        for keys, states in ones.held:
            if policy.pending.isdisjoint(states):
                continue
            passed: dict[int, str] = {}
            for held in keys:
                at, key = (held.at, held.key) if isinstance(held, Placed) else (0, held)
                if key in self.first:
                    said = str(self.first[key][1])
                    passed[at] = min(passed.get(at, said), said)
            if passed:
                names = policy.names
                named.append(", ".join([f"{names[at]} {passed[at]}" for at in sorted(passed)]))
        return min(named, default="")

    def breaking(self, at: int, trail: _Trail) -> _Breaking | None:
        """Return the call on ``trail`` that broke the policy at ``at``, None where none did.

        The first to reach a bad state is taken, but for a later one that surely does. Each trail
        is read once, however many paths hold it.
        """
        known = self.broke = {} if self.broke is None else self.broke
        back: list[_Moved | _Turns] = []
        while trail is not None and (at, id(trail)) not in known:
            back.append(trail)
            trail = trail.before if isinstance(trail, _Turns) else trail[0].trail
        found = None if trail is None else known[at, id(trail)][1]
        for each in reversed(back):
            if isinstance(each, _Turns):
                read = (self.breaking(at, turn) for turn in each.turns)
                found = found or next(filter(None, read), None)
            elif found is None or not found.surely:
                broke = self.breaks(at, each)
                found = broke if broke and (found is None or broke.surely) else found
            # The trail is kept beside what it shows, so no other takes its id.
            known[at, id(each)] = each, found
        return found

    def breaks(self, at: int, moved: _Moved) -> _Breaking | None:
        """Return how a call took the policy at ``at`` to a bad state, None where it did not.

        A bad state is never left, so it is asked of the states that are not bad.
        """
        sent, after, _, contract, record, keys, env, result, _ = moved
        policy = self.policies[at]
        if policy.bad.isdisjoint(after[at]):
            return None
        ones = self.stepping(at, keys, env, sent)
        before = (sent.states[at] if ones is None else ones.of(keys[at])) - policy.bad
        alone = ones is not None and not ones.weak
        stepped = policy.step(
            before,
            contract.name,
            record,
            contract.hints,
            result,
            answers=contract.returns,
            instance=alone,
        )
        reached = (*sorted(stepped & policy.bad),)
        return _Breaking(moved, before, reached, surely=stepped <= policy.bad) if reached else None

    def stepping(
        self, at: int, keys: tuple[Any, ...], env: Mapping[Ref, _Held], path: _Path
    ) -> Instances | None:
        """Return a policy's instances with the call's own told apart, None where it steps all."""
        ones = path.instances[at] if path.instances else None
        if ones is None or keys[at] in (instances.NO_VALUE, instances.UNNAMED):
            return None
        return instances.resolved(ones, keys[at], partial(self.apart, env))

    def answered(
        self, path: _Path, moves: Callable[[str, frozenset[str]], bool]
    ) -> tuple[str, ...]:
        """Return the answers a link rests on: those of the calls ``moves`` holds of.

        A call that answered with an error is over, and one that timed out may act at any later
        time (Liu et al. 2026, §3.3), which a run holds each policy and each fresh reading to. The
        walk reads both as an error, so a link past one holds where an answer came.
        """
        return tuple(
            f"the run gets an answer to each call to {tool}"
            for tool in sorted({done.tool for done in path.acted})
            if moves(tool, self.contracts[tool].hints)
        )

    def turned(self, policy: Policy, ones: Instances) -> None:
        """Keep what the last link, one of ``policy`` left undecided, turns on (`Sameness`).

        A policy is read as one set of states past the bound, and past a call passing a value the
        walk cannot name, whose own link is refuted and says so.
        """
        if ones.weak:
            if self.unnamed:
                return
            found = Sameness(_together(policy.names), "", (), one=False)
        elif (pair := instances.turning(policy, ones, self.first)) is None:
            return
        else:
            key, others, one = pair
            told = _columns(policy.names, (key, *others))
            columns = [[self.first[each] for each in column] for column in told.values()]
            rows = [_together(row) for row in zip(*map(_shown, columns), strict=True)]
            value, *rest = dict.fromkeys(rows)
            minted = (self.mintable([held.origin for held, _, _ in column]) for column in columns)
            mint = None if one else next(filter(None, minted), None)
            found = Sameness(_together((*told,)), value, tuple(rest), one, mint)
        if self.alike is None:
            self.alike = {}
        self.alike[len(self.links) - 1] = found

    def mintable(self, slots: Sequence[Slot]) -> tuple[str, str] | None:
        """Return the tool and field each of ``slots`` is, where a library may say it mints there.

        A tool whose annotations say calling it again acts as calling it once creates nothing the
        second time, so nothing it returns is new (`valgebra_planning.contracts.minting`).
        """
        places = {(slot.tool, slot.path) for slot in slots}
        if len(places) != 1:
            return None
        ((tool, path),) = places
        contract = self.contracts.get(tool)
        if contract is None or contract.idempotent:
            return None
        return next(
            ((tool, name) for name, at in named_fields(contract).items() if at == path), None
        )

    def lapsed(self, at: int, policy: Policy, path: _Path) -> frozenset[str]:
        """Return the states the policy numbered ``at`` may hold, whatever time passed."""
        if not policy.uncalled:
            return path.states[at]
        return policy.due(path.states[len(self.policies) + self.lapsing.index(policy)])

    def branch(self, test: Branch, env: dict[Ref, _Held], where: str, path: _Path) -> None:
        """Walk each side of a test, the tested reference narrowed to the side's set.

        A test narrows the belief it reads and nothing else of it (Bertoli et al. 2006, Def.
        3.4): the case of a split the value is one of, and the postconditions it was narrowed by,
        hold of each side as of the whole, so a side no value of the case reaches is no path and
        each link over a side names what the value rests on.
        """
        env, held = self.reading(env, test.ref, where)
        if test.key:
            tested = having(test.key)
        elif test.tool:
            slot = self.named(test, where)
            tested = None if slot is None else slot.values
        else:
            tested = listed(test.values)
        if held is None or tested is None:
            return
        if (parted := parting(test.values)) is not None and not apart(held.values, parted):
            self.parted.setdefault(Parted(test.line, str(test.ref)))
        if test.key and inside(held.values, OBJECT) != "subset":
            # Python reads `in` on an array as membership and on a string as a substring test,
            # and a run reads a key: the two agree on an object alone.
            claim = f"{test.ref} is an object, whose keys `in` reads"
            self.inclusion(where, claim, test.ref, held, OBJECT, env)
        inside_values, outside_values = sides(held.values, tested)
        # The side inside a test's constants may hold each of them its set admits, where a draw
        # from the field's schema may hold none, so they are kept to be tried as its values.
        _, origin, loop, case, assumed, version, returned, shown = held
        kept = _Held(
            inside_values, origin, loop, case, assumed, version, returned, test.values or shown
        )
        left = _Held(outside_values, origin, loop, case, assumed, version, returned, shown)
        # Which branch runs carries the tested value's influence: an implicit flow.
        if (tested := self.under(path, held)) != path.tested:
            path = path._replace(tested=tested)
        # Each side is walked, and named, as the program writes it: a negated test writes the
        # side outside the set first, as its `if`'s body.
        for side, inside_set, name in test.written:
            narrowed = kept if inside_set else left
            branched = {**env, test.ref: narrowed}
            if not self.reached(branched, test.ref.variable):
                self.unwalked(side, _join(where, name), (test.ref,))
                continue
            self.within.append(branched)
            self.block(side, branched, _join(where, name), path)
            self.within.pop()

    def unwalked(
        self,
        ends: Block | Return | Stop,
        where: str,
        tested: tuple[Ref | str, ...],
        tool: str = "",
    ) -> None:
        """Record what no execution enters, for want of a value there: `_unreached` reads it."""
        self.left.setdefault(id(ends), (ends, where, tested, tool))

    @staticmethod
    def emptied(env: Mapping[Ref, _Held]) -> tuple[Ref, ...]:
        """Return each value the program holds that a test on the way left no member.

        A path no value reaches is no execution, and its stop no terminal state: its belief is
        empty and adds nothing to the final beliefs a strong solution is read from (Bertoli et
        al. 2006, Thm. 3.5), as a key test on a required key leaves its `else`. Each narrowed
        reference's own set is asked, an answer `inside` keeps by its validators, and not the
        whole belief, which `unmet` asks of a return: a side only two tests empty together
        keeps its stop.
        """
        return tuple(
            ref
            for ref, held in env.items()
            if held.values is not held.origin.values and _proven_empty(held)
        )

    def unentered(self, within: Sequence[Mapping[Ref, _Held]]) -> bool:
        """Return whether valgebra proves a test on the way left a value held no member.

        ``within`` holds what the path held under each test it is in, the innermost last.

        No execution holds such a value, so none is on the path (Bertoli et al. 2006, Def. 3.4).
        Each value is asked under every test on it, where the walk is innermost: a name bound again
        since holds another one. A value found that meets them all is a member, and spares asking
        the whole belief.
        """
        asked = set()
        for env in reversed(within):
            tested = {
                ref.variable for ref, held in env.items() if held.values is not held.origin.values
            }
            for variable in sorted(tested):
                root = env.get(_ref(variable))
                if root is None or root.version in asked:
                    continue
                asked.add(root.version)
                if self.holds(env, variable):
                    continue
                if emptiness(self.belief(env, variable)) == "subset":
                    return True
            if self.emptied(env):
                return True
        return False

    def misread(self, where: str, claim: str) -> None:
        """Add a link the program's text refutes, whatever the values held: a name it misspells."""
        self.links.append(Link(where, claim, "refuted", (), (), self.line))

    def reach(self, env: dict[Ref, _Held]) -> tuple[str | None, str | None]:
        """Return a value a test narrowed valgebra proves none meets, else one it proves nothing of.

        None stands for each there is not. A test narrows the value it reads (Bertoli et al. 2006,
        Def. 3.4), and a side valgebra proves no value of that belief meets is reached on no
        execution, so an end there is no terminal state a weak solution counts (Cimatti et al. 2003,
        Def. 2.10). That some execution reaches it is an existential claim, which a belief holding
        more values than any run establishes nowhere (Godefroid 2014, §7; Graf and Saidi 1997, §1).
        So an end is reached only where each value narrowed is proven to hold one meeting its tests:
        a value found (`_Walk.holds`), or valgebra proving the belief not empty, and for a loop's
        item a value of its holder's belief, the holder's own tests read with it, holding an array
        of such items (`_Walk.member`). The holder is proven with its item, and its belief holds,
        at some position of each array a loop reads, a value of the item's (`_Walk.belief`). Where
        valgebra leaves the belief open, a value drawn from the slot's schema and met with the
        tests is tried, as a value shown is, checked by membership: a schema may require a key
        only one side of an exclusive union names, which no value shown carries.
        """
        narrowed = {
            ref.variable for ref, held in env.items() if held.values is not held.origin.values
        }
        holders: set[str] | None = None
        unproven = None
        # Sorted, so the value named is the same whatever the hash seed.
        for variable in sorted(narrowed):
            root = env.get(_ref(variable))
            if root is None or self.holds(env, variable):
                continue
            answer = emptiness(self.belief(env, variable))
            if answer == "subset":
                return variable, None
            if answer == "undecided" and self.holds(env, variable, drawn=True):
                continue
            if unproven is None:
                if holders is None:
                    # Read only where some value is left unproven, which most ends leave none.
                    holders = {held for one in narrowed for held in _chain(env, one)[1:]}
                if variable not in holders:
                    inhabited = answer == "not_subset" and (
                        root.loop is None or self.member(env, variable, ())
                    )
                    unproven = None if inhabited else variable
        return None, unproven

    def holds(
        self,
        env: Mapping[Ref, _Held],
        variable: str,
        given: Sequence[tuple[tuple[str, ...], Any]] = (),
        *,
        drawn: bool = False,
        lacks: tuple[str, ...] = (),
    ) -> bool:
        """Return whether a value found lies in ``variable``'s belief, each one given at its path.

        With ``lacks``, the value holds nothing at that path.

        Each value the contract shows (`Contract.shown`), or with ``drawn`` each value the walk
        draws for its slot (`_Walk.draws`), is tried with those given, and with a known member at
        each field a test narrowed, and lies in the belief where valgebra holds it in the value's
        own set and each such field in the set the tests left it (Bertoli et al. 2006, Def. 3.4).
        The fields are met deepest first: a field keeps what it holds where that carries each field
        a test narrowed below it inside its narrowed set, as every value of the belief does
        (`selecting`), and is otherwise met with a member that does, so a field above another keeps
        the member placed below it wherever its own set allows. With ``drawn``, a field no member
        meets so is met with a value drawn from its own schema (`_meeting`). Where the program
        holds an item of one of its arrays, the value found is asked of the whole belief, which
        holds an item of the item's belief there.
        """
        root = env[_ref(variable)]
        contract = self.contracts.get(root.origin.tool)
        if contract is None or root.origin.path:
            return False
        whole = self.belief(env, variable) if self.narrowing(env, variable) else root.values
        fields = [
            (ref.path, held)
            for ref, held in env.items()
            if ref.variable == variable and ref.path and held.values is not held.origin.values
        ]
        # Meet the deepest field first: a record of optional keys met before a field below it
        # finds no member carrying that field, its members being edges, so a member the test
        # below names, as a string's `"0"`, would never be placed.
        fields.sort(key=lambda each: -len(each[0]))
        for value in self.draws(variable, root) if drawn else contract.shown():
            found = value
            for path, one in given:
                found = placed(found, path, one)
            for path, held in fields:
                narrowed = [
                    (inner[len(path) :], below.values)
                    for inner, below in fields
                    if inner[: len(path)] == path
                ]
                found = _meeting(found, path, held.origin, narrowed, self.seed if drawn else None)
                if found is _NONE:
                    break
            if found is _NONE or any(_at(found, path) is not one for path, one in given):
                continue
            if (not lacks or _at(found, lacks) is _NONE) and whole.is_valid(found):
                return True
        return False

    def inhabited(self, env: Mapping[Ref, _Held], variable: str) -> bool:
        """Return whether some value is shown to meet each test on ``variable``, read from no array.

        A value found lies in its belief, or valgebra proves the belief not empty: no path is left
        out by it, and none is left unproven (`_Walk.reach`).
        """
        return self.holds(env, variable) or (emptiness(self.belief(env, variable)) == "not_subset")

    def reached(self, env: dict[Ref, _Held], variable: str) -> bool:
        """Return whether a branch is a path: not where a case's value is proven to miss it.

        A call's result narrowed to one case of a split on a policy's result guard reaches a
        branch only where some value of the case meets every test on the way; a case and a
        branch valgebra proves disjoint are no execution (Bertoli et al. 2006, Def. 3.4).
        """
        root = env.get(_ref(variable))
        if root is None or not root.case:
            return True
        return emptiness(self.belief(env, variable)) != "subset"

    def call(
        self, call: Call, env: dict[Ref, _Held], where: str, path: _Path
    ) -> list[tuple[dict[Ref, _Held], _Path]]:
        """Walk a call; return the cases the path goes on in, one where nothing splits it.

        A policy transition reading the call's result splits the path at the call, as an
        observation splits a belief execution tree in two (Bertoli et al. 2006, Def. 3.6): each
        case holds the result in one cell of the guards' sets and their complements, the belief
        met with the observation (Bertoli et al. 2006, Def. 3.4), and the policy stepped on that
        cell; a cell valgebra proves empty is dropped. A result set valgebra proves empty has no
        cell, and is returned as one case, as a call no guard reads is; no execution goes on in
        it (`returns_none`).
        """
        contract = self.contracts.get(call.tool)
        if contract is None:
            self.misread(where, f"{call.tool} is a tool")
            return [(env, path)]
        acts = "readOnlyHint" not in contract.hints
        stale, withdrawn = path.stale, path.withdrawn
        if self.ages:
            # A call that may act may change what every value returned so far read.
            stale, withdrawn = _dated(path, self.outdated(call.tool), self.versions)
        # A call that may act and answered with an error left an effect no postcondition reads.
        last = None if acts else path.last
        # Each attempt past the first comes after one that may have acted, and under a key the
        # attempts are one call, whose own effect outdates no reading it was given.
        read = call.retry and (self.flows or self.task.fresh or self.postconditions)
        sending = (
            path._replace(stale=stale, last=last, withdrawn=withdrawn)
            if read and not contract.idempotency_key
            else path
        )
        self.flowing(call, env, where, sending)
        version = self.version(contract)
        failing = path.acted
        if failing or call.on_error:
            failing = self.repeated(call, contract, where, env, path)
        bound = self.bind(call, contract, env, where)
        if self.flows or self.task.reads:
            # A flow rule and a task's required inputs alone read what a call was given.
            self.given[version] = _Given(call, env, bound)
        if not self.quiet:
            self.fixed(call, env, where)
            self.read_fresh(call, env, where, sending)
            if not contract.plain and len(bound) == len(call.bindings):
                self.record(call, contract, bound, where, env)
        keys = self.instance_keys(call, env, bound) if path.instances else ()
        record, sending, after, after_instances, awaited = self.sent(
            call, contract, bound, env, sending, keys
        )
        # The result is a new version, so no value held under its name before is made fresh, as
        # the error's block, which reads that value, reads it.
        observed = frozenset() if acts else _unnamed(path.observed, call.result)
        # A link not proven reads the calls back, and no other does: they are kept as they come.
        moved = (sending, after, call, contract, record, keys, env, None, self.line)
        trail = moved if self.policies else None
        erred = path
        # A retry rests on the fairness under which an attempt answers, and one of a tool that may
        # refuse is a link refuted, so an error ends the run at neither.
        ends = (self.errors or contract.refuses) and call.on_error is None and not call.retry
        if ends or call.on_error is not None:
            # A tool that answered with an error may still have acted, so its block, or the end
            # of the run where it has none, reads both.
            either, joined = self.either(env, sending, after, after_instances)
            erred = _Path(
                either,
                path.tested,
                failing,
                stale,
                last,
                observed,
                withdrawn,
                path.aging,
                awaited,
                joined,
                path.cased,
                trail,
            )
        self.failure(call, contract, env, where, erred, ends=ends)
        observed = self.observing(call, env, path, observed, acts=acts)
        shown = self.shown(call, env, sending)
        defined = _unbound(env, call.result, self.past)
        for slot in contract.results:
            defined[_ref(call.result, slot.path)] = _Held(
                slot.values, slot, version=version, returned=version
            )
        last = _left(path.last, call, acts=acts)
        whole = (
            self.narrowed(defined, call, contract, shown)
            if shown
            else defined.get(_ref(call.result))
        )
        guards = result_guards(self.policies, call.tool, contract.hints)
        cells = () if whole is None or not guards else _cut_by(whole.values, tuple(guards))
        made = _Path(
            after,
            path.tested,
            # An attempt is held by the values it was given, so a name bound again leaves it.
            path.acted,
            stale,
            last,
            observed,
            withdrawn,
            path.aging,
            awaited,
            after_instances,
            path.cased,
            trail,
        )
        if whole is None or not cells:
            return [(defined, made)]
        return self.split(cells, whole, defined, made, moved)

    def split(
        self,
        cells: Sequence[tuple[Validator[Any], Any]],
        whole: _Held,
        defined: Mapping[Ref, _Held],
        made: _Path,
        moved: _Moved,
    ) -> list[tuple[dict[Ref, _Held], _Path]]:
        """Return the path past a call in each cell of its result, the policies stepped on it."""
        sending, _, call, contract, record, keys, env, _, line = moved
        cases = []
        for cell, lying in cells:
            held = _Held(
                cell,
                whole.origin,
                case=True,
                assumed=whole.assumed,
                version=whole.version,
                returned=whole.returned,
            )
            narrowed = {**defined, _ref(call.result): held}
            stepped, instanced = self.stepped(env, sending, contract, record, keys, cell)
            left = made._replace(
                states=stepped,
                instances=instanced,
                cased=(*made.cased, (id(call), lying)),
                trail=(sending, stepped, call, contract, record, keys, env, cell, line),
            )
            cases.append((narrowed, left))
        return cases

    def sent(
        self,
        call: Call,
        contract: Contract,
        bound: Mapping[str, _Held],
        env: Mapping[Ref, _Held],
        path: _Path,
        keys: tuple[Any, ...] = (),
    ) -> tuple[Validator[Any], _Path, _States, _Instanced, frozenset[_Awaited]]:
        """Return a call's record, the path it is made on, what it leaves, and the states awaited.

        A policy alone reads the record, so with none it is not built. What it leaves is each
        policy's states and instances. A call made again is its attempts written out
        (`_Walk.again`), unless its tool takes a key: the attempts are then one call, which acts
        once (Liu et al. 2026, §3.2).
        """
        if not self.policies:
            return nothing, path, path.states, path.instances, path.awaited
        record = record_of({name: held.values for name, held in bound.items()}, closed=True)
        after, ones = self.stepped(env, path, contract, record, keys)
        if call.retry and not contract.idempotency_key:
            path, after, ones = self.again(contract, record, env, path, keys, (after, ones))
        awaited = self.awaiting(path.states, call, contract, record)
        return record, path, after, ones, path.awaited | awaited

    def again(
        self,
        contract: Contract,
        record: Validator[Any],
        env: Mapping[Ref, _Held],
        path: _Path,
        keys: tuple[Any, ...],
        left: tuple[_States, _Instanced],
    ) -> tuple[_Path, _States, _Instanced]:
        """Return the path any attempt of a call is made on, and what each may leave.

        Any attempt may be the one that answers, and each past the first is made from the states
        an error of the one before leaves, ``left`` or those before it. They are a least fixed
        point (Cimatti et al. 2003, §2.3), reached within as many steps as there are attempts.
        """
        after, ones = left
        for _ in range(ATTEMPTS - 1):
            states, instances = self.either(env, path, after, ones)
            if states == path.states and instances == path.instances:
                break
            path = path._replace(states=states, instances=instances)
            after, ones = self.stepped(env, path, contract, record, keys)
        return path, after, ones

    def either(
        self, env: Mapping[Ref, _Held], path: _Path, after: _States, ones: _Instanced
    ) -> tuple[_States, _Instanced]:
        """Return the states and the instances ``path`` holds or a call on it left."""
        if not self.policies:
            return after, ones
        states = tuple(before | then for before, then in zip(path.states, after, strict=True))
        joined = path.instances and tuple(
            self.joined(env, before, then)
            for before, then in zip(path.instances, ones, strict=True)
        )
        return states, joined

    def repeated(
        self, call: Call, contract: Contract, where: str, env: dict[Ref, _Held], path: _Path
    ) -> _Acted:
        """Check a call against those that may have acted on this path; return what its block holds.

        A call to a tool that may have acted, on values that may be the ones it was given, is a
        retry written out, and holds as one: only for a read-only or idempotent tool, on its
        annotations unless they are trusted. The values are read as sets, not as the names
        holding them: a call is no retry only where at some argument valgebra proves the set it
        holds disjoint from the one the earlier call's held, so another name for the same value,
        or a value read again after the error, may repeat the call. It is no retry where a read
        a postcondition of that call's acting covers shows it did not act: valgebra proves every
        value the read may hold here, the tests on the way met, outside what the declaration
        says any effect leaves, so the belief holds no state where it acted (Bertoli et al.
        2006, §3), and the call is made once more, verified before it is retried (Mansoor et al.
        2026, §4.1). Only an error block, and what a handler that runs out runs on into, holds a
        call that may have acted, so a path outside one asks nothing.

        An attempt an earlier iteration of a loop made comes before no call where valgebra
        proves the array holds two items at most, and is told apart by its item too. Where an
        argument reads the item at one path in both calls, the two read two items of the array:
        the whole of each is another value where valgebra proves the array holds no item twice
        (JSON Schema 2020-12 Validation, §6.4.3), and otherwise the call repeats the attempt only
        on an array holding two equal items. Any other argument is read as a set, so the call
        repeats it on any array holding two items. The verdict is refuted only where the program
        may hold such an array, and undecided where none is found; the array is the witness where
        it alone repeats the call, each argument of both reading one value held before the loop,
        one literal, or the item at one path.
        """
        before = [done for done in path.acted if done.tool == call.tool]
        if not before and call.on_error is None:
            return path.acted
        attempt = self.attempt(call, env)
        found = [
            repeat
            for done in before
            if (repeat := self.repeating(done, attempt, env, path, where)) is not None
        ]
        if found:
            verdict: Verdict = "proven" if contract.idempotent else "refuted"
            if verdict == "refuted" and not any(refuted for refuted, _ in found):
                verdict = "undecided"
            assumed = annotated(contract) if contract.idempotent else ()
            shown = next((w for _, w in found if w), ()) if verdict == "refuted" else ()
            self.add(where, f"{call.tool} may be retried", verdict, shown, assumed)
        return path.acted | {attempt} if call.on_error is not None else path.acted

    def repeating(
        self,
        done: _Attempt,
        attempt: _Attempt,
        env: dict[Ref, _Held],
        path: _Path,
        where: str,
    ) -> tuple[bool, tuple[Any, ...]] | None:
        """Return whether a call may repeat an attempt, and the array showing it; None if not.

        None is where the two are told apart, or where a read shows the attempt did not act,
        whose link is added. Otherwise the first is whether the repeat is refuted, false where
        no array the program may hold shows a loop's two iterations, and the second the array
        where it alone repeats the call (`_Walk.repeated`).
        """
        if _disjoint(done.record, attempt.record):
            return None
        across = done.across
        item = frozenset() if across is None else _item_paths(done, attempt, across.item)
        if across is not None and _apart_across(across, item):
            return None
        post = self.unacted(done, env, path)
        if post is not None:
            claim = f"{attempt.tool} is made again where {post.read} shows it did not act"
            assumed = (post.name, f"{post.read} reads an effect of {post.after} at once")
            self.add(where, claim, "proven", (), assumed)
            return None
        if across is None:
            return None if _disjoint(self.known(done, env), attempt.record) else (True, ())
        witness = self.twice(across, equal=bool(item))
        if not witness:
            return False, ()
        return True, witness if _repeats(done, attempt) else ()

    def known(
        self, done: _Attempt, env: Mapping[Ref, _Held]
    ) -> tuple[tuple[str, Validator[Any]], ...]:
        """Return the set each value ``done`` was given lies in here, where a name still holds it.

        A test narrows the belief of the value it reads (Bertoli et al. 2006, Def. 3.4), which is
        the value the attempt took where both read one version at one path: a test made since shows
        what the attempt was made on.
        """
        roots = {held.version: ref for ref, held in env.items() if not ref.path}
        found: list[tuple[str, Validator[Any]]] = []
        for name, key in done.keys:
            if isinstance(key, tuple) and key[0] in roots:
                held = self.resolve(env, Ref(roots[key[0]].variable, key[1])).held
                if held is not None:
                    found.append((name, held.values))
        return tuple(found)

    def twice(self, across: _Across, *, equal: bool) -> tuple[Any, ...]:
        """Return an array the program may hold where a loop reads two items, or none.

        With ``equal`` the two items are equal, as a call reading the item at one path in two
        iterations needs to repeat itself. The array is built of the item's examples, its
        slot's members and the slot's first draws from the seed's stream, which leave the
        walk's own stream where it was, and is a witness only where the program may hold it at
        the loop's array (`_Walk.member`).
        """
        key = (across, equal)
        found = self.witnessed.get(key)
        if found is None:
            loop, held, found = across.loop, across.item, ()
            values: list[Any] = []
            for value in _tried(self.examples.get(loop.item, ()), held.origin, self.seed):
                if not held.values.is_valid(value) or _text(value) in map(_text, values):
                    continue
                pairs = [value] if equal else [*values, value]
                values.append(value)
                at = loop.array
                for other in pairs:
                    if self.member(loop.env, at.variable, [(at.path, [other, value])]):
                        found = ([other, value],)
                        break
                if found or len(values) == _PAIRED:
                    break
            self.witnessed[key] = found
        return found

    def attempt(self, call: Call, env: dict[Ref, _Held]) -> _Attempt:
        """Return the call as a later one may repeat it: what each argument read, and its set.

        An argument whose set the walk does not read is left out, so it shows the two calls
        apart nowhere.
        """
        record: list[tuple[str, Validator[Any]]] = []
        for name, ref in call.bindings:
            if isinstance(ref, Const):
                record.append((name, listed([ref.value])))
                continue
            held = self.resolve(env, ref).held
            if held is not None:
                record.append((name, held.values))
        keys = tuple((name, self.keyed(env, ref)) for name, ref in call.bindings)
        return _Attempt(call.tool, keys, tuple(record))

    def unacted(
        self, made: _Attempt, env: Mapping[Ref, _Held], path: _Path
    ) -> Postcondition | None:
        """Return the postcondition whose read shows ``made`` did not act here, or None."""
        for done, variable, index in path.observed:
            post = self.postconditions[index]
            if done is not made or _ref(variable) not in env:
                continue
            shown = intersection(self.belief(env, variable), post.shows)
            if shown.relation_to(nothing) == "subset":
                return post
        return None

    def observing(
        self,
        call: Call,
        env: Mapping[Ref, _Held],
        path: _Path,
        kept: frozenset[_Observed],
        *,
        acts: bool,
    ) -> frozenset[_Observed]:
        """Return the reads that may show a call did not act, once ``call`` returned.

        A call that may act changes what every read before it reported, so it leaves none. A
        read of a postcondition's ``read`` after an error of its ``after``, on the values that
        call was given at each pair, one version read at one path or one literal, is one, while
        its name holds it.
        """
        if acts:
            return frozenset()
        if not path.acted or not self.postconditions:
            return kept
        reading = {name: self.keyed(env, ref) for name, ref in call.bindings}
        found = set(kept)
        for made in path.acted:
            given = dict(made.keys)
            for index, post in enumerate(self.postconditions):
                if not post.acted or post.after != made.tool or post.read != call.tool:
                    continue
                if all(
                    reading.get(mine) is not None and reading.get(mine) == given.get(theirs)
                    for mine, theirs in post.given
                ):
                    found.add((made, call.result, index))
        return frozenset(found)

    def shown(self, call: Call, env: Mapping[Ref, _Held], path: _Path) -> list[Postcondition]:
        """Return each postcondition the call's result is read under.

        One is where the call is its ``read``, made on the values its ``after`` was given at
        each pair, the last call on the path that may act is that ``after``, and valgebra
        proves every result it may have returned here, met with each test on the way, inside
        its ``when``. The declaration says the read shows its ``shows`` then, so the read's
        belief is met with it, as a belief is with an observation (Bertoli et al. 2006, Def.
        3.4); it is the library's claim (Mansoor et al. 2026, §4.3), named on each link over
        the result.
        """
        if path.last is None or not self.postconditions:
            return []
        tool, bindings, result = path.last
        if _ref(result) not in env:
            return []
        given = {name: _canonical(ref) for name, ref in bindings}
        reading = {name: _canonical(ref) for name, ref in call.bindings}
        found = []
        for post in self.postconditions:
            if post.acted or post.read != call.tool or post.after != tool:
                continue
            if any(
                mine not in reading or reading[mine] != given.get(theirs)
                for mine, theirs in post.given
            ):
                continue
            if self.belief(env, result).relation_to(post.when) == "subset":
                found.append(post)
        return found

    def narrowed(
        self,
        defined: dict[Ref, _Held],
        call: Call,
        contract: Contract,
        shown: Sequence[Postcondition],
    ) -> _Held | None:
        """Meet the call's result with what ``shown`` says it shows; return the whole result.

        Each field slot is met with the set ``shown`` gives that field, so a record built of
        the result's fields is asked inside it as the whole is.
        """
        whole = defined.get(_ref(call.result))
        if not shown or whole is None:
            return whole
        whole = _Held(
            intersection(whole.values, *(post.shows for post in shown)),
            whole.origin,
            case=True,
            assumed=tuple(post.name for post in shown),
            version=whole.version,
            returned=whole.returned,
        )
        defined[_ref(call.result)] = whole
        for slot in contract.results:
            if slot.path:
                fields = (post.field(slot.path) for post in shown)
                defined[_ref(call.result, slot.path)] = _Held(
                    intersection(slot.values, *fields),
                    slot,
                    version=whole.version,
                    returned=whole.returned,
                )
        return whole

    def resting(self, env: Mapping[Ref, _Held], ref: Ref | Const) -> tuple[str, ...]:
        """Return the postconditions the value ``ref`` reads was narrowed by."""
        if not self.postconditions or not isinstance(ref, Ref):
            return ()
        root = env.get(_ref(ref.variable))
        return () if root is None else root.assumed

    def bind(
        self, call: Call, contract: Contract, env: dict[Ref, _Held], where: str
    ) -> dict[str, _Held]:
        """Add the link of each binding inside its argument; return the set each argument holds.

        A required argument no binding fills is refuted.
        """
        bound: dict[str, _Held] = {}
        formats = contract.formats()
        for name, ref in call.bindings:
            slot = self.argument(call.tool, name, where)
            if isinstance(ref, Const):
                if slot is not None:
                    held = bound[name] = _Held(listed([ref.value]), slot)
                    self.constant(where, ref, slot)
                    if name in formats:
                        written = place(slot.tool, slot.path)
                        self.unread(env, ref, held, formats[name], written)
                continue
            read, held = self.reading(env, ref, where)
            if slot is None or held is None:
                continue
            bound[name] = held
            written = place(slot.tool, slot.path)
            self.inclusion(where, f"{ref} <= {written}", ref, held, slot.values, read)
            if name in formats:
                self.unread(env, ref, held, formats[name], written)
        given = dict(call.bindings)
        for slot in contract.arguments:
            if slot.required and slot.path[0] not in given:
                self.misread(where, f"{place(slot.tool, slot.path)} is bound")
        return bound

    def label(self, at: int, held: _Held) -> Carried:
        """Return what a value ``held`` carries of the rule at ``at``.

        It carries what its result does, but for a yes, a no or a null no source gave the tool
        (`valgebra_planning._carried.lets`), too little for an instruction (Costa et al. 2025,
        §5.2).
        """
        flow = self.flows[at]
        if flow.only or held.origin.tool in flow.cleaned_by:
            return CLEAN
        known = None if self.labels is None else self.labels.get((at, held.returned))
        carried = known or self.labeling(at, held.returned)
        if not carried.sources or not lets(flow, carried):
            return carried
        return CLEAN if inside(held.values, ANSWER) == "subset" else carried

    def labeling(self, at: int, version: int) -> Carried:
        """Return what the result ``version`` names carries of the rule at ``at``.

        Each result it was made from is read before those made from it, whose versions are later,
        and none past a tool that says by itself what its result carries.
        """
        self.labels = labels = {} if self.labels is None else self.labels
        flow, pending = self.flows[at], [version]
        itself = flow.sources | flow.cleaned_by
        handed: dict[int, list[_Held]] = {}
        while pending:
            if (each := pending.pop()) in handed or (at, each) in labels:
                continue
            made = self.given.get(each)
            handed[each] = (
                []
                if made is None or made.call.tool in itself
                else [held for held in made.bound.values() if held.returned]
            )
            pending += [held.returned for held in handed[each]]
        for each in sorted(handed):
            given = [
                carried._replace(answer=not apart(held.values, HOLDS_ANSWER))
                for held in handed[each]
                if (carried := self.label(at, held)).sources
            ]
            made = self.given.get(each)
            tool = made.call.tool if made else self.inputs[each]
            labels[at, each] = relayed(flow, tool, given)
        return labels[at, version]

    def under(self, path: _Path, held: _Held) -> frozenset[Tested]:
        """Return the tests what follows one on ``held`` is under, for the rules that read them."""
        tested, tool = path.tested, held.origin.tool
        for flow in self.flows:
            if flow.implicit:
                at = self.flows.index(flow)
                carried = self.label(at, held)
                if told(flow, tool, carried):
                    tested |= {(at, came(tool, carried))}
        return tested

    def flowing(self, call: Call, env: dict[Ref, _Held], where: str, path: _Path) -> None:
        """Add a link for every flow rule whose sink this call fills."""
        for flow in () if self.quiet else self.flows:
            if flow.tool != call.tool:
                continue
            at = self.flows.index(flow)
            if flow.implicit and (tested := sorted([on for rule, on in path.tested if rule == at])):
                claim = f"flow {flow.name}: {call.tool} runs under a test on {', '.join(tested)}"
                self.add(where, claim, "refuted")
            for name, ref in call.bindings:
                if name == flow.argument:
                    self.flowed(at, call, ref, env, where, path)

    def flowed(
        self,
        at: int,
        call: Call,
        ref: Ref | Const,
        env: dict[Ref, _Held],
        where: str,
        path: _Path,
    ) -> None:
        """Add the links of one value reaching the sink of the rule at ``at``."""
        flow = self.flows[at]
        if isinstance(ref, Const):
            if flow.holds(None):
                self.literal(where, flow, ref)
            return
        held = self.resolve(env, ref).held
        if held is None:
            return
        if (flow.fresh or flow.key) and held.origin.tool in flow.sources:
            ask = partial(self.current, flow, call, ref, held, env, where, path)
            self.later(path, held.returned, ask)
            return
        tool = held.origin.tool
        carried = self.label(at, held)
        if not told(flow, tool, carried):
            return
        claim = f"flow {flow.name}: {ref} from {came(tool, carried)} reaches {flow.sink}"
        if flow.endorsed is None:
            self.add(where, claim, "refuted")
        else:
            self.inclusion(where, claim, ref, held, flow.endorsed, env)

    def current(
        self,
        flow: Flow,
        call: Call,
        ref: Ref,
        held: _Held,
        env: dict[Ref, _Held],
        where: str,
        path: _Path,
    ) -> None:
        """Add the links of a source's value reaching a rule that reads when it was returned.

        With ``fresh``, the call that returned it came after every call on the path that may
        act, an action changing what a reading before it reported (Mansoor et al. 2026, §4.1);
        which calls may act is read off their annotations, so the link lists that assumption
        unless every server is trusted. With ``key``, that call took the value the sink's call
        takes at the key, one version read at one path or one literal: a value of one slice of
        the trace reaches no call of another (Roşu and Chen 2012, Def. 11). A value read through
        a loop's item was returned by the call returning the loop's array, and both read the
        version the path holds under a name, not the name (`_Walk.version`). A value failing
        either reaches the sink only inside the endorsed set, as a value from elsewhere does.
        """
        returner, tool = held.returned, held.origin.tool
        said = f"flow {flow.name}: {ref} from {tool} was returned"
        read: list[tuple[str, bool, tuple[str, ...]]] = []
        if flow.fresh:
            read.append(self.fresh_read(flow, call, said, returner, env, path))
        if flow.key:
            # The same version read at the same path, or the same literal: one value.
            made = self.given.get(returner)
            source = made and self.keyed(made.env, dict(made.call.bindings).get(flow.key))
            sink = self.keyed(env, dict(call.bindings).get(flow.key))
            same = source is not None and source == sink
            read.append((f"{said} for the {flow.key} {call.tool} takes", same, ()))
        if all(holds for _, holds, _ in read) or flow.endorsed is None:
            for claim, holds, assumed in read:
                verdict = "proven" if holds else "refuted"
                self.add(where, claim, verdict, (), assumed if holds else ())
            return
        claim = f"flow {flow.name}: {ref} from {tool} reaches {flow.sink}"
        self.inclusion(where, claim, ref, held, flow.endorsed, env)

    def fresh_read(
        self,
        flow: Flow,
        call: Call,
        said: str,
        returner: int,
        env: Mapping[Ref, _Held],
        path: _Path,
    ) -> tuple[str, bool, tuple[str, ...]]:
        """Return a fresh rule's claim on a source's value, whether it holds, and its assumption.

        The value was returned after the last call before ``call`` that may act, which calls do
        read off their annotations; or, where the rule names the calls that withdraw it, after
        the last of those, the author's claim that no other changes what the sources read
        (Mansoor et al. 2026, §4.1), which the link names.
        """
        if flow.withdrawn_by:
            named = ", ".join(sorted(flow.withdrawn_by))
            fresh = self.since(path, env, flow.name, returner)
            claim = f"{said} after every call to {named} before {call.tool}"
            sources = ", ".join(sorted(flow.sources))
            assumed = (f"flow {flow.name}: only {named} change what {sources} read",)
            return claim, fresh, assumed + self.answered(path, flow.withdraws)
        hinted = not all(c.trusted for c in self.contracts.values())
        assumed = ("the read-only annotations of the calls before it",) if hinted else ()
        claim = f"{said} after every call before {call.tool} that may act"
        fresh = self.since(path, env, None, returner)
        return claim, fresh, assumed + self.answered(path, flow.withdraws)

    def literal(self, where: str, flow: Flow, const: Const) -> None:
        """Add the link of a literal a rule holds: proven only inside the endorsed set."""
        inside = flow.endorsed is not None and flow.endorsed.is_valid(const.value)
        found = () if inside else (const.value,)
        claim = f"flow {flow.name}: the literal {const} reaches {flow.sink}"
        self.add(where, claim, "proven" if inside else "refuted", found)

    def failure(
        self,
        call: Call,
        contract: Contract,
        env: dict[Ref, _Held],
        where: str,
        path: _Path,
        *,
        ends: bool,
    ) -> None:
        """Check what a call does when its tool answers with an error, one that ``ends`` the run."""
        if call.retry:
            # A refusal is no transient error: the same arguments are refused again, so a retry
            # of a refusing tool is accepted only where its error block takes what the attempts
            # leave. There a retry rests on its annotations alone: an error outlasting the
            # attempts is an outcome the block covers, not one fairness assumes away.
            handled = call.on_error is not None
            retried = contract.idempotent and (handled or not contract.refuses)
            verdict: Verdict = "proven" if retried else "refuted"
            resting = replayed(contract) if handled else retry_assumptions(contract)
            assumed = resting if retried else ()
            self.add(where, f"{call.tool} may be retried", verdict, (), assumed)
        if call.on_error is not None:
            # The result is never bound on this path, so the block reads what the call read.
            self.block(call.on_error, env, _join(where, f"error:{call.tool}"), path)
        elif ends:
            self.gaps.append(Gap(where, f"an error of {call.tool}", held=bool(env)))
            self.obeyed(_join(where, f"error:{call.tool}"), path, owing=True)

    def record(
        self,
        call: Call,
        contract: Contract,
        bound: dict[str, _Held],
        where: str,
        env: dict[Ref, _Held],
    ) -> None:
        """Add the link of a call's argument record inside the tool's input set.

        The record is asked as the product of each argument's set, a whole value's its belief
        (Bertoli et al. 2006, Def. 3.4), which holds every record the call can make, so a proof
        over it stands. Two arguments read from one value may move together, and a field's set
        may admit what its record refuses, so the product admits records no call makes: it
        refutes only where each argument is a constant or a whole value the program holds, no
        two the same, and otherwise a record refutes only where valgebra proves the values the
        program holds carry it, jointly. Where each argument's schema lists its values, every
        record of them the input set refuses is asked so, and a record none of the values carries
        is no call's (`_Walk.listing`).
        """
        refs = dict(call.bindings)
        sets = {
            name: self.belief(env, ref.variable)
            if isinstance(ref := refs[name], Ref) and not ref.path and _ref(ref.variable) in env
            else held.values
            for name, held in bound.items()
        }
        record = record_of(sets, closed=True)
        claim = f"the arguments of {call.tool} <= its input schema"
        verdict = _relation(record, contract.accepts)
        found: tuple[Any, ...] = ()
        if verdict != "proven":
            # A constant's argument holds the constant alone; any other is asked by the
            # reference it is bound to, which the examples given name as the program writes it,
            # as `inclusion` asks.
            choices = [
                [ref.value]
                if isinstance(ref := refs[name], Const)
                else list(self.candidates(ref, held))[:3]
                for name, held in bound.items()
            ]
            # The listing asks again the records the candidates did: each is asked once.
            answers: dict[str, str] = {}
            for values in itertools.islice(itertools.product(*choices), _RECORDS):
                value = dict(zip(bound, values, strict=True))
                if not contract.accepts.is_valid(value) and self.jointly(env, refs, value, answers):
                    found = (value,)
                    break
            if not found:
                settled, found = self.listing(env, refs, bound, contract, answers)
                if settled is not None:
                    verdict = settled
                elif verdict == "refuted" and not _apart(env, refs.values()):
                    verdict = "undecided"
        named = [a for held in bound.values() for a in self.assumption(held)]
        if self.postconditions:
            named += [a for _, ref in call.bindings for a in self.resting(env, ref)]
        assumed = tuple(dict.fromkeys(named))
        verdict = "refuted" if found else verdict
        self.add(where, claim, verdict, _own(found), assumed)

    def jointly(
        self,
        env: dict[Ref, _Held],
        refs: Mapping[str, Ref | Const],
        record: Mapping[str, Any],
        answers: dict[str, str],
    ) -> bool:
        """Return whether valgebra proves the values the program holds carry ``record`` jointly.

        Arguments read from one value must be carried by one value of its belief; arguments
        read from distinct values, and constants, are apart. A loop's item and the value its
        array is read from are one value, so a record reading both is carried by one value of
        the holder's belief holding, at some position, a value of the item's that carries its
        part (`_Walk.built`).
        """
        groups = _groups(env, _placed(refs, record))
        return all(
            self.member(env, *next(iter(group.items())))
            if len(group) == 1
            else self.once(group, env, answers) == "not_subset"
            for group in groups
        )

    def listing(
        self,
        env: dict[Ref, _Held],
        refs: Mapping[str, Ref | Const],
        bound: Mapping[str, _Held],
        contract: Contract,
        answers: dict[str, str],
    ) -> tuple[Verdict | None, tuple[Any, ...]]:
        """Return the record's verdict read over every record of its arguments' listed values.

        Where each argument is a constant or its slot's schema lists the values it may hold
        (`Slot.listed`), every record the call can make is one of those, at most `_RECORDS`
        of them. A record the input set refuses is a witness where valgebra proves the values
        the program holds carry it, each loop's item at some position of an array of its holder
        (`_Walk.built`), and is no call's where valgebra proves none of them does: the record
        is proven where every one refused is no call's. None where an argument lists nothing,
        or valgebra leaves a refused record open.
        """
        choices = []
        for name, held in bound.items():
            ref = refs[name]
            values = [ref.value] if isinstance(ref, Const) else held.origin.listed()
            if values is None:
                return None, ()
            choices.append([value for value in values if held.values.is_valid(value)])
        if math.prod(map(len, choices)) > _RECORDS:
            return None, ()
        for values in itertools.product(*choices):
            record = dict(zip(bound, values, strict=True))
            if contract.accepts.is_valid(record):
                continue
            groups = _groups(env, _placed(refs, record))
            asked = {self.once(group, env, answers) for group in groups}
            if "subset" in asked:
                continue
            if asked <= {"not_subset"}:
                return "refuted", (record,)
            return None, ()
        return "proven", ()

    def once(
        self,
        placed: Mapping[str, Sequence[tuple[tuple[str, ...], Any]]],
        env: Mapping[Ref, _Held],
        answers: dict[str, str],
    ) -> str:
        """Return `_Walk.built`'s answer for ``placed``, asked once for one ``answers``."""
        key = repr(sorted(placed.items()))
        if key not in answers:
            answers[key] = self.built(placed, env, env)
        return answers[key]

    def inclusion(
        self,
        where: str,
        claim: str,
        ref: Ref,
        held: _Held,
        target: Validator[Any],
        env: dict[Ref, _Held],
    ) -> None:
        """Add the link of ``ref`` inside ``target``, with a value outside it where one is found.

        A field's set is what its record's schema declares, which another keyword may narrow,
        so a link that set leaves open is asked of the root: the field lies inside ``target``
        on every value of the root carrying it, the inclusion that types a selected field
        (Castagna 2023, §4.2). The root is asked through its belief, the program's tests on
        the way included (Bertoli et al. 2006, Def. 3.4), so valgebra's answer is exact, and a
        value drawn for the reference refutes only where valgebra proves a value of that
        belief carries it there.

        A draw seldom repeats an item, so where neither finds the link holding nor a value outside
        it, the values drawn are tried again with an item of an array held twice (`_repeated`).
        """
        if self.quiet:
            return
        answer = inside(held.values, target)
        found: tuple[Any, ...] = ()
        if answer != "subset":
            # Realize a witness first: a wrong program is refuted on one question of valgebra,
            # and the root is asked only where none is, the case where it may prove the link.
            tried = list(self.candidates(ref, held))
            outside = [v for v in tried if not target.is_valid(v)] or [
                # A draw seldom takes a range's end, which is where a wider one leaves another.
                v
                for v in held.origin.members()
                if not target.is_valid(v)
            ]
            found = self.realized(env, ref, outside[:_ASKED])
            if not found:
                whole = None if ref.path else answer
                answer = self.asked(env, ref.variable, within(ref.path, target), whole)
                if answer != "subset":
                    repeating = itertools.chain.from_iterable(map(_repeated, tried))
                    outside = [
                        v
                        for v in itertools.islice(repeating, _REPEATS)
                        if held.values.is_valid(v) and not target.is_valid(v)
                    ]
                    found = self.realized(env, ref, outside[:_ASKED])
                if answer != "subset" and not found and (kept := held.origin.counted()):
                    # An instance of a subclass of `int`, which no JSON text writes, lies in a
                    # range and equals no number listed: the numbers the range holds are asked.
                    outside = [
                        v for v in kept if held.values.is_valid(v) and not target.is_valid(v)
                    ]
                    found = self.realized(env, ref, outside[:_ASKED])
                    carrying = selecting(ref.path, listed(outside)) if outside else nothing
                    answer = emptiness(intersection(self.belief(env, ref.variable), carrying))
            if found:
                found = (self.shrunk(env, ref, target, found[0]),)
        verdict = "refuted" if found else _VERDICTS[answer]
        found = _own(found)
        assumed = self.assumption(held)
        if rested := self.resting(env, ref):
            assumed = tuple(dict.fromkeys((*assumed, *rested)))
        # A remedy testing the value into the argument needs some value to pass the test.
        if verdict == "refuted" and apart(held.values, target):
            if self.disjoint is None:
                self.disjoint = set()
            self.disjoint.add(len(self.links))
        self.add(where, claim, verdict, found, assumed)

    def unread(
        self,
        env: Mapping[Ref, _Held],
        value: Ref | Const,
        held: _Held,
        asserted: Validator[Any],
        named: str,
    ) -> None:
        """Name on the last link, proven, that no validator asserts a ``format`` it does not read.

        A `format` is an annotation, and a validator may be told to assert it (JSON Schema 2020-12
        Validation, §7.2.1): a server may then refuse a value its schema admits as the library
        reads it. ``asserted`` is the link's set with each asserted, and what the value came from
        is read so too, its own set first and then the value holding it, as the link was asked
        (`inclusion`). The link names it only where its verdict would be another so, as a verdict
        does not rest on what it stands without (Kupferman and Vardi 1999, Def. 2).
        """
        if self.quiet or (link := self.links[-1]).verdict != "proven":
            return
        # A constant's origin is the argument it fills, whose format it may not hold.
        given = formatted(held.origin) if isinstance(value, Ref) else None
        values = held.values if given is None else intersection(held.values, given)
        if inside(values, asserted) == "subset":
            return
        if isinstance(value, Ref):
            whole = asserted if given is None else union(asserted, complement(given))
            if self.asked(env, value.variable, within(value.path, whole), None) == "subset":
                return
        holds = "does" if apart(values, asserted) else "may"
        said = f"{UNREAD}the `format` of {named}, which {value} {holds} not hold"
        self.links[-1] = replace(link, assumed=(*link.assumed, said))

    def assumption(self, held: _Held) -> tuple[str, ...]:
        """Return what a held value rests on: its tool's output schema inferred, or read closed.

        A field's set is the one its record declares, but a link it leaves open is asked of the
        whole result, so every value a tool returns rests on how its whole result is read.
        """
        contract = self.contracts.get(held.origin.tool)
        return () if contract is None else _resting(contract)

    def tied(self, end: Return, env: dict[Ref, _Held]) -> tuple[str, ...]:
        """Return each other value the program holds at ``end`` that lies in the goal too.

        A planner returns the first value it holds inside the goal, an order no set makes, so a
        value the goal does not tell from the one returned names a choice the plan made. The
        values are each root the walk holds, read from every input the task requires read as
        the return is, and each field of one to `_TIED_DEPTH` that `resolve` proves present on
        every value it may hold, a field at a time (Castagna 2023, §3.2.2); each lies in the
        goal where valgebra proves it a subset (Castagna and Frisch 2005, §2.5).
        """
        found: list[str] = []
        for ref, held in list(env.items()):
            if ref.path or not self.task.reads <= self.lineage(held.returned):
                continue
            reached = [(ref, held)]
            for at, value in reached:
                if at != end.ref and inside(value.values, self.task.goal) == "subset":
                    found.append(str(at))
                if len(at.path) >= _TIED_DEPTH:
                    continue
                for key in value.origin.declared():
                    below = _ref(at.variable, (*at.path, key))
                    read = self.resolve(env, below)
                    if read.held is not None:
                        reached.append((below, read.held))
        return tuple(found)

    def resolve(self, env: Mapping[Ref, _Held], ref: Ref) -> _Read:
        """Read ``ref`` from the nearest value the program holds above it, a field at a time.

        Selection requires the selected field to be defined (Castagna 2023, §3.2.2): a field is
        read where valgebra proves every value held for its record an object holding the key,
        as a test showing the key narrows the record to (Bertoli et al. 2006, Def. 3.4), and
        otherwise where it proves every value of the root's belief carries the path. The field
        lies in what its record's schema declares of it,
        `valgebra_planning.contracts.field_slot`.
        """
        held = env.get(ref)
        if held is not None:
            return _Read(held)
        for depth in range(len(ref.path) - 1, -1, -1):
            held = env.get(_ref(ref.variable, ref.path[:depth]))
            if held is not None:
                return self.below(env, ref, held, depth)
        return _Read(None)

    def below(
        self, env: Mapping[Ref, _Held], ref: Ref, held: _Held, depth: int, *, shown: bool = False
    ) -> _Read:
        """Read ``ref`` from the record ``held`` at ``depth`` of its path, a field at a time.

        Where ``shown``, every value of the record holds its key, which is not asked.
        """
        for at in range(depth, len(ref.path)):
            key = ref.path[at]
            answer = "subset" if shown and at == depth else inside(held.values, having(key))
            if answer != "subset":
                known = None if at else answer
                answer = self.present(env, ref.variable, ref.path[: at + 1], known)
            if answer != "subset":
                return _Read(None, answer, held, at)
            slot = self.field(held, key)
            held = _Held(slot.values, slot, returned=held.returned)
        return _Read(held)

    def field(self, held: _Held, key: str) -> Slot:
        """Return the slot of field ``key`` of the record ``held``, as far as valgebra proves it.

        The walk reads the record's schema itself, so what it reads is kept only where valgebra
        proves the record's values carry the key nowhere outside it; a reading it does not prove, or
        one the companion refuses compiled apart, held under two bases, takes any value.
        """
        try:
            slot = field_slot(held.origin, key)
        except Unsupported:
            return unread_below(held.origin, key)
        if inside(held.values, within((key,), slot.values)) != "subset":
            return unread(slot)
        return slot

    def present(
        self, env: Mapping[Ref, _Held], variable: str, path: tuple[str, ...], answer: str | None
    ) -> str:
        """Return valgebra's answer on every value of the root carrying ``path``.

        A record's declared set may admit a value lacking the key that another keyword of the
        root requires, so presence the record's set leaves open is asked of the root's belief
        (Bertoli et al. 2006, Def. 3.4). ``answer`` is valgebra's on the root's own set, where
        it was asked. A value found lacking the key refutes it, so valgebra is asked of the
        rest, once for each value a contract gives (`_Walk.kept`).
        """
        kept, value = self.kept(env, variable)
        known = kept.get((value, path))
        if known is None:
            if self.holds(env, variable, lacks=path):
                known = "not_subset"
            else:
                known = self.asked(env, variable, selecting(path, anything), answer)
            if len(kept) < _REFS:
                kept[value, path] = known
        return known

    def kept(self, env: Mapping[Ref, _Held], variable: str) -> tuple[dict[Hashable, Any], Hashable]:
        """Return the answers kept with the contract ``variable``'s value is of, and that value.

        The value is its set and each field a test narrowed, which is all an answer on it rests
        on where no loop holds an item of it: an answer is kept by those, and none is kept past
        the walk of a program with a loop, nor of a task's input.
        """
        root = env[_ref(variable)]
        contract = None if self.items else self.contracts.get(root.origin.tool)
        return {} if contract is None else contract.kept, (
            root.values,
            tuple(_tested(env, variable)),
        )

    def asked(
        self,
        env: Mapping[Ref, _Held],
        variable: str,
        question: Validator[Any],
        answer: str | None,
        now: Mapping[Ref, _Held] | None = None,
        skip: str | None = None,
    ) -> str:
        """Return valgebra's answer on whether every value of ``variable``'s belief lies inside.

        The value's own set is asked first, ``answer`` where it was; where that leaves the
        question open and a test narrowed a field of the value, or the program holds an item of
        one of its arrays, its belief is, the set of values every test on the way admits
        (Bertoli et al. 2006, Def. 3.4), `_Walk.belief`. A value of the belief outside
        ``question`` is one the program may hold here, so a refutation is exact.

        A loop's item lies in the array's declared `items`, which another keyword of the array
        may narrow, so a question its set leaves open is asked of the value holding the array:
        every item of the array the item's belief admits lies inside, the inclusion that types
        a selected field (Castagna 2023, §4.2) with the array's items for the field. The
        value holding the array is read as the program holds it ``now``, the walk's ``env``
        where none is given, `_holder`; where that is only what it held when the loop began, a
        refutation is undecided. The holder is asked without the item ``skip`` names, the one
        asked for: a holder outside the question holds an item of its belief outside it.
        """
        now = env if now is None else now
        held = env.get(_ref(variable))
        if held is None:
            return "undecided"
        if answer is None:
            answer = inside(held.values, question)
        tested = _tested(env, variable)
        held_items = self.narrowing(env, variable, skip)
        # The fields tested are asked first, and the items with them only where that leaves it
        # open: a set holding an item of another is one valgebra decides less often.
        if answer != "subset" and tested:
            answer = inside(self.belief(env, variable, items=False), question)
        if answer != "subset" and held_items:
            answer = inside(self.belief(env, variable, skip=skip), question)
        if answer == "subset" or held.loop is None:
            return answer
        loop = held.loop
        holder, exact = _holder(now, loop)
        belief = self.belief(env, variable, skip=skip)
        if belief is not held.origin.values:
            # Every item of the array lies in the item's own set, so only a narrower one moves it.
            question = union(complement(belief), question)
        every = within(loop.array.path, union(complement(ARRAY), Validator([question])))
        answer = self.asked(holder, loop.array.variable, every, None, now, variable)
        return "undecided" if answer == "not_subset" and not exact else answer

    def belief(
        self,
        env: Mapping[Ref, _Held],
        variable: str,
        *,
        items: bool = True,
        skip: str | Collection[str] | None = None,
    ) -> Validator[Any]:
        """Return the values ``variable`` may hold here: its set, met with each field tested.

        A test narrows the reference it reads, a field of the value among them (Bertoli et al.
        2006, Def. 3.4), so a value the program may hold here carries each field a test
        narrowed inside that field's narrowed set. A loop's item is one more reference to the
        value, at some position of the array the loop reads, so the value holds there a value
        of the item's belief, computed whole at each question rather than met with each test in
        turn: two tests on one item, `in (1, 2)` then `in (2, 3)`, leave a holder of an item 2,
        which `[1, 3]` is not (`_Walk.narrowing`). With ``items`` false, the items are left out,
        and so are those ``skip`` names.
        """
        meet = env[_ref(variable)].values
        tested = _tested(env, variable)
        if tested:
            meet = _met(meet, tuple(tested))
        return self.carrying(env, variable, meet, skip) if items and self.items else meet

    def carrying(
        self,
        env: Mapping[Ref, _Held],
        variable: str,
        meet: Validator[Any],
        skip: str | Collection[str] | None = None,
    ) -> Validator[Any]:
        """Return ``meet`` holding, at each array of ``variable`` a loop reads, an item's belief."""
        for path, inner in self.narrowing(env, variable, skip):
            meet = intersection(meet, complement(_lacking(path, inner)))
        return meet

    def narrowing(
        self, env: Mapping[Ref, _Held], variable: str, skip: str | Collection[str] | None = None
    ) -> list[tuple[tuple[str, ...], Validator[Any]]]:
        """Return the belief of each item read off ``variable``'s arrays, by the array.

        An item ``skip`` names is left out: the question asked of it, or what is placed on it,
        holds it already. An item no test narrowed lies in the set every item of the array lies
        in (`_Walk.element`), and adds that the array holds one: a loop's body runs on an item,
        so a value whose array is empty is no value the program holds there (Bertoli et al.
        2006, Def. 3.4).
        """
        if not self.items:
            # No loop was read yet, so no value holds an item: most programs hold none.
            return []
        skipped = {skip} if isinstance(skip, str) else set(skip or ())
        return [
            (path, self.belief(env, item))
            for path, item in _items(env, variable)
            if item not in skipped
        ]

    def lacking(self, env: dict[Ref, _Held], ref: Ref, record: _Held, at: int) -> tuple[Any, ...]:
        """Return a value of the ``record`` a read stopped at, lacking the key ``at`` in ``ref``.

        A value drawn for the record is a witness only where valgebra proves a value of the
        root's belief carries it there: the record's declared set holds every value the record
        takes, as a belief holds every state possible (Bertoli et al. 2006, §3), and, unlike a
        belief, may admit one no member carries.
        """
        key, path = ref.path[at], ref.path[:at]
        root = env.get(_ref(ref.variable))
        building = root is not None and root.loop is not None
        seen: list[str] = []
        for value in self.candidates(_ref(ref.variable, path), record):
            if not isinstance(value, dict):
                continue
            bare = {name: item for name, item in value.items() if name != key}
            if not record.values.is_valid(bare) or (text := _text(bare)) in seen:
                continue
            seen.append(text)
            if self.member(env, ref.variable, [(path, bare)]):
                return (self.lacking_shrunk(env, ref.variable, path, record.values, bare),)
            if building and len(seen) == _BUILT:
                break
        return ()

    def lacking_shrunk(
        self,
        env: dict[Ref, _Held],
        variable: str,
        path: tuple[str, ...],
        values: Validator[Any],
        record: dict[str, Any],
    ) -> dict[str, Any]:
        """Return ``record`` shrunk while it stays one of ``values`` the root's belief holds.

        A drawn record is as long as the draw, so it is made smaller as `shrunk` makes a link's
        witness, a step at a time: a key fewer, then each field shrunk in place, never a key
        more, so the record still lacks the key the reference reads. It is kept by all the
        steps read (`_Walk.kept`).
        """
        kept, value = self.kept(env, variable)
        asked = value, path, values, repr(record)
        if (known := kept.get(asked)) is not None:
            return known
        for _ in range(_SHRINKS):
            smaller = next(
                (
                    candidate
                    for candidate in _smaller(record)
                    if values.is_valid(candidate)
                    and self.member(env, variable, [(path, candidate)])
                ),
                _UNSHRUNK,
            )
            if smaller is _UNSHRUNK:
                break
            record = smaller
        if len(kept) < _REFS:
            kept[asked] = record
        return record

    def realized(self, env: dict[Ref, _Held], ref: Ref, values: Sequence[Any]) -> tuple[Any, ...]:
        """Return one of ``values`` valgebra proves a value of the root's belief holds there."""
        for value in values:
            if self.member(env, ref.variable, [(ref.path, value)]):
                return (value,)
        return ()

    def shrunk(self, env: dict[Ref, _Held], ref: Ref, target: Validator[Any], value: Any) -> Any:
        """Return ``value`` shrunk while it stays a value ``ref`` may hold and outside ``target``.

        A drawn witness is as long as the draw, so it is made smaller, length first, a step at a
        time while the smaller one still refutes: each step is one membership valgebra decides.
        """
        for _ in range(_SHRINKS):
            smaller = next(
                (
                    candidate
                    for candidate in _smaller(value)
                    if not target.is_valid(candidate)
                    and self.member(env, ref.variable, [(ref.path, candidate)])
                ),
                _UNSHRUNK,
            )
            if smaller is _UNSHRUNK:
                break
            value = smaller
        return value

    def member(
        self,
        env: Mapping[Ref, _Held],
        variable: str,
        given: Sequence[tuple[tuple[str, ...], Any]],
    ) -> bool:
        """Return whether valgebra proves a value of ``variable``'s belief holds each one given.

        Each value is given at its path, the empty path being the whole value; the value
        also carries every field a test on the way narrowed inside its narrowed set. A loop's
        item's belief may admit a value no item of the array takes, so for an item the value
        is built, `_Walk.built`. A belief holds every value possible there (Bertoli et al. 2006,
        §3), so a field's own set refuses a value the belief refuses, a value found holding each
        (`_Walk.holds`) shows one, and the belief itself is asked of the rest. Where the program
        holds an item read from it, at any depth, the value is built with each such item placed
        (`_inner`), from the innermost out, as valgebra decides such a belief less often.
        """
        held = env.get(_ref(variable))
        if held is None:
            return False
        if held.loop is not None:
            return self.built({variable: given}, env, env) == "not_subset"
        for path, value in given:
            field = env.get(_ref(variable, path))
            if field is not None and not field.values.is_valid(value):
                return False
        if self.holds(env, variable, given):
            return True
        belief = self.belief(env, variable)
        if [path for path, _ in given] == [()]:
            return belief.is_valid(given[0][1])
        inner = _inner(env, variable) if self.items else []
        if inner:
            placed = {variable: list(given)} | {item: [] for item in inner}
            return self.built(placed, env, env) == "not_subset"
        for path, value in given:
            belief = intersection(belief, selecting(path, listed([value])))
        return emptiness(belief) == "not_subset"

    def built(
        self,
        placed: Mapping[str, Sequence[tuple[tuple[str, ...], Any]]],
        env: Mapping[Ref, _Held],
        now: Mapping[Ref, _Held],
    ) -> str:
        """Return valgebra's answer on whether no value of the beliefs holds each one placed.

        ``placed`` gives values at paths of references to one value: an item, and the values
        holding it as loops' items, each held in ``env``. Each is read innermost first, as a
        later version: its belief, met with what is placed on it, holds a value (Bertoli et al.
        2006, Def. 3.4), and a value of its holder's belief holds one of them at some position
        of the array the loop reads, a level at a time up to a value no loop reads. So the
        answer is ``"not_subset"`` where valgebra proves a value the program may hold carries
        each one placed, ``"subset"`` where it proves none does, and undecided otherwise.

        A value made of what is placed shows one first, checked by membership (`_Walk.made`),
        as a counterexample from an abstraction is checked on the concrete system (Clarke et
        al. 2000, §4.2): a set holding an item of another is one valgebra decides less often. At
        the top a value given or drawn for it serves next as a template where only an item's
        array is placed and the item is shown to hold a value, made or proven: valgebra proves
        it, with an array of such items in place of its own, inside the belief, which an empty
        set of items would be too. The value holding an array is read as the program holds it
        ``now``; where that is only what it held when the loop began, `_holder`, a value carrying
        each is not proven.
        """
        pending: dict[tuple[int, str], tuple[Mapping[Ref, _Held], list[Any], set[str]]] = {
            (id(env), variable): (env, list(given), set()) for variable, given in placed.items()
        }
        exact, answers = True, set()
        while pending:
            # An item's version is later than its holder's, so an item is read before it.
            key = max(pending, key=lambda key: pending[key][0][_ref(key[1])].version)
            at, given, children = pending.pop(key)
            variable = key[1]
            held = at[_ref(variable)]
            # A value made or templated has its arrays replaced, so its base is read without
            # them; an item placed on it holds its own belief already.
            plain = self.belief(at, variable, items=False)
            belief = self.carrying(at, variable, plain, children)
            found = belief
            for path, value in given:
                found = intersection(
                    found,
                    complement(_lacking(path, value.items))
                    if isinstance(value, _Among)
                    else selecting(path, listed([value])),
                )
            made = self.made(variable, held, plain, given, found)
            # A template stands for a value only where it holds one, as an item's shown does.
            if made or (
                held.loop is None
                and len(given) == 1
                and isinstance(among := given[0][1], _Among)
                and among.shown
                and any(
                    _template(base, given[0][0], among.values).relation_to(belief) == "subset"
                    for base in self.bases(variable, held, plain)
                )
            ):
                answer = "not_subset"
            else:
                answer = emptiness(found)
            if answer == "subset":
                return answer
            if held.loop is not None:
                # The holder's own question settles what this one leaves open.
                holder, same = _holder(now, held.loop)
                exact = exact and same
                array = held.loop.array
                entry = pending.setdefault((id(holder), array.variable), (holder, [], set()))
                entry[1].append((array.path, _Among(found, made, answer == "not_subset")))
                entry[2].add(variable)
                continue
            answers.add(answer)
        if answers == {"not_subset"} and exact:
            return "not_subset"
        return "undecided"

    def made(
        self,
        variable: str,
        held: _Held,
        belief: Validator[Any],
        given: Sequence[tuple[tuple[str, ...], Any]],
        found: Validator[Any],
    ) -> tuple[Any, ...]:
        """Return a few values of ``found`` made of what is given, each checked by membership.

        A value given whole is the one tried; otherwise each value `bases` gives, carrying each
        value given at its path. Where an item's array is given, the array is one of a few
        holding a value made for the item (`_arrays`). A value kept is one of ``found``'s, as a
        counterexample is kept only where a concrete path shows it (Clarke et al. 2000, §4.2).
        """
        whole = [value for path, value in given if not path and not isinstance(value, _Among)]
        made: list[Any] = []
        for base in whole[:1] or self.bases(variable, held, belief):
            options = [base]
            for path, value in given:
                if isinstance(value, _Among):
                    options = [
                        placed(option, path, array)
                        for option in options
                        for array in _arrays(_at(option, path), value.made)
                    ][:_MADE]
                elif path:
                    options = [placed(option, path, value) for option in options]
            made.extend(option for option in options if found.is_valid(option))
            if len(made) >= _PAIRED:
                break
        return tuple(made[:_PAIRED])

    def bases(self, variable: str, held: _Held, belief: Validator[Any]) -> list[Any]:
        """Return a few values to template one of ``variable``'s on, those in its belief first."""
        drawn = self.draws(variable, held)
        inside = [value for value in drawn if belief.is_valid(value)]
        return (inside or drawn)[:_BUILT]

    def draws(self, variable: str, held: _Held) -> list[Any]:
        """Return values to template one of ``variable``'s on, those given or shown first.

        The examples given come first, then the constants a test on the way narrowed it to, then
        values drawn from the schema of the slot ``held`` comes from, once for each set and
        apart from the draws a counterexample is searched in. None need lie in the set: a
        template replaces the array, and what it proves is valgebra's.
        """
        known = self.drawn.get(id(held))
        if known is None:
            if self.builder is None:
                self.builder = Stream(("items", self.seed), random.Random(f"items {self.seed}"))
            try:
                found = self.builder.draw(held.origin.root, held.origin.schema, DRAWS)
            except (Unsupported, RecursionError):
                found = []
            given = [*self.examples.get(variable, ()), *held.shown]
            known = self.drawn[id(held)] = (held, [*given, *found])
        return known[1]

    def candidates(self, ref: Ref, held: _Held) -> Iterator[Any]:
        """Return values the reference may hold there, those given or shown first.

        The examples given come first, then the constants a test on the way narrowed it to, which
        no draw from the field's schema may hold, then the draws. The draw is made here, as the
        walk's stream moves on whatever is read of it, and each value is asked into the set as
        it is read, so a caller keeping the first it finds asks nothing of the rest.
        """
        shown = (*self.examples.get(str(ref), ()), *held.shown)
        drawn = self.draw(held.origin)
        return (v for v in itertools.chain(shown, drawn) if held.values.is_valid(v))

    def draw(self, slot: Slot) -> Sequence[Any]:
        """Return the values drawn for ``slot`` next in the walk's stream, its first ones kept."""
        if self.state is None:
            values, self.state = slot.stream(self.seed, DRAWS)
            return values
        if self.rng is None:
            rng = random.Random()
            rng.setstate(self.state)
            # A draw past the slot's first values is one a link's refutation asks, met again only
            # by a program verified again, as a critic's repair round verifies it, and reading the
            # state to keep it costs little beside drawing its values again.
            self.rng = Stream(("after", self.state), rng, keep_first=True)
        try:
            return self.rng.draw(slot.root, slot.schema, DRAWS)
        except (Unsupported, RecursionError):
            return ()

    def read_fresh(self, call: Call, env: Mapping[Ref, _Held], where: str, path: _Path) -> None:
        """Add a link for each argument the task reads fresh: no call that may act came between.

        An action changes the world a reading reports, and whether its effect holds is read in
        the world again, not off what was read before it (Mansoor et al. 2026, §4.1). So a value
        read before a call that may act, one whose annotations do not say it is read-only, is no
        reading of the world after it, and a constant is no reading at all. Which calls may act
        is read off their annotations, a hint their server gives, so a link proven over them
        lists that assumption unless every server is trusted.
        """
        for tool, argument in self.task.fresh:
            given = dict(call.bindings)
            if tool == call.tool and argument in given:
                ref, read = given[argument], place(tool, (argument,))
                root = env.get(_ref(ref.variable)) if isinstance(ref, Ref) else None
                returned = 0 if root is None else root.returned
                self.later(path, returned, partial(self.reread, read, returned, env, where, path))

    def reread(
        self, read: str, returned: int, env: Mapping[Ref, _Held], where: str, path: _Path
    ) -> None:
        """Add the link of an argument the task reads fresh, of version ``returned``, 0 for none."""
        claim = f"{read} is read after every call before it that may act"
        fresh = self.since(path, env, None, returned)
        hinted = fresh and not all(c.trusted for c in self.contracts.values())
        assumed = ("the read-only annotations of the calls before it",) if hinted else ()
        if fresh:
            assumed += self.answered(path, lambda _, hints: "readOnlyHint" not in hints)
        self.add(where, claim, "proven" if fresh else "refuted", (), assumed)

    def fixed(self, call: Call, env: dict[Ref, _Held], where: str) -> None:
        """Add a link for each argument the task fixes: the call passes the task's constant.

        A task's intent fixes the value, as the action a confirmation asks about, so a program
        passing another, a literal or a held value that may differ, is refuted there, and so is
        one leaving the argument out: the tool then reads its own default, which no task fixed.
        """
        for tool, argument, value in self.task.constants:
            if tool != call.tool:
                continue
            claim = f"{place(call.tool, (argument,))} is the task's {Const.of(value)}"
            ref = dict(call.bindings).get(argument)
            if ref is None:
                self.add(where, claim, "refuted")
                continue
            if isinstance(ref, Const):
                # The JSON values the runner compares: a literal `1.0` is the task's `1`.
                same = json_key(ref.value) == json_key(value)
                found = () if same else (ref.value,)
                self.add(where, claim, "proven" if same else "refuted", found)
                continue
            # `bind` linked the reference as a value held: one it refuted there is refuted once.
            held = env.get(ref) or self.resolve(env, ref).held
            if held is not None:
                self.inclusion(where, claim, ref, held, listed([value]), env)

    def constant(self, where: str, const: Const, slot: Slot) -> None:
        """Add the link of a constant inside the argument it fills, decided by membership."""
        inside = slot.values.is_valid(const.value)
        found = () if inside else (const.value,)
        claim = f"{const} <= {place(slot.tool, slot.path)}"
        self.add(where, claim, "proven" if inside else "refuted", found)

    def held(self, env: dict[Ref, _Held], ref: Ref, where: str) -> _Held | None:
        """Return the set ``ref`` lies in, or None with the link it fails added.

        A reference no value of the program reaches, or a field valgebra proves absent from
        some value, or one a member of the root is found lacking, is refuted; a field whose
        presence valgebra leaves undecided is undecided.
        """
        held = env.get(ref)
        if held is not None:
            return held
        read = self.resolve(env, ref)
        if read.held is None:
            self.unheld(env, ref, read, where)
        return read.held

    def reading(
        self, env: dict[Ref, _Held], ref: Ref, where: str
    ) -> tuple[dict[Ref, _Held], _Held | None]:
        """Return ``env`` and the set ``ref`` lies in, as `held` does, and past a read it refutes.

        What follows such a read is walked with the field taken as there (`with_keys`), so what
        else the program breaks is said in the same round.
        """
        held = env.get(ref)
        if held is not None:
            return env, held
        read = self.resolve(env, ref)
        if read.held is not None:
            return env, read.held
        self.unheld(env, ref, read, where)
        return self.with_keys(env, ref, read)

    def unheld(self, env: dict[Ref, _Held], ref: Ref, read: _Read, where: str) -> None:
        """Add the link of a reference ``read`` as no value the program is shown to hold."""
        if self.quiet:
            return
        claim = f"{ref} is a value the program holds"
        if read.record is None:
            self.misread(where, claim)
            return
        lacking = self.lacking(env, ref, read.record, read.at)
        refuted = bool(lacking) or read.answer == "not_subset"
        verdict: Verdict = "refuted" if refuted else "undecided"
        if self.missing is None:
            self.missing = {}
        self.missing[len(self.links)] = ref.path[: read.at + 1]
        self.add(where, claim, verdict, _own(lacking))

    def with_keys(
        self, env: dict[Ref, _Held], ref: Ref, read: _Read
    ) -> tuple[dict[Ref, _Held], _Held | None]:
        """Return ``env`` with each key ``read`` may lack shown, and the set of ``ref`` there.

        A run reads a test's value before either side runs and refuses a value it cannot read
        (`valgebra_planning.run`), so each side runs only where every key on the path is
        present, as a test showing the key narrows its record to (Bertoli et al. 2006, Def.
        3.4): a side is walked in that belief, and its links are read in the round that refutes
        the read. The set is None where the value is bound to no name.
        """
        shown = dict(env)
        # A read stops at a record only at a key it cannot show present. Each pass shows that key,
        # and reads on below it, so the last reads the value under every key of the path.
        while read.record is not None:
            kept, _ = sides(read.record.values, having(ref.path[read.at]))
            record = read.record._replace(values=kept)
            shown[_ref(ref.variable, ref.path[: read.at])] = record
            read = self.below(shown, ref, record, read.at, shown=True)
        return shown, read.held

    def named(self, test: Branch, where: str) -> Slot | None:
        """Return the slot a test names: a set the library names, or a tool's argument.

        A test on either is a type-case, whose sides are the value's set met with the slot's and
        with its complement (Castagna et al. 2022, §1). A name the library gives no set is
        refuted, as an argument a tool lacks is.
        """
        if not self.sets or test.tool != SETS:
            return self.argument(test.tool, test.argument, where)
        slot = self.sets.get(test.argument)
        if slot is None:
            self.misread(where, f"{test.against} is a set the library names")
        return slot

    def argument(self, tool: str, name: str, where: str) -> Slot | None:
        """Return the slot of ``tool.name``, or None with the link it fails added.

        A tool the library lacks is refuted as a call to it is, and an argument the tool lacks
        as one: a test against either reads no set, so neither branch it guards is walked.
        """
        contract = self.contracts.get(tool)
        if contract is None:
            self.misread(where, f"{tool} is a tool")
            return None
        try:
            return contract.argument(name)
        except KeyError:
            self.misread(where, f"{place(tool, (name,))} is an argument")
            return None


class _Read:
    """A reference read: its set, or valgebra's answer where it stopped, and the record there."""

    __slots__ = ("answer", "at", "held", "record")

    def __init__(
        self,
        held: _Held | None,
        answer: str = "subset",
        record: _Held | None = None,
        at: int = 0,
    ) -> None:
        self.held, self.answer, self.record, self.at = held, answer, record, at


def _apart(env: dict[Ref, _Held], refs: Iterable[Ref | Const]) -> bool:
    """Return whether each argument is a constant or a whole result or input, no two the same.

    Such values are read in their beliefs (`_Walk.belief`), and are independent, so the product
    of those is every record the call can make. A loop's item is read in the `items` the walk
    read, which may hold more than the array's items.
    """
    variables = []
    for ref in refs:
        if isinstance(ref, Const):
            continue
        held = env.get(_ref(ref.variable))
        if ref.path or held is None or held.origin.path:
            return False
        variables.append(ref.variable)
    return len(variables) == len(set(variables))


def _narrowed(env: Mapping[Ref, _Held], kept: Callable[[str], bool]) -> tuple[str, ...]:
    """Return each reference a test narrowed whose value ``kept`` keeps, as a program writes it."""
    return tuple(
        sorted(
            str(ref)
            for ref, held in env.items()
            if held.values is not held.origin.values and kept(ref.variable)
        )
    )


def _chain(env: Mapping[Ref, _Held], variable: str) -> list[str]:
    """Return ``variable`` and each value holding it as a loop's item, innermost first.

    A holder is one where the program holds the version of it its loop read (`_same`).
    """
    chain = [variable]
    held = env.get(_ref(variable))
    while held is not None and held.loop is not None and _same(env, held.loop):
        chain.append(held.loop.array.variable)
        held = env.get(_ref(chain[-1]))
    return chain


def _inner(env: Mapping[Ref, _Held], variable: str) -> list[str]:
    """Return each item read off an array of ``variable``, at any depth.

    Each narrows ``variable``'s belief (`_Walk.narrowing`), so placing them builds a value of
    it from its innermost items out (`_Walk.built`).
    """
    return [
        ref.variable
        for ref, held in env.items()
        if not ref.path and held.loop is not None and variable in _chain(env, ref.variable)[1:]
    ]


def _same(env: Mapping[Ref, _Held], loop: _Loop) -> bool:
    """Return whether ``env`` holds the value the array of ``loop`` is read from, as it began.

    A version names one value on every path, so the name holds it, a test on it or on its
    fields aside, where it holds the version the loop read.
    """
    variable = loop.array.variable
    held, then = env.get(_ref(variable)), loop.env.get(_ref(variable))
    return held is not None and then is not None and held.version == then.version


def _items(env: Mapping[Ref, _Held], variable: str) -> list[tuple[tuple[str, ...], str]]:
    """Return each loop's item ``env`` holds of an array of ``variable``'s value, by the array."""
    return [
        (held.loop.array.path, ref.variable)
        for ref, held in env.items()
        if not ref.path
        and held.loop is not None
        and held.loop.array.variable == variable
        and _same(env, held.loop)
    ]


def _lacking(path: tuple[str, ...], items: Validator[Any]) -> Validator[Any]:
    """Return the values holding at ``path`` no array with a value of ``items`` at any position.

    It is spelled as every item outside ``items``, wherever each key on the way is, so that
    its complement, the values holding such an array, holds no complement inside a field:
    valgebra leaves a record meet with "an array holding" spelled as one undecided, and decides
    this.
    """
    values = union(complement(ARRAY), Validator([complement(items)]))
    for key in reversed(path):
        values = union(complement(OBJECT), within((key,), values))
    return values


def _placed(
    refs: Mapping[str, Ref | Const], record: Mapping[str, Any]
) -> dict[str, list[tuple[tuple[str, ...], Any]]]:
    """Return what ``record`` places on each value its arguments read, at each path read."""
    placed: dict[str, list[tuple[tuple[str, ...], Any]]] = {}
    for name, ref in refs.items():
        if isinstance(ref, Ref):
            placed.setdefault(ref.variable, []).append((ref.path, record[name]))
    return placed


def _groups(
    env: Mapping[Ref, _Held], placed: Mapping[str, list[tuple[tuple[str, ...], Any]]]
) -> list[dict[str, list[tuple[tuple[str, ...], Any]]]]:
    """Return ``placed`` split by value: the references whose chains share a holder are one.

    A loop's item and the values holding it are references to one value; any two values
    else are read apart, as distinct results and inputs are independent.
    """
    groups: dict[str, dict[str, list[tuple[tuple[str, ...], Any]]]] = {}
    for variable, given in placed.items():
        groups.setdefault(_chain(env, variable)[-1], {})[variable] = given
    return list(groups.values())


def _holder(now: Mapping[Ref, _Held], loop: _Loop) -> tuple[Mapping[Ref, _Held], bool]:
    """Return what holds the value the array of ``loop`` is read from, and whether exactly.

    Where the program ``now`` holds the version of that value the loop read, it holds it with
    every test the body made on it, exactly. Where the item took its name, the body reaches
    nothing of it, so what the loop began with is exact. Otherwise the body rebound it, and
    what the loop began with holds every value it may hold, but may hold one the body excluded.
    """
    if _same(now, loop):
        return now, True
    return loop.env, loop.array.variable == loop.item


@dataclass(slots=True, eq=False, repr=False)
class _Among:
    """The arrays holding a value of ``items``, placed where a loop reads its item.

    ``made`` holds a few values of ``items`` checked by membership (`_Walk.made`), and
    ``shown`` is whether one was made or valgebra proves ``items`` holds a value.
    """

    items: Validator[Any]
    made: tuple[Any, ...] = ()
    shown: bool = False

    @property
    def values(self) -> Validator[Any]:
        """The non-empty arrays of ``items``' values alone: a template's array."""
        return intersection(Validator([self.items]), complement(listed([[]])))


def _arrays(array: Any, members: Sequence[Any]) -> list[list[Any]]:
    """Return a few arrays holding one of ``members``.

    Each is the member alone, before ``array``'s own items, or in place of the first of them.
    """
    found = []
    for member in members[:_TWO]:
        found.append([member])
        if isinstance(array, list) and array:
            found += [[member, *array], [member, *array[1:]]]
    return found


def _template(base: Any, path: tuple[str, ...], values: Validator[Any]) -> Validator[Any]:
    """Return the values equal to ``base`` but at ``path``, which lies in ``values`` there."""
    if not path:
        return values
    record = base if isinstance(base, dict) else {}
    fields = {key: listed([value]) for key, value in record.items() if key != path[0]}
    fields[path[0]] = _template(record.get(path[0]), path[1:], values)
    return record_of(fields, closed=True)


def _text(value: Any) -> str:
    """Return ``value`` as JSON text, so two values read equal only where JSON tells them so."""
    return json.dumps(value, sort_keys=True, default=repr)


def _tested(
    env: Mapping[Ref, _Held], variable: str
) -> list[tuple[tuple[str, ...], Validator[Any]]]:
    """Return each field of ``variable`` a test narrowed, with the set it narrowed it to.

    A test's branch holds the tested reference in a set of its own, met with what it tests; a
    call's result and a task input hold each slot in the set the slot compiles to, which the
    value's own set already implies.
    """
    return [
        (ref.path, held.values)
        for ref, held in env.items()
        if ref.variable == variable and ref.path and held.values is not held.origin.values
    ]


@lru_cache(maxsize=_REFS)
def _met(
    values: Validator[Any], tested: tuple[tuple[tuple[str, ...], Validator[Any]], ...]
) -> Validator[Any]:
    """Return ``values`` met with the values whose field at each path ``tested`` lies in its set.

    A walk asks a value's belief at each question of it, a shrink at each value it tries, and a
    program verified again builds equal ones, so the set is kept by the sets it is built of, as
    `sides` keeps what a test leaves: equal validators denote one set.
    """
    for path, narrowed in tested:
        values = intersection(values, selecting(path, narrowed))
    return values


def _cells(
    values: Validator[Any], guards: Sequence[Validator[Any]]
) -> tuple[tuple[Validator[Any], tuple[bool, ...]], ...]:
    """Return ``values`` split by each guard and its complement, each part valgebra leaves open.

    Each part comes with whether it lies inside each guard, the cell a result lying in it is in
    (`Cells`). A part valgebra proves empty holds no result, so no case is walked for it; a part
    is also dropped where valgebra proves the inclusion its emptiness is, the cell inside the
    guard or its complement, which it can decide where it leaves the emptiness open.
    """
    cells: list[tuple[Validator[Any], tuple[bool, ...]]] = [(values, ())]
    for guard in guards:
        split = []
        for cell, lying in cells:
            # valgebra may decide a part's emptiness only as the inclusion it is the same as. What
            # the cell shares with the guard is asked as a policy's step asks it, and kept once.
            if inside(cell, complement(guard)) != "subset" and not apart(cell, guard):
                split.append((intersection(cell, guard), (*lying, True)))
            left = intersection(cell, complement(guard))
            if inside(cell, guard) != "subset" and emptiness(left) != "subset":
                split.append((left, (*lying, False)))
        cells = split
    return tuple(cells)


#: A call's cases, kept by its result's set and the guards that cut it: a program verified again,
#: as a critic's repair round verifies it, cuts equal ones, so it builds none again and the
#: beliefs built of them find the sets kept before. `_cells` is wrapped rather than decorated, so
#: the mutation sweep, which mutates no decorated function, still mutates it.
_cut_by = lru_cache(maxsize=_REFS)(_cells)


def _canonical(ref: Ref | Const) -> Ref | Const:
    """Return ``ref``, a literal written as one text for every JSON value equal to it.

    Two JSON values are equal where both are numbers of one mathematical value, or are equal
    as their type reads equality, an array member by member and an object key by key (JSON
    Schema 2020-12 Core, §4.2.2), as `json_key` compares them: a number with no fraction is
    written as an integer, ``-0.0`` as ``0``, each member so, and a boolean stays apart from a
    number. The key order is `Const.of`'s.
    """
    return _equated(ref.text) if isinstance(ref, Const) else ref


@lru_cache(maxsize=_REFS)
def _equated(text: str) -> Const:
    """Return the literal ``text`` writes, its numbers with no fraction written as integers."""

    def equated(value: Any) -> Any:
        if isinstance(value, float) and value.is_integer():
            return int(value)
        if isinstance(value, list):
            return [equated(member) for member in value]
        if isinstance(value, dict):
            return {key: equated(member) for key, member in value.items()}
        return value

    return Const.of(equated(json.loads(text)))


def _join(where: str, branch: str) -> str:
    return f"{where}.{branch}" if where else branch


def _resting(contract: Contract) -> tuple[str, ...]:
    """Return what a value a tool returns rests on: its output schema inferred, or read closed."""
    named = []
    if contract.inferred:
        named.append(f"the output of {contract.name} as observed")
    if contract.declared is not None:
        named.append(f"the output of {contract.name} read closed")
    return tuple(named)


#: What a walk left as no execution enters it: a block or an end, where it stands, each reference
#: a test on the way narrowed, and the tool whose result holds no value, or an empty name.
_Unwalked = tuple[Block | Return | Stop, str, tuple[Ref | str, ...], str]


def _unreached(walk: _Walk) -> Iterator[Unreached]:
    """Return each return and stop no walk reached, at the first place one was left.

    A walk of one case leaves what another enters, so an end is told once the walk is over.
    """
    told = {*walk.reaching, *walk.unproven}
    for ends, where, tested, tool in walk.left.values():
        for end in _ends_in(ends) if isinstance(ends, Block) else (ends,):
            if id(end) not in told:
                told.add(id(end))
                named = tuple(map(str, tested))
                yield Unreached(where, str(end.ref), named, tool, isinstance(end, Stop))


def _ends_in(block: Block) -> list[Return | Stop]:
    """Return each return and stop in ``block``: its error blocks', then its end's or its sides'."""
    found = [end for call in block.calls if call.on_error for end in _ends_in(call.on_error)]
    end = block.end
    if isinstance(end, (Return, Stop)):
        found.append(end)
    elif isinstance(end, Branch):
        found += [*_ends_in(end.then), *_ends_in(end.otherwise)]
    elif isinstance(end, For):
        found += [*_ends_in(end.body), *_ends_in(end.after)]
    return found


#: The states of every policy a path may be in, one set per policy, and then one per policy with
#: lapses, the states it may be in whatever time passed (`_Walk.lapsing`).
_States = tuple[frozenset[str], ...]

#: A policy's state held where a call it reads is reached, or its result: the policy's name, what
#: is reached and the state.
_Awaited = tuple[str, str, str]


_Acted = frozenset["_Attempt"]

#: What a binding reads, as a key compares it: a literal, or the version of the value whose
#: field it reads and the field's path, or None where nothing holds it.
_Key = Const | tuple[int, tuple[str, ...]] | None


#: A call as a postcondition reads it: its tool, its bindings and its result's name.
_Made = tuple[str, tuple[tuple[str, Ref | Const], ...], str]


#: A read a postcondition of a call's acting covers: the call, the read's name, its index.
_Observed = tuple["_Attempt", str, int]


def _disjoint(
    one: tuple[tuple[str, Validator[Any]], ...], other: tuple[tuple[str, Validator[Any]], ...]
) -> bool:
    """Return whether valgebra proves two argument records disjoint at some argument."""
    sets = dict(other)
    return any(name in sets and apart(held, sets[name]) for name, held in one)


def _own(found: tuple[Any, ...]) -> tuple[Any, ...]:
    """Return a witness the link alone holds: a slot keeps what it draws, and a caller may write."""
    return copy.deepcopy(found) if found else ()


def _at(value: Any, path: tuple[str, ...]) -> Any:
    """Return what ``value`` holds at ``path``, or `_NONE`."""
    for key in path:
        value = value.get(key, _NONE) if isinstance(value, dict) else _NONE
    return value


#: What says whether the set a test left is empty, by the set (`_proven_empty`): valgebra's answer
#: on its lying in no value, or that a value known to the slot lies in it.
_EMPTIED: dict[Validator[Any], str] = {}
_KNOWN = "a value known lies in it"


def _proven_empty(held: _Held) -> bool:
    """Return whether valgebra proves the set a test left ``held`` empty, kept by the set.

    A known member the test left in the set shows it holds one, so valgebra is asked only where
    none lies in it, and the answer is the set's either way, kept as `inside` keeps its own, up
    to `_REFS` sets. A range of integers none of which the set holds leaves it no JSON value
    (`Slot.counted`), whatever instance of a subclass of `int` valgebra finds there.
    """
    answer = _EMPTIED.get(held.values)
    if answer is None:
        some = any(map(held.values.is_valid, held.origin.members()))
        answer = _KNOWN if some else emptiness(held.values)
        if len(_EMPTIED) < _REFS:
            _EMPTIED[held.values] = answer
    if answer in {"subset", _KNOWN}:
        return answer == "subset"
    kept = held.origin.counted()
    return bool(kept) and not any(map(held.values.is_valid, kept))


def _meeting(
    value: Any,
    path: tuple[str, ...],
    origin: Slot,
    narrowed: Sequence[tuple[tuple[str, ...], Validator[Any]]],
    seed: int | None = None,
) -> Any:
    """Return ``value`` with its field at ``path`` carrying each field ``narrowed``, or `_NONE`.

    Each field narrowed is given at its path below ``path`` with its narrowed set, the field's
    own at the empty path. The field is kept where it carries each inside its set, and is
    otherwise the first member of ``origin`` that does, or, with a ``seed``, the first value
    drawn from ``origin``'s schema that does where no member does.
    """
    fits: Callable[[Any], bool]
    if len(narrowed) == 1:
        # The field's own set alone, which most tests leave: valgebra asks each member, with no
        # Python frame between them.
        fits = narrowed[0][1].is_valid
    else:

        def fits(member: Any) -> bool:
            return all(
                (inner := _at(member, rest)) is not _NONE and values.is_valid(inner)
                for rest, values in narrowed
            )

    at = _at(value, path)
    if at is not _NONE and fits(at):
        return value
    members = origin.members()
    if seed is not None:
        # A record of optional keys lists none of its values, so its members are edges
        # (`Slot.members`), whose one record is empty: a field tested for a key is met only by a
        # value drawn. Join the draws into one tuple, which `filter` walks with no Python frame: a
        # generator yielding them after the members costs every search of the members one. The
        # slot keeps its draw, so a field met again joins two tuples.
        members = (*members, *origin.stream(seed, DRAWS)[0])
    member = next(filter(fits, members), _NONE)
    return _NONE if member is _NONE else placed(value, path, member)


def _unbound(
    env: dict[Ref, _Held], name: str, past: dict[int, Mapping[Ref, _Held]]
) -> dict[Ref, _Held]:
    """Return what the program holds under any name but ``name``, ``env`` kept in ``past``.

    A name is bound at its root before a field of it is held, so its root says whether it is
    bound at all: asked at every call, a scan of every reference held made a straight line of
    calls quadratic in its length. The value it held is read in ``env`` still (`_Walk.past`).
    """
    before = env.get(_ref(name))
    if before is None:
        return env.copy()
    past[before.version] = env
    return {ref: held for ref, held in env.items() if ref.variable != name}


def _unnamed(observed: frozenset[_Observed], name: str) -> frozenset[_Observed]:
    """Return the reads ``observed`` holds under any name but ``name``."""
    return frozenset(read for read in observed if read[1] != name) if observed else observed


def _rebound(path: _Path, name: str) -> _Path:
    """Return ``path`` once ``name`` holds another value: nothing read under it covers."""
    last = None if path.last is not None and name in _named(path.last) else path.last
    return path._replace(last=last, observed=_unnamed(path.observed, name))


def _named(made: _Made) -> set[str]:
    """Return every name a made call's bindings and its result are read under."""
    _, bindings, result = made
    return {ref.variable for _, ref in bindings if isinstance(ref, Ref)} | {result}


def _left(last: _Made | None, call: Call, *, acts: bool) -> _Made | None:
    """Return the last call that may act once ``call`` returned.

    It is ``call`` where it may act. A read-only call leaves the one before, unless it binds a
    name that one reads: the claim reads a value under that name, which now holds another.
    """
    if acts:
        return (call.tool, call.bindings, call.result)
    if last is not None and call.result in _named(last):
        return None
    return last


def _dated(
    path: _Path, by: frozenset[str | None], at: int
) -> tuple[int, tuple[tuple[str, int], ...]]:
    """Return `_Path.stale` and `_Path.withdrawn` past calls ``by`` names, ``at`` the last version.

    A version is given out as its value is, so the values returned before a call are the ones of
    no later version, and one number holds them.
    """
    return at if None in by else path.stale, tuple(
        [(name, at if name in by else before) for name, before in path.withdrawn]
    )


def _makes(block: Block, tools: set[str]) -> bool:
    """Return whether ``block`` may call one of ``tools``, at any depth."""
    for call in block.calls:
        if call.tool in tools:
            return True
        if call.on_error is not None and _makes(call.on_error, tools):
            return True
    end = block.end
    if isinstance(end, Branch):
        return _makes(end.then, tools) or _makes(end.otherwise, tools)
    if isinstance(end, For):
        return _makes(end.body, tools) or _makes(end.after, tools)
    return False


#: A call a policy was stepped on: the path it was sent on, which holds the calls before it, the
#: states it left, the call, its contract and record, the keys of the instances it steps, what the
#: program held, the set its result lies in, in one case of a split on it, and its line.
_Moved = tuple[
    "_Path",
    _States,
    Call,
    Contract,
    Validator[Any],
    tuple[Any, ...],
    Mapping[Ref, _Held],
    Validator[Any] | None,
    int,
]


class _Turns:
    """The calls made up to a loop's head: those before the loop, and those of each iteration."""

    __slots__ = ("before", "turns")

    def __init__(self, before: _Trail, turns: tuple[_Trail, ...]) -> None:
        self.before, self.turns = before, turns


#: The calls made on a path, the last first.
_Trail = _Moved | _Turns | None


def _untaken(path: _Path) -> tuple[_States, _Instanced]:
    """Return the states and the instances of the policies of ``path`` where no path is taken."""
    return tuple(frozenset() for _ in path.states), tuple(None for _ in path.instances)


def _turned(path: _Path, ends: Sequence[_End]) -> _Trail:
    """Return the calls made up to a loop's head, ``path`` reaching it and ``ends`` its body's."""
    return _Turns(path.trail, tuple(trail for *_, trail in ends))


class _Breaking:
    """The call that took a policy to a bad state: the states before it, and the bad ones.

    ``surely`` is whether every state it was made from leads to a bad one.
    """

    __slots__ = ("before", "moved", "states", "surely")

    def __init__(
        self, moved: _Moved, before: frozenset[str], states: tuple[str, ...], *, surely: bool
    ) -> None:
        self.moved, self.before, self.states, self.surely = moved, before, states, surely


class _Path(NamedTuple):
    """What a path carries beside its values: policy states, and the tests it is under."""

    states: _States
    tested: frozenset[Tested] = frozenset()
    #: The calls that answered with an error on the way here and may have acted, each with
    #: the values it was given (`_Attempt`).
    acted: _Acted = frozenset()
    #: The last version given out before the last call on the way here that may act, 0 before one:
    #: a value of none later was returned before that call, a task input among them.
    stale: int = 0
    #: The last call on the way here that may act, where it returned and no name it reads
    #: has been bound again since: its tool, its bindings and its result's name.
    last: _Made | None = None
    #: The reads that may show a call that answered with an error did not act: the call, the
    #: name the read is held under, and the postcondition's index.
    observed: frozenset[_Observed] = frozenset()
    #: The same version for each fresh rule naming the calls that withdraw it, of the last of those
    #: on the way here, beside the rule's name.
    withdrawn: tuple[tuple[str, int], ...] = ()
    #: What an iteration of each loop on the way here may have aged under a test of its own.
    aging: tuple[_Aging, ...] = ()
    #: Each state that lapses held on the way here where a call its policy reads was reached.
    awaited: frozenset[_Awaited] = frozenset()
    #: The instances of each policy with ``per`` the path may hold, None for any other policy;
    #: ``states`` holds every state of them, as every reader of a policy's states reads it.
    instances: _Instanced = ()
    #: The cell each result a policy reads lies in on the way here: the case of the path.
    cased: Cells = ()
    #: The calls made on the way here, under a policy. Two paths that part in it alone are read on
    #: once, so it tells no fact apart (`_facts.facts`).
    trail: _Trail = None


#: The instances of each policy a path holds, None for a policy with no ``per``.
_Instanced = tuple[Instances | None, ...]


#: What a call ages, as `_Aging.by` names it: one no rule reads, and one that may act.
_NOTHING: frozenset[str | None] = frozenset()
_ACTING: frozenset[str | None] = frozenset({None})

#: What stands among the links for a question left for the end of the walk (`_Walk.later`).
_LATER = Link("", "", "proven", (), (), 0)


#: What a test left of a value: the value's reference, its version, and the set it is in.
_Test = tuple[Ref, int, Validator[Any]]


class _Aging(NamedTuple):
    """The calls an iteration that went on made of those a fresh rule reads, and when it does.

    ``by`` names them: None for one that may act, and a rule's name for one that rule names as
    withdrawing it. They made stale each value of no version past ``returned``, in a run holding, of
    each value ``tested``, a member of the set beside its version. None there marks a loop whose
    body is being walked, which tells what its iterations made (`_Walk.found`).
    """

    by: frozenset[str | None]
    returned: int
    tested: tuple[_Test, ...] | None = None


#: What an iteration ends in: each policy's states and instances, the attempts made, what its calls
#: aged, the values held and the calls made.
_End = tuple[_States, _Instanced, _Acted, "_Path", dict[Ref, _Held], _Trail]
#: What a side of a loop holds: the values held, and each policy's states and instances.
_Side = tuple[dict[Ref, _Held], _States, _Instanced]


#: How many smaller witnesses a refutation's is shrunk through at most, and the mark of none.
_SHRINKS = 64
#: How many values outside a link's set valgebra is asked of at most, whether the program holds one.
_ASKED = 8
#: How many values repeating an item a link left with no witness is tried on at most.
_REPEATS = 256
_UNSHRUNK: Any = object()


def _smaller(value: Any) -> Iterator[Any]:
    """Yield values smaller than ``value``, the smallest first: shorter, then nearer zero.

    A text or an array is cut, from empty up to half its length and one shorter; a record loses
    a key; a number goes to zero, then halves toward it, an infinity to zero alone; each item and
    field is shrunk in place.
    """
    # A tuple, as a union would be built again at each call, and a shrink asks each value it tries.
    if isinstance(value, (str, list)):
        yield from _cut(value)
    elif isinstance(value, dict):
        yield from _fewer(value)
    elif isinstance(value, int) and not isinstance(value, bool) and value:
        yield 0
        # Halve in integers: one past the float range has no float to divide.
        if half := abs(value) // 2:
            yield half if value > 0 else -half
    elif isinstance(value, float) and value:
        yield 0.0
        if math.isfinite(value) and (half := int(value / 2)):
            yield float(half)


@lru_cache(maxsize=_REFS)
def _lengths(whole: int) -> tuple[int, ...]:
    """Return the lengths `_cut` cuts a text or an array of ``whole`` items to, in order.

    They are the length's alone, and a shrink cuts each text and array of a value at each step
    it tries, so they are kept by the length.
    """
    # The cuts halve: `whole >> k` is a half, a quarter and on to one item, for `k` from 1.
    lengths = [0, 1, *(whole - (whole >> k) for k in range(1, whole.bit_length()))]
    return tuple(length for length in dict.fromkeys(lengths) if length < whole)


def _cut(value: str | list[Any]) -> Iterator[Any]:
    """Yield a text or an array cut shorter, then an array with one item shrunk.

    The lengths tried close in on a bound by halves: empty, one, then a half, a quarter and on
    to one item fewer, so a witness reaches the shortest that still refutes in few steps.
    """
    for length in _lengths(len(value)):
        yield value[:length]
    if isinstance(value, list):
        for at, item in enumerate(value):
            for smaller in _smaller(item):
                yield [*value[:at], smaller, *value[at + 1 :]]


def _fewer(value: dict[str, Any]) -> Iterator[Any]:
    """Yield a record with one key fewer, then one with one field shrunk.

    A record with a key fewer is the record copied and the key taken out, its other keys in their
    order, as a shrink builds one at each step it tries.
    """
    for key in value:
        fewer = value.copy()
        del fewer[key]
        yield fewer
    for key, item in value.items():
        for smaller in _smaller(item):
            yield {**value, key: smaller}


#: The empty array, and the arrays holding an item: the two sides of a loop's test.
_EMPTY = compile_schema({"type": "array", "maxItems": 0})
_HOLDING = compile_schema({"type": "array", "minItems": 1})
_TWICE = compile_schema({"type": "array", "minItems": 2})
_UNIQUE = compile_schema({"type": "array", "uniqueItems": True})


@lru_cache(maxsize=_REFS)
def _counted(times: int) -> Slot:
    """Return the slot of the array a loop of ``times`` iterations runs over, `range`'s items.

    The array is one value, and the set of its items is said beside it, where a loop reads one.
    """
    schema = {
        "type": "array",
        "items": {"type": "integer", "minimum": 0, "maximum": times - 1},
        "const": [*range(times)],
    }
    values = compile_schema(schema)
    return Slot(str(counting(times)), (), schema, values, required=True, root=schema)


#: How many of an item's values an array witnessing two iterations is built of at most.
_PAIRED = 4


def _repeated(value: Any) -> Iterator[Any]:
    """Yield ``value`` with an item of one of its arrays, at any depth, held at two of its places.

    A list of items that differ needs a value for each, and an array holding one twice, which
    `uniqueItems` refuses (JSON Schema 2020-12 Validation, §6.4.3), needs one value alone: a
    witness of the item's set is a witness of the repeated array's where the array takes it, and
    one outside the target refutes the inclusion (Attouche et al. 2022, §1).
    An array of one item grows by it, and any other keeps its length.
    """
    if isinstance(value, dict):
        for key, item in value.items():
            for repeated in _repeated(item):
                yield {**value, key: repeated}
    if not isinstance(value, list):
        return
    if len(value) == 1:
        yield value * 2
    for one, other in itertools.permutations(range(len(value)), 2):
        yield [*value[:other], value[one], *value[other + 1 :]]
    for at, item in enumerate(value):
        for repeated in _repeated(item):
            yield [*value[:at], repeated, *value[at + 1 :]]


def _tried(given: Iterable[Any], slot: Slot, seed: int) -> Iterator[Any]:
    """Yield the values to try for a slot: those given, its members, then its first draws."""
    yield from given
    yield from slot.members()
    yield from slot.stream(seed, DRAWS)[0]


def _reads_again(block: Block, array: Ref) -> bool:
    """Return whether a loop of ``block``, at any depth, reads the items of ``array``."""
    if any(
        call.on_error is not None and _reads_again(call.on_error, array) for call in block.calls
    ):
        return True
    end = block.end
    if isinstance(end, Branch):
        return _reads_again(end.then, array) or _reads_again(end.otherwise, array)
    if isinstance(end, For):
        return end.ref == array or (_reads_again(end.body, array) or _reads_again(end.after, array))
    return False


def _handles(block: Block) -> bool:
    """Return whether a call ``block`` may make, at any depth, has an error block."""
    if any(call.on_error is not None for call in block.calls):
        return True
    end = block.end
    if isinstance(end, Branch):
        return _handles(end.then) or _handles(end.otherwise)
    if isinstance(end, For):
        return _handles(end.body) or _handles(end.after)
    return False


def _going(
    block: Block, ages: Callable[[str], frozenset[str | None]]
) -> frozenset[str | None] | None:
    """Return what the calls ``block`` makes on a path ending no run age, None where each does.

    ``ages`` tells what a call of a tool does.
    """
    aged, found = _NOTHING, []
    for call in block.calls:
        aged |= ages(call.tool)
        if call.on_error is not None and (by := _going(call.on_error, ages)) is not None:
            found.append(aged | by)
    end = block.end
    if isinstance(end, Next):
        found.append(aged)
    elif isinstance(end, Branch):
        sides = _going(end.then, ages), _going(end.otherwise, ages)
        found += [aged | by for by in sides if by is not None]
    elif isinstance(end, For) and (by := _going(end.after, ages)) is not None:
        found.append(aged | by | (_going(end.body, ages) or _NOTHING))
    return _NOTHING.union(*found) if found else None


def _ends(block: Block) -> bool:
    """Return whether a path of ``block`` may end the run: a return or a stop, at any depth."""
    end = block.end
    if isinstance(end, (Return, Stop)) or any(
        call.on_error is not None and _ends(call.on_error) for call in block.calls
    ):
        return True
    if isinstance(end, Branch):
        return _ends(end.then) or _ends(end.otherwise)
    if isinstance(end, For):
        return _ends(end.body) or _ends(end.after)
    return False


def _apart_across(across: _Across, item: frozenset[tuple[str, ...]]) -> bool:
    """Return whether valgebra proves two iterations of a loop call on two argument records.

    No second iteration runs where the array holds one item at most, and two iterations read
    two items, another value each, where an argument reads the whole item and the array holds
    no item twice (JSON Schema 2020-12 Validation, §6.4.3).
    """
    if apart(across.array, _TWICE):
        return True
    return () in item and _distinct(across.loop.array, across.array)


def _distinct(ref: Ref, array: Validator[Any]) -> bool:
    """Return whether no item is twice in the ``array`` a loop reads off ``ref``."""
    return counted(ref) > 0 or inside(array, _UNIQUE) == "subset"


def _repeats(done: _Attempt, attempt: _Attempt) -> bool:
    """Return whether two iterations' calls take equal arguments where two items are equal.

    Each argument reads one literal, or one value at one path in both, held before the loop or
    the item. A value an iteration's call returned reads another key in the next: an attempt
    carried there was made on the silent walk (`_Walk.carried`), whose calls' versions no
    later walk holds, and only the item keeps its version across the two.
    """
    keys = dict(attempt.keys)
    return len(keys) == len(done.keys) and all(
        key is not None and keys.get(name) == key for name, key in done.keys
    )


def _item_paths(done: _Attempt, attempt: _Attempt, item: _Held) -> frozenset[tuple[str, ...]]:
    """Return each path of the loop's item an argument of both calls reads."""
    keys = dict(attempt.keys)
    return frozenset(
        key[1]
        for name, key in done.keys
        if isinstance(key, tuple) and key[0] == item.version and keys.get(name) == key
    )


def _timing(policy: Policy, held: frozenset[str], awaited: frozenset[_Awaited]) -> list[str]:
    """Return the timing a policy's link proven with no lapse taken rests on, as it names it.

    ``held`` is the states it ends in: one whose lapse would leave an obligation open, or reach a
    bad state, is left before it comes due. An event the host reports is one the run is not told of.
    """
    waits = [
        (f"reaches {what}", state) for name, what, state in sorted(awaited) if name == policy.name
    ]
    waits += [
        ("ends", state)
        for state in sorted(held)
        if policy.due(frozenset({state})) & (policy.bad | policy.pending)
    ]
    found = [
        f"the run {what} within {lapse.seconds:g} s of entering {state}"
        for what, state in waits
        if (lapse := policy.lapse(state)) is not None
    ]
    unheard = [
        f"the run is told of no {step.event} before it {what}"
        for what, state in waits
        for step in policy.reports
        if step.source == state
    ]
    return [*dict.fromkeys([*found, *unheard])]


#: Whether a path may reach a bad state, read as a verdict on the policy holding.
_OBEYED: dict[str, Verdict] = {"never": "proven", "surely": "refuted", "possibly": "undecided"}

#: valgebra's three answers, read as verdicts on an inclusion.
_VERDICTS: dict[str, Verdict] = {
    "subset": "proven",
    "not_subset": "refuted",
    "undecided": "undecided",
}


def _relation(subject: Validator[Any], target: Validator[Any]) -> Verdict:
    return _VERDICTS[subject.relation_to(target)]


def verify(
    program: Block,
    contracts: Mapping[str, Contract],
    task: Task,
    *,
    examples: Mapping[str, Sequence[Any]] | None = None,
    seed: int = 0,
    errors: bool = False,
    policies: Sequence[Policy] = (),
    flows: Sequence[Flow] = (),
    postconditions: Sequence[Postcondition] = (),
    sets: Mapping[str, Slot] | None = None,
    ties: bool = False,
) -> Verification:
    """Ask every link of ``program`` of valgebra, for ``task`` over ``contracts``.

    ``examples`` maps a reference, written as the program writes it, to values it may hold,
    tried first in search of a counterexample. With ``errors``, any tool may answer with an
    error, and a call neither retried nor given an error block leaves that path uncovered.
    A retry is accepted only for a tool that is read-only or idempotent, since calling twice
    must act as calling once; it ends under fairness, the strong cyclic reading (Cimatti et al.
    2003, §2.3). A tool whose contract `refuses` refuses some arguments it admits, an outcome
    the schemas do not state: an error of it is read as one whatever ``errors`` says, and a
    retry of it is refuted, since the same arguments are refused again. Each policy
    adds a link at the end of every path: proven where no bad state can be reached there,
    refuted where one surely is, undecided where one possibly is. An error that leaves its path
    uncovered ends one, and takes the link of a policy that may hold an obligation open there.
    Each flow rule adds a link
    for every value from one of its sources bound to its sink, and, where implicit flows are
    read, for every call to the sink under a test on such a value. A read a postcondition
    covers is read in the set it declares the read shows, and each link over it names it
    (`_Walk.shown`). ``sets`` are those the library names, each a test may read by its name
    (`valgebra_planning.contracts.read_sets`). With ``ties``, each return names the other values
    the program holds there inside the goal, in `Verification.tied`. Raises `ValueError` for a
    task naming an input as a tool, whose source no name could tell apart, and for a tool named
    ``sets`` beside sets the library names.
    """
    unclashed(task, contracts, sets)
    walk = _Walk(contracts, task, examples or {}, errors, tuple(policies), tuple(flows))
    walk.seed, walk.postconditions, walk.sets = seed, tuple(postconditions), sets
    walk.ties = [] if ties else None
    _walked(walk, program)
    walk.finish()
    return Verification(
        tuple(walk.links),
        tuple(walk.gaps),
        tuple(walk.returns),
        walk.missing or {},
        frozenset(walk.disjoint or ()),
        tuple(walk.ties or ()),
        tuple(_unreached(walk)) if walk.left else (),
        tuple(sorted(walk.parted)) if walk.parted else (),
        tuple([left for end, left in walk.unproven.items() if end not in walk.reaching]),
        walk.alike or {},
        walk.broken or {},
    )


def _together(told: Sequence[str]) -> str:
    """Return what a policy is read for as a note names it: one value, or several in parentheses."""
    return told[0] if len(told) == 1 else f"({', '.join(told)})"


def _shown(passed: Sequence[tuple[_Held, Ref | Const, int]]) -> list[str]:
    """Return each value passed as the program writes it, a name of two values beside its line.

    A name bound again names two values.
    """
    told = [(str(ref), line) for _, ref, line in passed]
    names = [name for name, _ in {*told}]
    return [f"{name} of line {line}" if names.count(name) > 1 else name for name, line in told]


def _columns(names: tuple[str, ...], calls: Sequence[Any]) -> dict[str, list[Hashable]]:
    """Return the keys ``calls`` hold of each of ``names`` a policy turns on, by the name.

    Some call after the first holds another key than it of each (`instances.turning`): whether two
    values are one is no question of a name they pass alike, nor of one a call passes no value of,
    which is any value and so the first's.
    """
    if not isinstance(calls[0], frozenset):
        return {names[0]: [*calls]}
    first, *rest = [{each.at: each.key for each in call} for call in calls]
    return {
        name: [first[at], *(call.get(at, first[at]) for call in rest)]
        for at, name in enumerate(names)
        if at in first and any(call.get(at, first[at]) != first[at] for call in rest)
    }


def _held_to(policy: Policy, held: frozenset[str], ones: Instances | None) -> Verdict:
    """Return whether a path ending in the states ``held``, of the instances ``ones``, keeps it."""
    verdict = _OBEYED[policy.reach(held, ended=True)]
    if verdict == "undecided" and ones is not None and instances.surely(policy, ones):
        return "refuted"
    return verdict


def exit_tests(
    program: Block,
    contracts: Mapping[str, Contract],
    task: Task,
    *,
    policies: Sequence[Policy] = (),
    flows: Sequence[Flow] = (),
    postconditions: Sequence[Postcondition] = (),
    sets: Mapping[str, Slot] | None = None,
) -> dict[int, dict[Cells, frozenset[Tested]]]:
    """Return the tests what follows each loop of ``program`` runs under.

    Each loop is keyed by the id of its node, then by each case the walk reached it in, the
    cells of the results a policy reads on the way (`Cells`), and given the tests on
    the way and on the paths of its body that may end the run, each a dependency of what runs
    after such a path (Debenedetti et al. 2025, §7): `verify`'s reading (`_Walk.loop`,
    `_Walk.repeated_tests`), so a run in that case holds what follows, and the body from its
    second item on, to the tests the verifier read them under.
    Neither ``errors`` nor an example moves a test, and the rules move the sets the tests narrow
    as `verify` given them reads them.
    """
    walk = _Walk(
        contracts,
        task,
        {},
        errors=False,
        policies=tuple(policies),
        flows=tuple(flows),
    )
    walk.postconditions, walk.sets = tuple(postconditions), sets
    walk.exited = {}
    _walked(walk, program)
    return walk.exited


def _walked(walk: _Walk, program: Block) -> None:
    """Walk ``program`` from the task's inputs, each a value of its own."""
    # Each input is a value of its own, returned by no call: its version is its own.
    versions = {var: walk.version() for var in walk.task.held}
    walk.inputs = {version: var for var, version in versions.items()}
    walk.ages = bool(walk.task.fresh or walk.postconditions) or any(f.fresh for f in walk.flows)
    env = {
        _ref(var, slot.path): _Held(
            slot.values, slot, version=versions[var], returned=versions[var]
        )
        for var, slots in walk.task.held.items()
        for slot in slots
    }
    withdrawn = tuple([(flow.name, 0) for flow in walk.flows if flow.withdrawn_by])
    path = _Path(walk.initial(), withdrawn=withdrawn, instances=walk.initial_instances())
    walk.block(program, env, "", path)
