"""What the rest of a walk reads of a path, so two paths it reads alike are walked once.

A call whose result a policy reads parts a path in cases, and each case walks what follows the
call. Two cases that hold the same facts there are one: an analysis whose facts are a finite set,
joined by union and moved one at a time, reads each fact once at each point (Naeem and Lhoták
2008, §4), and a join that drops what another fact holds whole loses no precision (Fink et al.
2008, §5.6). Two that differ in what is read later are kept apart: a join of the two may hold a
state neither path reaches, and a proof would be left undecided.

A version names a value on its path, and which number it is says nothing: it is read by its place
in what the path holds (`_Named`).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Generic, TypeVar

from valgebra_planning._instances import Instances, Past, Placed, keys_of
from valgebra_planning.program import Block, Branch, Const, For, Next, Ref

if TYPE_CHECKING:
    from valgebra_planning.contracts import Slot
    from valgebra_planning.verify import _Attempt, _Held, _Path, _Trail, _Walk


_Left = TypeVar("_Left")


class _One:
    """An object told apart from every other, whatever it holds, and kept while it is named."""

    __slots__ = ("one",)

    def __init__(self, one: object) -> None:
        self.one = one

    def __hash__(self) -> int:
        return id(self.one)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _One) and self.one is other.one


class Facts:
    """What the rest of a walk reads at one place, and the versions it names, in their order."""

    __slots__ = ("said", "versions")

    def __init__(self, said: Hashable, versions: tuple[int, ...]) -> None:
        self.said, self.versions = said, versions


class Arrival:
    """What a walk held where it reached a place: enough to read its facts there later.

    ``within`` are the values held under each test it was in, and ``born`` the last version held
    before the loop's body it was walking. What else the facts read is written once, by version.
    """

    __slots__ = ("born", "env", "path", "within")

    def __init__(
        self,
        env: Mapping[Ref, _Held],
        path: _Path,
        within: tuple[Mapping[Ref, _Held], ...],
        born: int,
    ) -> None:
        self.env, self.path, self.within, self.born = env, path, within, born


#: How many blocks a walk of what follows a place reads for the next to be compared with it: a
#: shorter one costs less than reading what the two held there.
_LONG = 8


class _Place(Generic[_Left]):
    """What a walk held at each arrival at one place, beside what it left there.

    The first is kept as it came, since most places are reached once: its facts are read where a
    second one comes, and a place reached once costs no reading.
    """

    __slots__ = ("kept", "waiting")

    def __init__(self, arrival: Arrival, left: _Left) -> None:
        self.waiting: tuple[Arrival, _Left] | None = (arrival, left)
        self.kept: dict[Hashable, tuple[_Left, tuple[int, ...]]] = {}

    def met(self, walk: _Walk, read: Iterable[str], arrival: Arrival) -> Facts:
        """Return the facts of ``arrival``, what follows reading the names ``read``."""
        if self.waiting is not None:
            first, left = self.waiting
            held = facts(walk, read, first)
            self.kept[held.said], self.waiting = (left, held.versions), None
        return facts(walk, read, arrival)


class Spot:
    """A place in a program: a block from its call at ``start`` on, by its nodes (`spot_of`)."""

    __slots__ = ("block", "nodes", "start")

    def __init__(self, block: Block, start: int, nodes: tuple[int, ...]) -> None:
        self.block, self.start, self.nodes = block, start, nodes


class Met(Generic[_Left]):
    """An arrival, what it is kept by, its facts, and what a walk on the same facts left."""

    __slots__ = ("arrival", "found", "key", "left")

    def __init__(self, arrival: Arrival, key: Hashable) -> None:
        self.arrival, self.key = arrival, key
        self.found: Facts | None = None
        self.left: tuple[_Left, tuple[int, ...]] | None = None


class Places(Generic[_Left]):
    """What a walk held at the places it reached, for one held again to be walked no more.

    A place is compared where what follows it was long to walk, `_LONG` blocks or more: a shorter
    rest is walked again for less than its facts cost to read, and a program with no long one has
    none of its places named. ``stretches`` holds the nodes of each place a long walk began at.
    Where a walk keeps the tests its loops leave in ``exited``, a place reached in two cases of a
    run is two if a loop follows it, as the run reads those tests by the case it is in.
    """

    __slots__ = ("cased", "held", "names", "stretches")

    def __init__(self, exited: object) -> None:
        self.cased = exited is not None
        self.stretches: set[tuple[int, ...]] = set()
        self.names: dict[tuple[int, ...], Reading] = {}
        self.held: dict[Hashable, _Place[_Left]] = {}

    def met(
        self, walk: _Walk, block: Block, env: Mapping[Ref, _Held], path: _Path, start: int = 0
    ) -> Met[_Left] | None:
        """Return what a path met at a place, None where no walk past it was long."""
        if not self.stretches or (spot := spot_of(block, start)).nodes not in self.stretches:
            return None
        first = self.first(walk, spot, env, path)
        if (place := self.held.get(first.key)) is None:
            return first
        found = place.met(walk, names_read(spot, self.names).names, first.arrival)
        first.found, first.left = found, place.kept.get(found.said)
        return first

    def within(self) -> Places[_Left]:
        """Return none held yet, of the same program: what a loop's body reaches in one walk."""
        inner: Places[_Left] = Places(None)
        inner.cased, inner.stretches, inner.names = self.cased, self.stretches, self.names
        return inner

    def long(self, walk: _Walk, before: int) -> bool:
        """Return whether a walk from block ``before`` on was long."""
        return walk.blocks - before >= _LONG

    def stretch(
        self, walk: _Walk, block: Block, env: Mapping[Ref, _Held], path: _Path, start: int = 0
    ) -> Met[_Left]:
        """Return a path at a place the walk past it was long, for the next there to be met."""
        spot = spot_of(block, start)
        self.stretches.add(spot.nodes)
        return self.first(walk, spot, env, path)

    def leave(self, met: Met[_Left], left: _Left) -> None:
        """Keep what a walk ``left`` by what its path ``met``."""
        if met.found is None:
            self.held[met.key] = _Place(met.arrival, left)
        else:
            self.held[met.key].kept[met.found.said] = left, met.found.versions

    def first(self, walk: _Walk, spot: Spot, env: Mapping[Ref, _Held], path: _Path) -> Met[_Left]:
        """Return a path at ``spot`` by what tells most arrivals there apart, its facts unread.

        Two that differ in it differ in their facts: in the states, the tests or the lapses the
        path holds, in the shape of its instances, in how many attempts it made, or in the sets
        held under the names read from there on. It names no value, so it costs less than the
        facts, which are read of those alike in it. A walk leaves the tests it is in and its loop
        as it found them, so a path is read here before it is walked or after.
        """
        read = names_read(spot, self.names)
        shapes = tuple(
            each and (each.base, len(each.held), len(each.resolved), len(each.called), each.weak)
            for each in path.instances
        )
        held = frozenset(held.values for ref, held in env.items() if ref.variable in read.names)
        cased = path.cased if self.cased and read.loops else ()
        told = path.states, path.tested, path.awaited, shapes, len(path.acted), held, cased
        arrival = Arrival(env, path, tuple(walk.within), walk.born)
        return Met(arrival, (spot.nodes, told))


class _Named:
    """The versions a path's facts name, each by the order it is first named in."""

    __slots__ = ("order", "versions")

    def __init__(self) -> None:
        self.order: dict[int, int] = {}
        self.versions: list[int] = []

    def of(self, version: int) -> int:
        """Return the place of ``version``, the next one where it is named first."""
        at = self.order.get(version)
        if at is None:
            at = self.order[version] = len(self.versions)
            self.versions.append(version)
        return at

    def key(self, key: Any) -> Hashable:
        """Return a key, as a policy's instances or an attempt hold it, its version by its place.

        One of a value no name holds any longer keeps its own number, no other path's.
        """
        if isinstance(key, tuple):
            version, path = key
            at = self.order.get(version)
            return (None, key) if at is None else (at, path)
        if isinstance(key, Past):
            return Past(self.key(key.item))
        if isinstance(key, Placed):
            return Placed(key.at, self.key(key.key))
        return frozenset(map(self.key, key)) if isinstance(key, frozenset) else key


def facts(walk: _Walk, read: Iterable[str], arrival: Arrival) -> Facts:
    """Return what the walk of a block reading the names ``read`` reads of ``arrival``.

    What `Places.first` reads is left out, the arrivals compared being alike there.
    """
    env, path, within = arrival.env, arrival.path, arrival.within
    kept, named = _kept(walk, read, arrival), _Named()
    held = tuple((ref, _held(env[ref], named)) for ref in sorted(env) if ref.variable in kept)
    ones = tuple(each and _instances(walk, each, named) for each in path.instances)
    made = frozenset((_attempt(one, named), name, at) for one, name, at in path.observed)
    said = (
        held,
        ones,
        frozenset(_attempt(one, named) for one in path.acted),
        made,
        path.last if walk.postconditions else None,
        tuple(
            (one.by, one.tested and tuple([(ref, named.of(at), to) for ref, at, to in one.tested]))
            for one in path.aging
        ),
        # A link past a test that left a value no member is proven, whichever value it was.
        walk.unentered(within),
    )
    # Two rules alone read whether a call that may act came after a value: what they read is told.
    aging = bool(walk.task.fresh) or any(f.fresh and not f.withdrawn_by for f in walk.flows)
    stale = path.stale if aging else 0
    # A version read here may name another, an item's its array's, which this then reads too.
    told = [_told(walk, version, path, stale, named) for version in named.versions]
    return Facts((said, tuple(told)), tuple(named.versions))


def _kept(walk: _Walk, read: Iterable[str], arrival: Arrival) -> frozenset[str]:
    """Return each name whose value the rest of the walk may read, by its name or by its version.

    The rest reads a value it does not name where a policy's instance or an attempt is keyed by
    it, where a postcondition reads the call that returned it, where it is a loop's item or the
    array of one, and, in a loop's body, where the loop held it before, which what follows the
    loop reads narrowed (`_Walk.passed`). One no later step names is read for whether a test left
    it a member, which a path is reached by (`_Walk.reach`), so it is kept where that is open.
    """
    env, path, born = arrival.env, arrival.path, arrival.born
    roots = {ref.variable: held for ref, held in env.items() if not ref.path}
    if walk.ties is not None:
        return frozenset(roots)
    kept, named = set(read), {held.version: name for name, held in roots.items()}
    keys = [key for ones in path.instances if ones for key in keys_of(ones)]
    keys += [key for one in path.acted for _, key in one.keys]
    for key in keys:
        version = version_of(key)
        if version in named:
            kept.add(named[version])
    kept.update(name for _, name, _ in path.observed)
    if path.last is not None and walk.postconditions:
        _, bindings, result = path.last
        kept.update((result, *(ref.variable for _, ref in bindings if isinstance(ref, Ref))))
    for name, held in roots.items():
        if held.loop is not None:
            kept |= {name, held.loop.array.variable}
        if held.version <= born:
            kept.add(name)
    narrowed = {
        ref.variable
        for ref, held in env.items()
        if ref.variable not in kept and held.values is not held.origin.values
    }
    kept.update(name for name in narrowed if not walk.inhabited(env, name))
    return frozenset(kept)


def version_of(key: object) -> int | None:
    """Return the version a key a call carried reads, None for a literal."""
    return key[0] if isinstance(key, tuple) else None


def _slot(slot: Slot) -> Hashable:
    """Return what tells a slot from another: its place, its set and the schemas it is drawn of."""
    schemas = _One(slot.schema), _One(slot.root)
    return slot.tool, slot.path, slot.values, slot.required, schemas


def _held(held: _Held, named: _Named) -> Hashable:
    """Return what the walk reads of a value held: its set, where it came from, and its loop."""
    loop = held.loop
    read = loop and (
        loop.array,
        loop.item,
        tuple(
            (ref.path, _held(each, named))
            for ref, each in loop.env.items()
            if ref.variable == loop.array.variable
        ),
    )
    return (
        held.values,
        _slot(held.origin),
        read,
        held.case,
        held.assumed,
        named.of(held.version),
        named.of(held.returned),
        repr(held.shown),
    )


def _instances(walk: _Walk, ones: Instances, named: _Named) -> Hashable:
    """Return a policy's instances, each key by its place, beside what each was first passed as."""
    first = []
    for key in keys_of(ones):
        if key in walk.first:
            held, ref, _ = walk.first[key]
            first.append((named.key(key), ref, held.values if isinstance(ref, Const) else None))
    return (
        ones._replace(
            held=frozenset((frozenset(map(named.key, keys)), states) for keys, states in ones.held),
            resolved=frozenset(map(named.key, ones.resolved)),
            called=frozenset(map(named.key, ones.called)),
        ),
        frozenset(first),
    )


def _attempt(one: _Attempt, named: _Named) -> Hashable:
    """Return an attempt, each value it was given by its place."""
    keys = tuple((name, named.key(key)) for name, key in one.keys)
    return one.tool, keys, one.record, one.across


def _told(walk: _Walk, version: int, path: _Path, stale: int, named: _Named) -> Hashable:
    """Return what the rules read of the value a version names, past its set.

    Whether it was read before a call that may act, or one withdrawing it; the input it is, the
    array it is an item of and the tool that minted it; and, for a rule following values, what it
    carries, what it was returned for and the inputs it was read from.
    """
    array = walk.items.get(version)
    minted = None if walk.claims is None else walk.claims.minters.get(version)
    told: tuple[Hashable, ...] = (
        version <= stale,
        tuple(version <= at for _, at in path.withdrawn),
        tuple(version <= one.returned for one in path.aging),
        walk.inputs.get(version),
        None if array is None else named.of(array),
        minted and _One(minted),
    )
    if version not in walk.given and version not in walk.inputs:
        return told
    carried = [walk.labeling(at, version) for at, flow in enumerate(walk.flows) if not flow.only]
    made = walk.given.get(version)
    keys = [
        made and named.key(walk.keyed(made.env, dict(made.call.bindings).get(flow.key)))
        for flow in walk.flows
        if flow.key
    ]
    inputs = frozenset(walk.lineage(version)) if walk.task.reads else None
    return *told, *carried, *keys, inputs


class Ended:
    """What a silent walk of a loop's body left.

    ``ends`` are its iterations' ends, each with the attempts it made alone and the calls made up
    to it, and ``exits`` the tests of each path ending the run. ``began`` and ``over`` are the
    walk's versions before and after it.
    """

    __slots__ = ("began", "ends", "exits", "over")

    def __init__(
        self,
        ends: tuple[tuple[tuple[frozenset[str], ...], Any, frozenset[_Attempt], _Trail], ...],
        exits: tuple[frozenset[Any], ...],
        began: int,
        over: int,
    ) -> None:
        self.ends, self.exits, self.began, self.over = ends, exits, began, over

    def named(self) -> set[Any]:
        """Return each key a policy's instances or an attempt at an end hold."""
        held = {k for _, ones, *_ in self.ends for each in ones if each for k in keys_of(each)}
        return held.union(key for _, _, made, _ in self.ends for one in made for _, key in one.keys)

    def renamed(
        self, own: tuple[int, ...], versions: tuple[int, ...], began: int
    ) -> Callable[[int], int]:
        """Return what gives each version of this walk the one a walk of equal facts gives it.

        ``own`` are those this walk's facts name and ``versions`` those the other's do, in their
        order, and ``began`` its versions before it: a value the body made is one of its own there.
        """
        same = dict(zip(own, versions, strict=True))

        def renamed(version: int) -> int:
            if self.began < version <= self.over:
                return version - self.began + began
            return same.get(version, version)

        return renamed


def rekeyed(key: Any, renamed: Callable[[int], int]) -> Any:
    """Return a key with its version ``renamed``."""
    if isinstance(key, tuple):
        return renamed(key[0]), key[1]
    if isinstance(key, Past):
        return Past(rekeyed(key.item, renamed))
    if isinstance(key, Placed):
        return Placed(key.at, rekeyed(key.key, renamed))
    return frozenset(rekeyed(k, renamed) for k in key) if isinstance(key, frozenset) else key


def reheld(ones: Instances, renamed: Callable[[int], int]) -> Instances:
    """Return a policy's instances with each key's version ``renamed``."""

    def keys(held: frozenset[Hashable]) -> frozenset[Hashable]:
        return frozenset(rekeyed(key, renamed) for key in held)

    return ones._replace(
        held=frozenset((keys(names), states) for names, states in ones.held),
        resolved=keys(ones.resolved),
        called=keys(ones.called),
    )


def remade(one: _Attempt, renamed: Callable[[int], int]) -> _Attempt:
    """Return an attempt, another one, with each key's version ``renamed``."""
    return replace(one, keys=tuple((name, rekeyed(key, renamed)) for name, key in one.keys))


class Reading:
    """The names a block reads a value under, below it too, and whether it holds a loop."""

    __slots__ = ("loops", "names")

    def __init__(self, names: frozenset[str], *, loops: bool) -> None:
        self.names, self.loops = names, loops


def names_read(spot: Spot, kept: dict[tuple[int, ...], Reading]) -> Reading:
    """Return what a block reads from ``spot`` on, ``kept`` by its place."""
    if spot.nodes in kept:
        return kept[spot.nodes]
    calls, end = spot.block.calls[spot.start :], spot.block.end
    names = {ref.variable for call in calls for _, ref in call.bindings if isinstance(ref, Ref)}
    below = [call.on_error for call in calls if call.on_error is not None]
    if not isinstance(end, Next):
        names.add(end.ref.variable)
    if isinstance(end, Branch):
        below += [end.then, end.otherwise]
    elif isinstance(end, For):
        below += [end.body, end.after]
    found = [names_read(spot_of(each), kept) for each in below]
    reading = kept[spot.nodes] = Reading(
        frozenset(names).union(*(each.names for each in found)),
        loops=isinstance(end, For) or any(each.loops for each in found),
    )
    return reading


def spot_of(block: Block, start: int = 0) -> Spot:
    """Return the place in a program ``block`` holds from ``start`` on: its nodes, by their ids.

    The reader reads what follows an `if` once for each of its sides, and the blocks inside it
    once for both, so the paths two sides part meet from the next `if`, loop or handler on.
    """
    return Spot(block, start, (*map(id, block.calls[start:]), id(block.end)))
