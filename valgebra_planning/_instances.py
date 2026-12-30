"""The instances of a policy with ``per`` a walk or a search holds, by the keys holding a value.

A policy naming an argument in ``per`` is one automaton for each value the argument takes (Roşu
and Chen 2012, Def. 12). A program's text names values by references, so a walk holds each
instance by the set of keys whose value it is, a key a reference to one value on the path: the
walk's is a version read at one path or a literal, the planner's the reference its search bound.
Both read what two keys hold through ``apart``, which says where no run gives them one value.

Where ``per`` names several arguments an instance is of a tuple of values, and a key is held beside
the name it was passed for (`Placed`): a set of them says which value each name takes, so the
instances split, step and join as those of one name do, a call stepping those that hold every key
it carries (Roşu and Chen 2012, Def. 11).
"""

from __future__ import annotations

from collections.abc import Callable, Hashable, Iterable, Mapping
from dataclasses import dataclass
from operator import attrgetter
from typing import Any, NamedTuple, Protocol

# The keys told apart on a path, at most: past them the policy steps as one set of states again,
# every transition taken possibly.
from valgebra_planning.policy import KEYS, Policy

#: What a call's ``per`` argument holds, where it holds no key: none at all, the call stepping
#: every instance, or one the walk cannot name, the call stepping as one set of states does.
NO_VALUE: Any = object()
UNNAMED: Any = object()

#: Whether two keys hold two values on every run.
Apart = Callable[[Hashable, Hashable], bool]


@dataclass(frozen=True, slots=True)
class Mint:
    """A field of a tool's result where no two calls return one value, as a library says.

    Two keys one mint gave hold two values. A mint is itself the key of every value given there in
    the iterations over: one allocation site is two blocks, the one made last and a summary of
    those made before it (Balakrishnan and Reps 2006, §3).
    """

    tool: str
    path: tuple[str, ...]


class Past:
    """The values a loop's item held in the iterations over, where its array holds none twice.

    ``item`` is the key of the item under way. The two are the block an allocation made last and
    the summary of those made before it (Balakrishnan and Reps 2006, §3), told apart by the array's
    `uniqueItems` (JSON Schema 2020-12 Validation, §6.4.3): no value is held by both. A dataclass
    would write these methods at each import, 2.4 M instructions of it, as those of `Placed`.
    """

    __slots__ = ("item",)

    def __init__(self, item: Hashable) -> None:
        self.item = item

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Past) and self.item == other.item

    def __hash__(self) -> int:
        return hash((Past, self.item))

    def __repr__(self) -> str:
        return f"Past(item={self.item!r})"


class Placed:
    """A key beside the place of the name it was passed for, among the several ``per`` names.

    A set of them is the parameter instance binding each name to its key's value (Roşu and Chen
    2012, Def. 11).
    """

    __slots__ = ("at", "key")

    def __init__(self, at: int, key: Hashable) -> None:
        self.at, self.key = at, key

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Placed) and (self.at, self.key) == (other.at, other.key)

    def __hash__(self) -> int:
        return hash((self.at, self.key))

    def __repr__(self) -> str:
        return f"Placed(at={self.at}, key={self.key!r})"


def carried(names: tuple[str, ...], keys: Mapping[str, Hashable]) -> Any:
    """Return what a call carries for a policy of several ``names``: a set of keys, each `Placed`.

    `NO_VALUE` where ``keys`` holds none of them, and `UNNAMED` where it holds one for `UNNAMED`.
    """
    given = frozenset(Placed(at, keys[name]) for at, name in enumerate(names) if name in keys)
    if any(each.key is UNNAMED for each in given):
        return UNNAMED
    return given or NO_VALUE


def keys_of(ones: Instances) -> frozenset[Hashable]:
    """Return the keys the instances are told apart by, whatever name each was passed for."""
    for key in ones.resolved:
        if isinstance(key, Placed):
            return frozenset(each.key for each in ones.resolved if isinstance(each, Placed))
        break
    return ones.resolved


def holds(names: frozenset[Hashable], key: Hashable) -> bool:
    """Return whether the instance ``names`` hold is one a call carrying ``key`` steps."""
    return key <= names if isinstance(key, frozenset) else key in names


#: A policy's step on one set of states.
Step = Callable[[frozenset[str]], frozenset[str]]


class Claims(Protocol):
    """What names the mint of the value a key holds, None where none gave it."""

    def mint(self, key: Hashable) -> Mint | None:
        """Return the mint that gave the value ``key`` holds."""


class Instances(NamedTuple):
    """The instances of one policy with ``per`` a path may hold, by the keys holding each value.

    ``base`` is the states of the instance of a value no call has carried: a new value's
    instance starts there (Roşu and Chen 2012, Fig. 3), and a call carrying no value steps it.
    ``held`` maps a set of keys to the states of an instance whose value exactly those keys hold
    among ``resolved``, each object read by the set of names holding it, which tells may and must
    alias apart at once (Naeem and Lhoták 2008, §3.1); the empty set is every instance no key
    holds, a past item of a loop among them. ``called`` are the keys a call on the path carried,
    or the set of them each call did where ``per`` names several arguments.
    ``rests`` names each assumption two of its keys were told apart by, None where it reads none.
    ``weak`` holds past `KEYS`: the states are then ``base`` alone, every transition taken
    possibly, which discards what the keys told apart soundly (Fink et al. 2008, §5.4).
    """

    base: frozenset[str]
    held: frozenset[tuple[frozenset[Hashable], frozenset[str]]] = frozenset()
    resolved: frozenset[Hashable] = frozenset()
    called: frozenset[Hashable] = frozenset()
    weak: bool = False
    rests: frozenset[str] | None = frozenset()

    def every(self) -> frozenset[str]:
        """Return every state some instance may be in."""
        return self.base.union(*(states for _, states in self.held))

    def of(self, key: Hashable) -> frozenset[str]:
        """Return the states of the instances whose value ``key`` holds, once it is resolved.

        Past `KEYS` no key is told apart, and they are every instance's.
        """
        if self.weak:
            return self.base
        return frozenset().union(*(states for keys, states in self.held if holds(keys, key)))

    def collapsed(self) -> Instances:
        """Return the instances as one set of states, as a walk read them with no key."""
        return Instances(self.every(), weak=True, rests=self.rests)

    def dropped(
        self,
        gone: Callable[[Hashable], bool],
        claims: Claims | None = None,
        item: Hashable = None,
    ) -> Instances:
        """Return the instances with each key ``gone`` names forgotten: its values a past one's.

        A loop's item is one object within its iteration and one of the past ones after it, as
        the block an allocation made last is one and those made before it a summary
        (Balakrishnan and Reps 2006, §3): the keys an iteration read hold no value past it. A
        value ``claims`` names a mint for keeps that key, which tells it from those given there
        later, and a value of ``item``, the key of an item its array holds once, is a `Past` one.
        """
        if self.weak:
            return self
        if self.rests is None:
            claims = None

        def left(key: Hashable) -> Hashable:
            """Return what still names the value of a key: itself, what tells it apart, or None."""
            if isinstance(key, Placed):
                kept = left(key.key)
                return None if kept is None else Placed(key.at, kept)
            if not gone(key):
                return key
            if key in (item, Past(item)):
                return Past(item)
            return None if claims is None else claims.mint(key)

        held = [(frozenset({left(key) for key in keys} - {None}), s) for keys, s in self.held]

        def lost(key: Hashable) -> bool:
            """Return whether a call's key, or one of its keys, is forgotten."""
            if isinstance(key, frozenset):
                return any(map(lost, key))
            return gone(key.key if isinstance(key, Placed) else key)

        return self._replace(
            held=merged(held),
            resolved=frozenset(key for key in self.resolved if not lost(key)),
            called=frozenset(key for key in self.called if not lost(key)),
        )


def merged(
    held: Iterable[tuple[frozenset[Hashable], frozenset[str]]],
) -> frozenset[tuple[frozenset[Hashable], frozenset[str]]]:
    """Return ``held`` with the states of each set of keys joined."""
    joined: dict[frozenset[Hashable], frozenset[str]] = {}
    for keys, states in held:
        found = joined.get(keys)
        joined[keys] = states if found is None else found | states
    return frozenset(joined.items())


def initial(policies: Iterable[Policy]) -> tuple[Instances | None, ...]:
    """Return the instances a program starts with: each policy with ``per`` its base alone.

    With no such policy there are none, and no step reads them.
    """
    policies = tuple(policies)
    if not any(policy.per for policy in policies):
        return ()
    return tuple(Instances(frozenset({p.initial})) if p.per else None for p in policies)


def resolved(ones: Instances, key: Hashable, apart: Apart) -> Instances:
    """Return the instances with ``key`` told apart in each: held by it or not.

    Each instance every key of which may hold ``key``'s value splits in two, the one ``key``
    holds and the one it does not, as a focus splits a summary by the access path an operation
    reads (Fink et al. 2008, §5.2); and ``key`` may hold a value no call carried, whose instance
    starts from the base (Roşu and Chen 2012, Fig. 3). An instance no key holds may be any
    value's, so ``key`` may hold its value too, and one of ``key``'s own past values is not
    (`Past`). Each of the several keys a call carries is told apart in turn, and one of two names'
    keys says nothing of the other's.
    """
    if isinstance(key, frozenset):
        for each in sorted(key, key=attrgetter("at")):
            ones = resolved(ones, each, apart)
        return ones
    if ones.weak or key in ones.resolved:
        return ones
    if len(ones.resolved) >= KEYS:
        return ones.collapsed()
    past: Hashable = Past(key)
    if isinstance(key, Placed):
        past, apart = Placed(key.at, Past(key.key)), _placed(apart)
    held = [(frozenset({key}), ones.base)]
    for keys, states in ones.held:
        held.append((keys, states))
        if past not in keys and not any(apart(key, other) for other in keys):
            held.append((keys | {key}, states))
    return Instances(ones.base, merged(held), ones.resolved | {key}, ones.called, rests=ones.rests)


def _placed(apart: Apart) -> Apart:
    """Return ``apart`` of two keys each `Placed`: two values of one name, and none of two names."""

    def told(one: Any, other: Any) -> bool:
        return one.at == other.at and apart(one.key, other.key)

    return told


def stepped(ones: Instances, key: Any, step: Step, loose: Step, apart: Apart) -> Instances:
    """Return a policy's instances once a call is made, its argument holding ``key``.

    ``step`` steps one instance's states, and ``loose`` a set of states every transition taken
    possibly. A call carrying no value is an event of every instance (Roşu and Chen 2012, Def.
    11). A call carrying one is an event of that value's instance alone: each instance the key
    may hold is told apart first (`resolved`), and only those it holds are stepped, a strong
    update, as one key holds one value (Fink et al. 2008, §2.2.3). A call carrying a set of keys
    steps those that hold each of them. A key no reader can name
    steps the policy as one set of states.

    A step is the union of each state's (`Policy.step`), so each state is stepped once for every
    instance holding it: every one asks valgebra what the call's record meets.
    """
    each: dict[str, frozenset[str]] = {}
    sets: dict[frozenset[str], frozenset[str]] = {}

    def once(states: frozenset[str]) -> frozenset[str]:
        # Instances holding one set of states step to one set, stepped once a call.
        if states in sets:
            return sets[states]
        after: set[str] = set()
        for state in states:
            found = each.get(state)
            if found is None:
                found = each[state] = step(frozenset({state}))
            after |= found
        sets[states] = done = frozenset(after)
        return done

    if key is UNNAMED and not ones.weak:
        ones = ones.collapsed()
    if not ones.weak and key is not NO_VALUE:
        ones = resolved(ones, key, apart)
    if ones.weak:
        return ones._replace(base=loose(ones.base))
    # A step moves the states of each set of keys and none of the keys, which are apart already.
    if key is NO_VALUE:
        held = frozenset((keys, once(states)) for keys, states in ones.held)
        return Instances(once(ones.base), held, ones.resolved, ones.called, ones.weak, ones.rests)
    held = frozenset(
        (keys, once(states) if holds(keys, key) else states) for keys, states in ones.held
    )
    return Instances(ones.base, held, ones.resolved, ones.called | {key}, ones.weak, ones.rests)


def joined(one: Instances | None, other: Instances | None, apart: Apart) -> Instances | None:
    """Return the instances either of two paths may hold.

    Each side tells apart the keys the other told apart, so one set of keys names one instance on
    both; a key one side never met holds there the value it would start with.
    """
    if one is None or other is None:
        return other if one is None else one
    rests = None if one.rests is None or other.rests is None else one.rests | other.rests
    if one.weak or other.weak:
        return Instances(one.every() | other.every(), weak=True, rests=rests)
    # A key both sides told apart is told apart on each already, so only the others are read.
    for key in sorted(one.resolved ^ other.resolved, key=repr):
        one, other = resolved(one, key, apart), resolved(other, key, apart)
    if one.weak or other.weak:
        return Instances(one.every() | other.every(), weak=True, rests=rests)
    return Instances(
        one.base | other.base,
        merged([*one.held, *other.held]),
        one.resolved | other.resolved,
        one.called & other.called,
        rests=rests,
    )


def turning(
    policy: Policy, ones: Instances, keys: Iterable[Hashable]
) -> tuple[Hashable, tuple[Hashable, ...], bool] | None:
    """Return a key, the keys its instance turns on, and whether it is right where they are one.

    An instance is held by every name of its value and by no other (Naeem and Lhoták 2008, §3.1),
    so the instance a key holds alone is the one where its value is no other key's, and the one it
    holds with a second alone the one where the two are one value. Where no state of either is bad
    or pending and some state of the other is, the path keeps the policy for that value by whether
    the two are one, which the program does not show. None where no pair of ``keys``, read in
    their order, parts so: what the policy's guards meet leaves it open then. Where ``per`` names
    several arguments, a key is the set of them a call on the path carried.
    """
    wrong = policy.bad | policy.pending
    right = {names: states.isdisjoint(wrong) for names, states in ones.held}
    if isinstance(policy.per, tuple):
        return _turning(ones, right, list(keys))
    told = [key for key in keys if key in ones.resolved]
    for key in told:
        alone = right[frozenset({key})]
        # Two keys no value is both of hold no instance together.
        turned = [k for k in told if right.get(frozenset({key, k}), alone) != alone]
        if turned:
            return key, tuple(turned), not alone
    return None


def _turning(
    ones: Instances, right: Mapping[frozenset[Hashable], bool], keys: list[Hashable]
) -> tuple[Hashable, tuple[Hashable, ...], bool] | None:
    """Return `turning` of the tuples of keys a path tells apart, those a run holds first (`joins`).

    The question is whether two keys passed for one name hold one value, so each tuple returned
    beside the first holds another key than it of some name. One the first could be only where it
    were another of them too is left out.
    """

    def order(names: frozenset[Placed]) -> tuple[bool, list[int]]:
        """Return the tuples a run holds before any other, each by where its keys were passed."""
        passed = [first[each.key] for each in sorted(names, key=attrgetter("at"))]
        return names not in made, passed

    first, made = {key: at for at, key in enumerate(keys)}, joins(ones.called)
    # A past item of a loop is held by a key no call on the path passes again.
    told: list[frozenset[Any]] = [
        names for names in right if names and names <= ones.resolved and _single(names)
    ]
    told.sort(key=order)
    for one in told:
        # The keys one tuple holds where the two are one, each beside a tuple saying so.
        turned: dict[frozenset[Placed], frozenset[Placed]] = {}
        for other in told:
            both = one | other
            if right.get(both, right[one]) != right[one] and not _single(both):
                turned[both] = other
        least = [other for both, other in turned.items() if not any(keys < both for keys in turned)]
        if least:
            return one, tuple(least), not right[one]
    return None


def _places(names: Iterable[Any]) -> set[int]:
    """Return the place of each name the keys ``names`` were passed for."""
    return {each.at for each in names}


def _single(names: frozenset[Any]) -> bool:
    """Return whether the keys ``names`` hold no two passed for one name."""
    return len(_places(names)) == len(names)


def joins(called: Iterable[Any]) -> set[frozenset[Placed]]:
    """Return each tuple of values a run surely holds an instance of, each the set of its keys.

    They are those the calls carried, and the join of any two that name no argument by two keys,
    whatever values the keys hold (Roşu and Chen 2012, Fig. 2, line 6).
    """
    found = set(called)
    for call in called:
        both = [call | held for held in found]
        found.update(join for join in both if _single(join))
    return found


def surely(policy: Policy, ones: Instances) -> bool:
    """Return whether a path ends with some instance surely in a bad or pending state.

    The base is the policy's own instance, stepped by every call carrying no value, and a key a
    call carried holds one value, whose instance is exactly one of those holding the key: where
    every state of either is bad or pending, the run that took the path ends so.
    """
    if ones.weak:
        return False
    wrong = policy.bad | policy.pending
    if isinstance(policy.per, tuple):
        # A tuple of fewer values is an instance beside those holding more of them.
        held = [(names, _places(names), states <= wrong) for names, states in ones.held]
        return ones.base <= wrong or any(
            all(sure for names, of, sure in held if call <= names and of <= _places(call))
            for call in joins(ones.called)
        )
    return ones.base <= wrong or any(
        all(states <= wrong for keys, states in ones.held if key in keys) for key in ones.called
    )
