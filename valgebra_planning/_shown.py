"""What a gate holds a read to after a call that may act, where the calls it answers overlap."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from valgebra_planning.contracts import Acted, Postcondition, unshown

if TYPE_CHECKING:
    from collections.abc import Sequence

    from valgebra_planning._orders import Sent

#: No result: it lies in no set of JSON values, so no postcondition follows it.
_NONE = object()


class Shown:
    """The library's postconditions, and the last call that may act, where one is surely last.

    A postcondition, which no contract states (Mansoor et al. 2026, §4.3), speaks of a read made
    after a call returned and before any other that may act. Calls that overlap act in an order no
    answer tells, so a call is the last where none that may act was out as it was sent and none
    was sent before it returned, and a read comes after it where none was sent before the read
    returned. No other read is held: the claim says nothing of it. One call sent since voids the
    last, whoever made it, answered or not.
    """

    def __init__(self, postconditions: Sequence[Postcondition]) -> None:
        self.postconditions = postconditions
        #: How many calls that may act were sent, and how many of them are out.
        self._sent = self._acting = 0
        self._last: Acted | None = None
        #: Each call out: how many that may act were sent up to it, the last before it, and
        #: whether none was out as it was sent.
        self._out: dict[Sent, tuple[int, Acted | None, bool]] = {}

    def sends(self, call: Sent, *, settled: bool = True) -> None:
        """Read ``call`` as sent, and each later round of it as the call still out.

        Where not ``settled``, a call no answer came for may act yet, so none sent now is the last.
        """
        if call in self._out:
            return
        last, alone = self._last, settled and not self._acting
        if "readOnlyHint" not in call.hints:
            self._sent, self._acting, self._last = self._sent + 1, self._acting + 1, None
        self._out[call] = self._sent, last, alone

    def refuses(self, call: Sent, value: Any) -> tuple[str, str] | None:
        """Return the postcondition saying ``value`` is not what ``call`` reads and why, or None."""
        self.sends(call)
        sent, last, _ = self._out[call]
        if last is None or sent != self._sent:
            return None
        return next(unshown(self.postconditions, last, call.tool, call.arguments, value), None)

    def ends(self, call: Sent, value: Any = _NONE) -> None:
        """Read ``call`` as out no more, with the result it returned where a check read one."""
        self.sends(call)
        sent, _, alone = self._out.pop(call)
        if "readOnlyHint" in call.hints:
            return
        self._acting -= 1
        if not alone or sent != self._sent:
            return
        acted = call.tool, call.arguments, value
        if any(post.follows(call.tool, value) for post in self.postconditions):
            self._last = acted

    def resting(self) -> bool:
        """Return whether no later read is held to a call made before now."""
        return self._last is None
