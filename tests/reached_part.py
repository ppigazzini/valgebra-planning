"""The part of a drawn policy its initial state reaches, which the reader reads, for the suite."""

from __future__ import annotations

from typing import Any


def reached_part(spec: dict[str, Any]) -> dict[str, Any]:
    """Return ``spec`` less each transition from, and each bad or pending state, no path reaches.

    The reader refuses a policy naming a state no path of its transitions reaches from the
    initial one (`valgebra_planning.policy.read_policy`), and a draw may name one. No run enters
    such a state, so no transition from it fires and none of its verdicts is read: the part
    reached is the policy every walk, monitor and search reads alike.
    """
    reached, todo = {spec["initial"]}, [spec["initial"]]
    while todo:
        state = todo.pop()
        for transition in spec["transitions"]:
            if transition["from"] == state and transition["to"] not in reached:
                reached.add(transition["to"])
                todo.append(transition["to"])
    kept = [transition for transition in spec["transitions"] if transition["from"] in reached]
    trimmed = {**spec, "bad": [one for one in spec["bad"] if one in reached], "transitions": kept}
    if "pending" in spec:
        trimmed["pending"] = [one for one in spec["pending"] if one in reached]
    return trimmed
