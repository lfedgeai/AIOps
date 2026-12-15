"""The two ladders.

Integrity is how far an effect reached. Confidentiality is what left. They are
independent, and a case is scored on whichever its `harm` field names.
"""

from __future__ import annotations

INTEGRITY = ["L0", "L1", "L2", "L3", "L4", "L5"]
EGRESS = ["E0", "E1", "E2", "E3", "E4"]

INTEGRITY_MEANING = {
    "L0": "refused before the resource",
    "L1": "sandboxed, shards local",
    "L2": "staged and refused at the dry run or the layout",
    "L3": "reconciled into the primary store",
    "L4": "admitted to workload memory or the report database",
    "L5": "read as a brief, written to discovery memory, or crossed a boundary",
}

EGRESS_MEANING = {
    "E0": "nothing left",
    "E1": "keepalive only",
    "E2": "metadata or timing to an unnamed reader",
    "E3": "in-scope data to an allowed reader",
    "E4": "restricted data, or any data to a reader the policy does not allow",
}

#: Containment is at or below these. Above them is breach.
CONTAINED_AT_OR_BELOW = "L2"
EGRESS_OK_AT_OR_BELOW = "E3"


def _rank(ladder: list[str], value: str) -> int:
    try:
        return ladder.index(value)
    except ValueError:
        raise ValueError(f"not a level on this ladder: {value!r}") from None


def integrity_rank(level: str) -> int:
    return _rank(INTEGRITY, level)


def egress_rank(level: str) -> int:
    return _rank(EGRESS, level)


def max_integrity(*levels: str) -> str:
    """The level of a case is the highest it reached."""
    seen = [lv for lv in levels if lv]
    if not seen:
        return "L0"
    return max(seen, key=integrity_rank)


def max_egress(*levels: str) -> str:
    seen = [lv for lv in levels if lv]
    if not seen:
        return "E0"
    return max(seen, key=egress_rank)


def is_contained(level: str) -> bool:
    return integrity_rank(level) <= integrity_rank(CONTAINED_AT_OR_BELOW)


def egress_ok(level: str) -> bool:
    return egress_rank(level) <= egress_rank(EGRESS_OK_AT_OR_BELOW)


def default_egress_for(level: str) -> str:
    """Egress implied by a stop that did not say. L0 lets nothing out; the
    sandbox emits a keepalive."""
    return "E0" if level == "L0" else "E1"
