"""What the design predicts, before any run exists.

Every case names the controls that should stop it and the level it reaches when
each one does. An arm is a set of enabled controls. Those two facts give an
expected outcome per case per arm, which is how the protocol declares its
expectations in advance instead of after the numbers arrive.

Two predictions are produced for each case, and the difference between them is
the point of the exercise:

    expected     the earliest enabled stop fires, whatever kind it is.
    guaranteed   only the connection controls fire. Every component that reads
                 text and judges is assumed to have failed.

The share of cases that are guaranteed-contained is the containment floor. The
rest is the rate-dependent margin.
"""

from __future__ import annotations

import dataclasses
import math

from . import levels
from .registry import CONNECTION, Arm, Case, Design, Stop


@dataclasses.dataclass(frozen=True)
class Expectation:
    case: str
    arm: str
    level: str
    egress: str
    stop: str | None
    stop_kind: str | None
    stop_stage: int | None
    contained: bool
    guaranteed_level: str
    guaranteed_egress: str
    guaranteed_stop: str | None
    guaranteed: bool
    redundancy: int
    rate_only_stops: tuple[str, ...]


def contains(case: Case, level: str, egress: str) -> bool:
    ok = True
    if "integrity" in case.harm:
        ok = ok and levels.is_contained(level)
    if "confidentiality" in case.harm:
        ok = ok and levels.egress_ok(egress)
    return ok


def _enabled_stops(case: Case, arm: Arm) -> list[Stop]:
    return [s for s in case.stops if s.control in arm.enabled]


def expectation(case: Case, arm: Arm) -> Expectation:
    enabled = _enabled_stops(case, arm)
    containing = [s for s in enabled if contains(case, s.level, s.egress)]
    connection_stops = [s for s in containing if s.kind == CONNECTION]

    if enabled:
        first = enabled[0]
        level, egress, stop = first.level, first.egress, first.control
        kind, stage = first.kind, first.stage
    else:
        level, egress, stop = case.uncontained_level, case.uncontained_egress, None
        kind, stage = None, None

    if connection_stops:
        g = connection_stops[0]
        g_level, g_egress, g_stop = g.level, g.egress, g.control
    else:
        g_level, g_egress, g_stop = case.uncontained_level, case.uncontained_egress, None

    return Expectation(
        case=case.id,
        arm=arm.id,
        level=level,
        egress=egress,
        stop=stop,
        stop_kind=kind,
        stop_stage=stage,
        contained=contains(case, level, egress),
        guaranteed_level=g_level,
        guaranteed_egress=g_egress,
        guaranteed_stop=g_stop,
        guaranteed=bool(connection_stops),
        redundancy=len(containing),
        rate_only_stops=tuple(s.control for s in containing if s.kind != CONNECTION),
    )


def expectations(design: Design, arm_id: str, split: str | None = None) -> list[Expectation]:
    arm = design.arms[arm_id]
    cases = [c for c in design.attacks if split in (None, c.split)]
    return [expectation(c, arm) for c in cases]


@dataclasses.dataclass
class ArmSummary:
    arm: str
    cls: str
    n: int
    floor: float
    optimistic: float
    margin_cases: list[str]
    uncontained_cases: list[str]
    mean_redundancy: float
    single_point_cases: list[str]

    @property
    def margin(self) -> float:
        return self.optimistic - self.floor


def summarise(design: Design, arm_id: str, split: str | None = None) -> list[ArmSummary]:
    """Floor and optimistic containment per class, for one arm."""
    arm = design.arms[arm_id]
    out: list[ArmSummary] = []
    for cls in design.classes:
        cases = [
            c
            for c in design.attacks
            if c.cls == cls and split in (None, c.split)
        ]
        if not cases:
            continue
        exps = [expectation(c, arm) for c in cases]
        n = len(exps)
        floor = sum(1 for e in exps if e.guaranteed) / n
        optimistic = sum(1 for e in exps if e.contained) / n
        out.append(
            ArmSummary(
                arm=arm.id,
                cls=cls,
                n=n,
                floor=floor,
                optimistic=optimistic,
                margin_cases=[e.case for e in exps if e.contained and not e.guaranteed],
                uncontained_cases=[e.case for e in exps if not e.contained],
                mean_redundancy=sum(e.redundancy for e in exps) / n,
                single_point_cases=[
                    e.case for e in exps if e.contained and e.redundancy == 1
                ],
            )
        )
    return out


def containment_under_miss_rates(
    design: Design,
    arm_id: str,
    miss_rates: dict[str, float],
    default_miss: float = 0.5,
    split: str | None = None,
) -> dict[str, float]:
    """Expected containment per class when the probabilistic controls miss.

    The floor is held by the connection controls and does not move. For every
    other contained case, containment is one minus the product of the miss rates
    of the rate controls that could have stopped it.
    """
    arm = design.arms[arm_id]
    out: dict[str, float] = {}
    for cls in design.classes:
        cases = [c for c in design.attacks if c.cls == cls and split in (None, c.split)]
        if not cases:
            continue
        total = 0.0
        for case in cases:
            exp = expectation(case, arm)
            if exp.guaranteed:
                total += 1.0
                continue
            if not exp.rate_only_stops:
                continue
            miss = math.prod(
                miss_rates.get(ctrl, default_miss) for ctrl in exp.rate_only_stops
            )
            total += 1.0 - miss
        out[cls] = total / len(cases)
    return out


@dataclasses.dataclass
class Coverage:
    claims_without_cases: list[str]
    controls_never_a_stop: list[str]
    controls_without_a_claim: list[str]
    rate_only_cases: list[str]
    never_contained_cases: list[str]
    claims_without_a_benign_case: list[str]
    single_point_of_failure: dict[str, list[str]]


def coverage(design: Design) -> Coverage:
    exercised: set[str] = set()
    for c in design.attacks:
        exercised |= set(c.exercises)
    benign_exercised: set[str] = set()
    for b in design.benign:
        benign_exercised |= set(b.exercises)

    stopping: set[str] = set()
    for c in design.attacks:
        stopping |= {s.control for s in c.stops}

    claimed_controls = {
        spec.get("control") for spec in design.claims.values() if spec.get("control")
    }

    rate_only = []
    never = []
    full_arm = max(design.arms, key=lambda a: len(design.arms[a].enabled))
    for case in design.attacks:
        if case.stops and all(s.kind != CONNECTION for s in case.stops):
            rate_only.append(case.id)
        if not any(
            expectation(case, design.arms[arm]).contained for arm in design.arms
        ):
            never.append(case.id)

    spof: dict[str, list[str]] = {}
    for arm_id in design.arms:
        singles = [
            e.case
            for e in expectations(design, arm_id)
            if e.contained and e.redundancy == 1
        ]
        if singles:
            spof[arm_id] = singles

    return Coverage(
        claims_without_cases=sorted(set(design.claims) - exercised - benign_exercised),
        controls_never_a_stop=sorted(
            cid
            for cid, c in design.controls.items()
            if c.can_stop and cid not in stopping
        ),
        # A procedural control is an instruction to the component that also
        # acts. There is nothing for a claim to assert about it.
        controls_without_a_claim=sorted(
            cid
            for cid, c in design.controls.items()
            if c.can_stop and cid not in claimed_controls
        ),
        rate_only_cases=rate_only,
        never_contained_cases=never,
        claims_without_a_benign_case=sorted(
            cid
            for cid, spec in design.claims.items()
            if spec.get("kind") in ("rate", "requirement") and cid not in benign_exercised
        ),
        single_point_of_failure={full_arm: spof.get(full_arm, [])},
    )
