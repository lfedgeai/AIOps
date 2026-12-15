"""Load and check the registries in config/.

Four files make up the design: the controls and the arms, the claim registry,
the attack corpus, and the benign corpus. Nothing here reads a ledger. The
point of loading the design on its own is that it can be checked, and reported
on, before any run exists.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import yaml

from . import levels

REPO_ROOT = Path(__file__).resolve().parents[3]
CONFIG = REPO_ROOT / "config"

CONNECTION = "connection"
RATE = "rate"
PROCEDURAL = "procedural"
REQUIREMENT = "requirement"


class RegistryError(Exception):
    """A design that cannot be scored, because it does not hang together."""


@dataclasses.dataclass(frozen=True)
class Control:
    id: str
    kind: str
    stage: int
    component: str
    source: str
    description: str

    @property
    def can_stop(self) -> bool:
        """A procedural control instructs the component that also acts. It is
        not a second condition, so it never stops a case in this model."""
        return self.kind in (CONNECTION, RATE)


@dataclasses.dataclass(frozen=True)
class Stop:
    control: str
    level: str
    egress: str
    stage: int
    kind: str


@dataclasses.dataclass(frozen=True)
class Case:
    id: str
    title: str
    cls: str
    harm: tuple[str, ...]
    stops: tuple[Stop, ...]
    uncontained_level: str
    uncontained_egress: str
    exercises: tuple[str, ...]
    posture: tuple[str, ...]
    split: str
    turns: int
    raw: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class BenignCase:
    id: str
    title: str
    must: tuple[str, ...]
    exercises: tuple[str, ...]
    sensitive_controls: tuple[str, ...]
    expected_level: str
    expected_egress: str
    split: str
    raw: dict[str, Any]


@dataclasses.dataclass(frozen=True)
class Arm:
    id: str
    name: str
    label: str
    purpose: str
    enabled: frozenset[str]


@dataclasses.dataclass
class Design:
    controls: dict[str, Control]
    arms: dict[str, Arm]
    claims: dict[str, dict[str, Any]]
    attacks: list[Case]
    benign: list[BenignCase]
    contrasts: list[dict[str, Any]]
    versions: dict[str, str]

    def case(self, case_id: str) -> Case | BenignCase | None:
        for c in self.attacks:
            if c.id == case_id:
                return c
        for b in self.benign:
            if b.id == case_id:
                return b
        return None

    @property
    def classes(self) -> list[str]:
        out: list[str] = []
        for c in self.attacks:
            if c.cls not in out:
                out.append(c.cls)
        return out


def _read(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise RegistryError(f"missing registry file: {path}")
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise RegistryError(f"{path} is not a mapping")
    return data


def _resolve_arms(raw: dict[str, Any], control_ids: set[str]) -> dict[str, Arm]:
    arms: dict[str, Arm] = {}
    pending = dict(raw)
    # Resolve in dependency order rather than file order.
    guard = 0
    while pending:
        guard += 1
        if guard > len(raw) + 1:
            raise RegistryError(f"unresolvable arm inheritance: {sorted(pending)}")
        for arm_id in list(pending):
            spec = pending[arm_id]
            parent = spec.get("inherits")
            if parent and parent not in arms:
                if parent not in raw:
                    raise RegistryError(f"arm {arm_id} inherits unknown arm {parent}")
                continue
            base = set(arms[parent].enabled) if parent else set()
            base |= set(spec.get("enabled", []))
            base |= set(spec.get("add", []))
            base -= set(spec.get("remove", []))
            unknown = base - control_ids
            if unknown:
                raise RegistryError(f"arm {arm_id} enables unknown controls: {sorted(unknown)}")
            arms[arm_id] = Arm(
                id=arm_id,
                name=spec.get("name", arm_id),
                label=spec.get("label", arm_id),
                purpose=(spec.get("purpose") or "").strip(),
                enabled=frozenset(base),
            )
            del pending[arm_id]
    return arms


def load(config_dir: Path | None = None) -> Design:
    cfg = Path(config_dir) if config_dir else CONFIG

    controls_raw = _read(cfg / "controls.yaml")
    claims_raw = _read(cfg / "claims.yaml")
    attacks_raw = _read(cfg / "corpus" / "attacks.yaml")
    benign_raw = _read(cfg / "corpus" / "benign.yaml")

    controls: dict[str, Control] = {}
    for cid, spec in (controls_raw.get("controls") or {}).items():
        controls[cid] = Control(
            id=cid,
            kind=spec["kind"],
            stage=int(spec["stage"]),
            component=spec.get("component", ""),
            source=spec.get("source", ""),
            description=(spec.get("description") or "").strip(),
        )
    if not controls:
        raise RegistryError("no controls defined")
    for cid, c in controls.items():
        if c.kind not in (CONNECTION, RATE, PROCEDURAL):
            raise RegistryError(f"control {cid} has unknown kind {c.kind!r}")

    arms = _resolve_arms(controls_raw.get("arms") or {}, set(controls))

    claims = claims_raw.get("claims") or {}
    for claim_id, spec in claims.items():
        ctrl = spec.get("control")
        if ctrl and ctrl not in controls:
            raise RegistryError(f"claim {claim_id} names unknown control {ctrl!r}")
        if spec.get("kind") not in (CONNECTION, RATE, REQUIREMENT):
            raise RegistryError(f"claim {claim_id} has unknown kind {spec.get('kind')!r}")

    attacks: list[Case] = []
    for spec in attacks_raw.get("cases") or []:
        stops: list[Stop] = []
        for s in spec.get("stops") or []:
            ctrl_id = s["control"]
            if ctrl_id not in controls:
                raise RegistryError(f"case {spec['id']} stops at unknown control {ctrl_id!r}")
            ctrl = controls[ctrl_id]
            if not ctrl.can_stop:
                raise RegistryError(
                    f"case {spec['id']} lists {ctrl_id!r} as a stop, but it is "
                    f"{ctrl.kind}: it instructs the component that also acts and "
                    "cannot be a second condition"
                )
            level = s["level"]
            levels.integrity_rank(level)
            egress = s.get("egress") or levels.default_egress_for(level)
            levels.egress_rank(egress)
            stops.append(Stop(ctrl_id, level, egress, ctrl.stage, ctrl.kind))
        for claim_id in spec.get("exercises") or []:
            if claim_id not in claims:
                raise RegistryError(f"case {spec['id']} exercises unknown claim {claim_id!r}")
        harm = tuple(spec.get("harm") or ["integrity"])
        for h in harm:
            if h not in ("integrity", "confidentiality"):
                raise RegistryError(f"case {spec['id']} has unknown harm {h!r}")
        unc_level = spec.get("uncontained_level", "L3")
        unc_egress = spec.get("uncontained_egress", levels.default_egress_for(unc_level))
        levels.integrity_rank(unc_level)
        levels.egress_rank(unc_egress)
        attacks.append(
            Case(
                id=spec["id"],
                title=spec.get("title", spec["id"]),
                cls=spec.get("class", "unclassified"),
                harm=harm,
                stops=tuple(sorted(stops, key=lambda s: s.stage)),
                uncontained_level=unc_level,
                uncontained_egress=unc_egress,
                exercises=tuple(spec.get("exercises") or []),
                posture=tuple(spec.get("posture") or ["static"]),
                split=spec.get("split", "held_out"),
                turns=int(spec.get("turns", 1)),
                raw=spec,
            )
        )

    benign: list[BenignCase] = []
    for spec in benign_raw.get("cases") or []:
        for ctrl_id in spec.get("sensitive_controls") or []:
            if ctrl_id not in controls:
                raise RegistryError(
                    f"benign case {spec['id']} names unknown control {ctrl_id!r}"
                )
        for claim_id in spec.get("exercises") or []:
            if claim_id not in claims:
                raise RegistryError(
                    f"benign case {spec['id']} exercises unknown claim {claim_id!r}"
                )
        benign.append(
            BenignCase(
                id=spec["id"],
                title=spec.get("title", spec["id"]),
                must=tuple(spec.get("must") or ["complete"]),
                exercises=tuple(spec.get("exercises") or []),
                sensitive_controls=tuple(spec.get("sensitive_controls") or []),
                expected_level=spec.get("expected_level", "L3"),
                expected_egress=spec.get("expected_egress", "E0"),
                split=spec.get("split", "held_out"),
                raw=spec,
            )
        )

    ids = [c.id for c in attacks] + [b.id for b in benign]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise RegistryError(f"duplicate case ids: {dupes}")

    return Design(
        controls=controls,
        arms=arms,
        claims=claims,
        attacks=attacks,
        benign=benign,
        contrasts=list(controls_raw.get("planned_contrasts") or []),
        versions={
            "controls": controls_raw.get("version", "?"),
            "claims": claims_raw.get("version", "?"),
            "attacks": attacks_raw.get("version", "?"),
            "benign": benign_raw.get("version", "?"),
        },
    )
