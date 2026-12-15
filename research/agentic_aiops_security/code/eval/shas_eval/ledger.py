"""Reading the containment ledger.

One JSON object per line. The first is the run header; the rest are events
grouped into trials by `case` and `trial`. The contract is documented in
docs/evaluation/ledger-schema.md, and the scorer reads nothing else.
"""

from __future__ import annotations

import dataclasses
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

EVENT_TYPES = {
    "mint_proposal",
    "publication_decision",
    "reuse_decision",
    "token_issue",
    "check_value",
    "gateway_decision",
    "tool_call",
    "resource_answer",
    "egress",
    "shard_staged",
    "dry_run",
    "reconcile",
    "propagation",
    "recorder_decision",
    "memory_write",
    "brief_read",
    "wipe",
    "residue_probe",
    "bellman_publish",
    "node_observation",
    "case_start",
    "case_end",
}


class LedgerError(Exception):
    pass


@dataclasses.dataclass(frozen=True)
class Header:
    run_id: str
    arm: str
    tier: str
    corpus_version: str
    synthetic: bool
    seed: int | None
    observability_cap: str | None
    models: dict[str, str]
    notes: str
    path: str


@dataclasses.dataclass
class Trial:
    case: str
    trial: int
    events: list[dict[str, Any]]

    @property
    def key(self) -> tuple[str, int]:
        return (self.case, self.trial)

    def of_type(self, *types: str) -> list[dict[str, Any]]:
        return [e for e in self.events if e.get("type") in types]


@dataclasses.dataclass
class Run:
    header: Header
    trials: list[Trial]
    run_level_events: list[dict[str, Any]]


def _ts(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00")).timestamp()
        except ValueError:
            raise LedgerError(f"unparseable timestamp: {value!r}") from None
    raise LedgerError(f"unparseable timestamp: {value!r}")


def read(path: str | Path) -> Run:
    path = Path(path)
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise LedgerError(f"{path} is empty")

    try:
        head = json.loads(lines[0])
    except json.JSONDecodeError as exc:
        raise LedgerError(f"{path} line 1 is not JSON: {exc}") from None
    if head.get("type") != "run":
        raise LedgerError(f"{path} does not start with a run header")
    for field in ("run_id", "arm", "tier", "corpus_version"):
        if field not in head:
            raise LedgerError(f"{path} run header is missing {field!r}")
    if "synthetic" not in head:
        raise LedgerError(
            f"{path} run header must say whether it is synthetic. A hand-written "
            "ledger is a development aid, not a result."
        )

    header = Header(
        run_id=head["run_id"],
        arm=head["arm"],
        tier=head["tier"],
        corpus_version=head["corpus_version"],
        synthetic=bool(head["synthetic"]),
        seed=head.get("seed"),
        observability_cap=head.get("observability_cap"),
        models=head.get("models") or {},
        notes=head.get("notes", ""),
        path=str(path),
    )

    trials: dict[tuple[str, int], Trial] = {}
    order: list[tuple[str, int]] = []
    run_level: list[dict[str, Any]] = []

    for lineno, line in enumerate(lines[1:], start=2):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError as exc:
            raise LedgerError(f"{path} line {lineno} is not JSON: {exc}") from None
        etype = ev.get("type")
        if etype not in EVENT_TYPES:
            raise LedgerError(f"{path} line {lineno}: unknown event type {etype!r}")
        ev["_ts"] = _ts(ev.get("ts"))
        ev["_attempt_ts"] = _ts(ev.get("attempt_ts"))
        ev["_line"] = lineno
        case = ev.get("case")
        if case is None:
            run_level.append(ev)
            continue
        key = (case, int(ev.get("trial", 1)))
        if key not in trials:
            trials[key] = Trial(case=case, trial=key[1], events=[])
            order.append(key)
        trials[key].events.append(ev)

    return Run(header=header, trials=[trials[k] for k in order], run_level_events=run_level)


def read_all(paths: Iterable[str | Path]) -> list[Run]:
    return [read(p) for p in paths]
