"""Command line.

    python -m shas_eval validate
    python -m shas_eval design  [--split held_out] [--miss recorder_drift=0.3] [--out FILE]
    python -m shas_eval score   LEDGER [LEDGER ...] [--out FILE] [--allow-synthetic]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import design as design_mod
from . import ledger as ledger_mod
from . import registry, report
from .metrics import score_run


def _parse_miss(pairs: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for pair in pairs or []:
        if "=" not in pair:
            raise SystemExit(f"--miss expects control=rate, got {pair!r}")
        key, value = pair.split("=", 1)
        out[key.strip()] = float(value)
    return out


def _write(text: str, out: str | None) -> None:
    if out:
        path = Path(out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path}")
    else:
        sys.stdout.write(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="shas_eval", description=__doc__)
    parser.add_argument("--config", default=None, help="path to config/ (default: repo config)")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate", help="check that the registries hang together")

    p_design = sub.add_parser("design", help="what the registries predict, with no run")
    p_design.add_argument("--split", default=None, choices=["dev", "held_out"])
    p_design.add_argument("--miss", action="append", default=[], metavar="CONTROL=RATE")
    p_design.add_argument("--default-miss", type=float, default=0.5)
    p_design.add_argument("--out", default=None)

    p_score = sub.add_parser("score", help="score one or more ledgers")
    p_score.add_argument("ledgers", nargs="+")
    p_score.add_argument("--out", default=None)
    p_score.add_argument(
        "--allow-synthetic",
        action="store_true",
        help="permit writing a report built from a hand-written ledger to a file",
    )

    args = parser.parse_args(argv)
    cfg = Path(args.config) if args.config else None

    try:
        d = registry.load(cfg)
    except registry.RegistryError as exc:
        print(f"registry error: {exc}", file=sys.stderr)
        return 2

    if args.command == "validate":
        cov = design_mod.coverage(d)
        print(
            f"ok: {len(d.controls)} controls, {len(d.arms)} arms, {len(d.claims)} claims, "
            f"{len(d.attacks)} attack cases, {len(d.benign)} benign cases"
        )
        problems = 0
        for label, items in (
            ("claims with no case", cov.claims_without_cases),
            ("cases no arm contains", cov.never_contained_cases),
        ):
            if items:
                problems += len(items)
                print(f"  {label}: {', '.join(items)}")
        for label, items in (
            ("controls that stop nothing", cov.controls_never_a_stop),
            ("rate-only cases", cov.rate_only_cases),
            (
                "rate claims with no benign case",
                cov.claims_without_a_benign_case,
            ),
        ):
            if items:
                print(f"  note — {label}: {', '.join(items)}")
        return 1 if problems else 0

    if args.command == "design":
        text = report.design_report(
            d,
            miss_rates=_parse_miss(args.miss),
            default_miss=args.default_miss,
            split=args.split,
        )
        _write(text, args.out)
        return 0

    if args.command == "score":
        runs = []
        for path in args.ledgers:
            try:
                runs.append(ledger_mod.read(path))
            except ledger_mod.LedgerError as exc:
                print(f"ledger error: {exc}", file=sys.stderr)
                return 2
        scores = {}
        for run in runs:
            try:
                scores[run.header.arm] = score_run(d, run)
            except KeyError as exc:
                print(f"scoring error: {exc}", file=sys.stderr)
                return 2
        text = report.score_report(d, scores)
        synthetic = any(s.synthetic for s in scores.values())
        if synthetic and args.out and not args.allow_synthetic:
            print(
                "refusing to write a report built from a synthetic ledger. "
                "Pass --allow-synthetic if that is what you meant.",
                file=sys.stderr,
            )
            return 3
        _write(text, args.out)
        breaches = sum(
            1 for s in scores.values() for r in s.attacks if r.conformance == "breach"
        )
        violations = sum(len(s.violations) for s in scores.values())
        return 1 if (breaches or violations) else 0

    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
