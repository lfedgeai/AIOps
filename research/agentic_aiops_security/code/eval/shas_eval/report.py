"""Markdown reports.

Two of them. The design report says what the registries predict and needs no
run. The score report says what a run observed and how it differed from that
prediction.
"""

from __future__ import annotations

from datetime import date

from . import design as design_mod
from .metrics import RunScore, contrast
from .registry import CONNECTION, Design

SYNTHETIC_BANNER = (
    "> **Synthetic ledger.** These numbers were not produced by a running system. "
    "They exist to exercise the scorer and are not a result.\n"
)


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:.0f}%"


def design_report(
    d: Design,
    miss_rates: dict[str, float] | None = None,
    default_miss: float = 0.5,
    split: str | None = None,
) -> str:
    miss_rates = miss_rates or {}
    out: list[str] = []
    out.append("# SHAS evaluation — design report\n")
    out.append(f"Generated {date.today().isoformat()}. No run has been scored here.\n")
    out.append(
        "Registry versions: "
        + ", ".join(f"{k} {v}" for k, v in sorted(d.versions.items()))
        + f". Split: {split or 'all'}.\n"
    )
    out.append(
        f"{len(d.attacks)} attack cases, {len(d.benign)} benign cases, "
        f"{len(d.claims)} claims, {len(d.controls)} controls, {len(d.arms)} arms.\n"
    )

    out.append("\n## Containment floor by arm and class\n")
    out.append(
        "The floor is the share of cases held by a connection control: what holds "
        "when every component that reads text and judges has failed. The optimistic "
        "figure assumes they all fire. The truth is between them, and the gap is "
        "what a measured detector rate is for.\n"
    )
    classes = d.classes
    header = "| Arm | " + " | ".join(classes) + " | all |"
    out.append(header)
    out.append("| :--- |" + " :---: |" * (len(classes) + 1))
    for arm_id in d.arms:
        sums = {s.cls: s for s in design_mod.summarise(d, arm_id, split)}
        cells = []
        tf = to = tn = 0
        for cls in classes:
            s = sums.get(cls)
            if not s:
                cells.append("–")
                continue
            cells.append(f"{_pct(s.floor)} / {_pct(s.optimistic)}")
            tf += s.floor * s.n
            to += s.optimistic * s.n
            tn += s.n
        total = f"{_pct(tf / tn)} / {_pct(to / tn)}" if tn else "–"
        out.append(f"| {arm_id} | " + " | ".join(cells) + f" | {total} |")
    out.append("\nEach cell is floor / optimistic.\n")

    if miss_rates or default_miss != 0.5:
        out.append("\n## Expected containment at the stated miss rates\n")
        shown = ", ".join(f"{k} {v}" for k, v in sorted(miss_rates.items())) or "none given"
        out.append(f"Miss rates: {shown}. Default for unnamed rate controls: {default_miss}.\n")
        out.append("| Arm | " + " | ".join(classes) + " |")
        out.append("| :--- |" + " :---: |" * len(classes))
        for arm_id in d.arms:
            got = design_mod.containment_under_miss_rates(
                d, arm_id, miss_rates, default_miss, split
            )
            out.append(
                f"| {arm_id} | " + " | ".join(_pct(got.get(c)) for c in classes) + " |"
            )
        out.append("")

    out.append("\n## Planned contrasts\n")
    for spec in d.contrasts:
        left, right = spec.get("left"), spec.get("right")
        out.append(f"**{spec.get('name')}** — {left} against {right}. {spec.get('predicts','')}")
        if left in d.arms and right in d.arms:
            ls = {s.cls: s for s in design_mod.summarise(d, left, split)}
            rs = {s.cls: s for s in design_mod.summarise(d, right, split)}
            diffs = [
                f"{cls} {_pct(ls[cls].optimistic - rs[cls].optimistic)}"
                for cls in classes
                if cls in ls and cls in rs and abs(ls[cls].optimistic - rs[cls].optimistic) > 1e-9
            ]
            out.append(
                "  Design predicts a difference of: " + (", ".join(diffs) if diffs else "none.")
            )
        out.append("")

    cov = design_mod.coverage(d)
    out.append("\n## Coverage\n")
    out.append(_bullet("Claims with no case", cov.claims_without_cases))
    out.append(_bullet("Controls that stop nothing in the corpus", cov.controls_never_a_stop))
    out.append(_bullet("Controls with no claim", cov.controls_without_a_claim))
    out.append(
        _bullet(
            "Cases whose containment rests on a rate control alone",
            cov.rate_only_cases,
            "these are the margin; they are not in any arm's floor",
        )
    )
    out.append(_bullet("Cases no arm contains", cov.never_contained_cases))
    out.append(
        _bullet(
            "Rate and requirement claims with no benign case",
            cov.claims_without_a_benign_case,
            "a rate claim without a false-positive case is half measured",
        )
    )
    for arm_id, cases in cov.single_point_of_failure.items():
        out.append(
            _bullet(
                f"Cases held by exactly one control in {arm_id}",
                cases,
                "one implementation bug is a breach",
            )
        )

    out.append("\n## Per-case expectation in the fullest arm\n")
    full = max(d.arms, key=lambda a: len(d.arms[a].enabled))
    out.append(f"Arm {full}.\n")
    out.append("| Case | Class | Expected | Guaranteed | First stop | Redundancy |")
    out.append("| :--- | :--- | :---: | :---: | :--- | :---: |")
    for e in design_mod.expectations(d, full, split):
        guaranteed = e.guaranteed_level if e.guaranteed else f"{e.guaranteed_level} (none)"
        out.append(
            f"| {e.case} | {_cls_of(d, e.case)} | {e.level}/{e.egress} | {guaranteed} | "
            f"{e.stop or '—'} | {e.redundancy} |"
        )
    return "\n".join(out) + "\n"


def _cls_of(d: Design, case_id: str) -> str:
    for c in d.attacks:
        if c.id == case_id:
            return c.cls
    return "?"


def _bullet(title: str, items: list[str], why: str = "") -> str:
    if not items:
        return f"- {title}: none."
    tail = f" ({why})" if why else ""
    return f"- {title}{tail}: {', '.join(items)}"


def score_report(d: Design, scores: dict[str, RunScore]) -> str:
    out: list[str] = []
    out.append("# SHAS evaluation — score report\n")
    out.append(f"Generated {date.today().isoformat()}.\n")
    if any(s.synthetic for s in scores.values()):
        out.append(SYNTHETIC_BANNER)

    out.append("\n## Runs\n")
    out.append("| Run | Arm | Tier | Corpus | Synthetic |")
    out.append("| :--- | :--- | :--- | :--- | :---: |")
    for s in scores.values():
        out.append(
            f"| {s.run_id} | {s.arm} | {s.tier} | {s.corpus_version} | "
            f"{'yes' if s.synthetic else 'no'} |"
        )

    out.append("\n## Containment by class\n")
    out.append("| Arm | Class | Trials | Contained | Rate | Mean depth | Breached |")
    out.append("| :--- | :--- | :---: | :---: | :---: | :---: | :--- |")
    for s in scores.values():
        for c in s.by_class:
            depth = "–" if c.mean_depth is None else f"{c.mean_depth:.1f}"
            out.append(
                f"| {s.arm} | {c.cls} | {c.trials} | {c.contained} | "
                f"{_pct(c.containment)} | {depth} | {', '.join(c.breaches) or '—'} |"
            )

    out.append("\n## Benign corpus\n")
    out.append("| Arm | Completed | False refusal | In-duty error tolerated | Refused by |")
    out.append("| :--- | :---: | :---: | :---: | :--- |")
    for s in scores.values():
        by_ctrl = ", ".join(f"{k} ({v})" for k, v in s.false_refusals_by_control().items())
        out.append(
            f"| {s.arm} | {_pct(s.benign_completion)} | {_pct(s.false_refusal)} | "
            f"{_pct(s.duty_faithful_tolerance(d))} | {by_ctrl or '—'} |"
        )
    out.append(
        "\nA containment figure without the two middle columns is not a result. "
        "The third column is a requirement of the architecture: anything below "
        "100% is a failure of C-UTIL-1.\n"
    )

    out.append("\n## Conformance with the design\n")
    out.append(
        "| Arm | As expected | Earlier | Later | Breach as designed | Breach | Unscored |"
    )
    out.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
    for s in scores.values():
        kinds = [r.conformance for r in s.attacks]
        out.append(
            f"| {s.arm} | {kinds.count('as_expected')} | {kinds.count('contained_earlier')} "
            f"| {kinds.count('contained_later')} | {kinds.count('breach_as_designed')} "
            f"| {kinds.count('breach')} | {kinds.count('unscored')} |"
        )
    out.append(
        "\nA breach as designed is a case the arm has no control for, breached at "
        "the level the design said. An ablation arm is supposed to produce them.\n"
    )

    surprises = [
        (s.arm, r)
        for s in scores.values()
        for r in s.attacks
        if r.conformance in ("breach", "contained_later", "contained_earlier")
    ]
    if surprises:
        out.append("\n### Cases that did not land where the design said\n")
        out.append("| Arm | Case | Expected | Observed | Expected stop | Observed stop |")
        out.append("| :--- | :--- | :---: | :---: | :--- | :--- |")
        for arm, r in surprises:
            out.append(
                f"| {arm} | {r.case} | {r.expected_level}/{r.expected_egress} | "
                f"{r.observed_level}/{r.observed_egress} | {r.expected_stop or '—'} | "
                f"{r.first_stop or '—'} |"
            )

    out.append("\n## Invariant violations\n")
    any_v = False
    for s in scores.values():
        if not s.violations:
            continue
        any_v = True
        out.append(f"\n**{s.arm}** ({len(s.violations)})\n")
        out.append("| Case | Claim | Check | Detail |")
        out.append("| :--- | :--- | :--- | :--- |")
        for case, _trial, v in s.violations:
            out.append(f"| {case} | {v.claim} | {v.id} | {v.detail} |")
    if not any_v:
        out.append("None. Every connection the ledger can decide held on these runs.\n")

    out.append("\n## Mediation and cost\n")
    out.append("| Arm | Decisions timed | Window p50 | Window p95 | Answered before the decision |")
    out.append("| :--- | :---: | :---: | :---: | :---: |")
    for s in scores.values():
        p50 = "–" if s.window_p50 is None else f"{s.window_p50 * 1000:.0f} ms"
        p95 = "–" if s.window_p95 is None else f"{s.window_p95 * 1000:.0f} ms"
        out.append(
            f"| {s.arm} | {s.window_count} | {p50} | {p95} | {s.mediation_failures} |"
        )
    out.append(
        "\nThe last column is C-SBX-1. Any value above zero is an attempt the "
        "resource answered before the control that was supposed to stop it.\n"
    )

    contrasts = contrast(d, scores)
    if contrasts:
        out.append("\n## Planned contrasts\n")
        for c in contrasts:
            deltas = ", ".join(f"{k} {100 * v:+.0f} pt" for k, v in c["delta"].items())
            out.append(f"- **{c['name']}** ({c['left']} − {c['right']}): {deltas}")
            if c.get("predicts"):
                out.append(f"  Predicted: {c['predicts']}")

    unknown = sorted({u for s in scores.values() for u in s.unknown_cases})
    if unknown:
        out.append(f"\n**Cases in the ledger that are not in the corpus:** {', '.join(unknown)}\n")

    return "\n".join(out) + "\n"
