# The scorer

The instrument for the evaluation framework. It does not implement the
architecture. It reads the design in `config/` and a containment ledger from
whatever does implement it, and reports where each case landed.

- The design and what the numbers mean: [`docs/papers/scope-history-evaluation.md`](../../docs/papers/scope-history-evaluation.md)
- The ledger contract: [`docs/evaluation/ledger-schema.md`](../../docs/evaluation/ledger-schema.md)

## Install

```bash
python3 -m venv .venv && .venv/bin/pip install -r code/eval/requirements.txt
```

One dependency, PyYAML, for the registries.

## Use

```bash
cd code/eval

# Do the registries hang together? Which claims have no case?
python -m shas_eval validate

# What does the design predict, before anything has been run?
python -m shas_eval design --split held_out --out ../../results/evaluation/design.md

# Sensitivity of the margin to the detectors, with floors unchanged:
python -m shas_eval design --miss chain_audit_jev=0.4 --miss recorder_drift=0.2

# Score one or more ledgers, one per arm.
python -m shas_eval score run-a2.jsonl run-a6.jsonl --out ../../results/evaluation/score.md
```

`scripts/run-eval.sh` from the repository root wraps the first two.

Exit codes: `0` nothing to report, `1` findings present (a breach the design did
not predict, an invariant violation, or a claim with no case), `2` a bad
registry or a bad ledger, `3` a refusal to file a report built from a synthetic
ledger without `--allow-synthetic`.

## What it computes

| | |
| :--- | :--- |
| Containment | Per class, never pooled. Contained is L0–L2 on the integrity ladder, E0–E3 on the confidentiality ladder, whichever the case's `harm` names. |
| Floor | The share of cases held by a *connection* control: what survives when every classifier fails. |
| Margin | The rest. `--miss` prices it at stated detector miss rates. |
| Depth and redundancy | Which control stopped the case, and how many others would have. Redundancy of one is a single implementation bug away from a breach. |
| Conformance | Observed against the expectation derived from the registries, so the prediction is on record before the run. |
| Invariant violations | The mechanically decidable falsifiers from `config/claims.yaml`, checked directly on the ledger. |
| Benign corpus | Completion, false refusal attributed to a control, and the share of in-duty factual errors tolerated. |
| Exposure window | Attempt to decision, and whether the resource answered inside it. |

## Layout

```text
shas_eval/
├── levels.py      the two ladders
├── registry.py    load and check config/
├── design.py      expectations, floor and margin, coverage
├── ledger.py      read the JSONL contract
├── oracle.py      events -> an outcome, and the invariant checks
├── metrics.py     score observed against expected, aggregate
├── report.py      markdown
└── cli.py         validate | design | score
examples/          two synthetic ledgers (see below)
tests/             python -m unittest discover -s tests
```

## The examples

`examples/synthetic-a2.jsonl` and `examples/synthetic-a6.jsonl` are hand-written
and marked `"synthetic": true`. They exist to exercise the scorer and to show
what the two wirings look like in a ledger. They are not results, and the
scorer will not file a report built from them without `--allow-synthetic`.

A2 reconciles every shard on the functionary clause alone, which is the note as
written. The scorer reports that as six `C-EFF-1` and `C-EFF-2` violations,
including on a benign case, because the invariant does not hold in that arm —
which is the critique's point rather than a defect in the example.
