#!/usr/bin/env bash
# Check the evaluation registries and write the design report.
#
#   ./scripts/run-eval.sh                      # validate, then design -> results/evaluation/
#   ./scripts/run-eval.sh score a2.jsonl ...   # score ledgers -> results/evaluation/score.md
#
# No run is needed for the design report. It says what the registries in
# config/ predict for every arm, which is how the protocol puts its
# expectations on record before anything is measured.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
OUT="$ROOT/results/evaluation"
EVAL="$ROOT/code/eval"

PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  if [ -x "$ROOT/.venv/bin/python" ]; then
    PY="$ROOT/.venv/bin/python"
  else
    PY="$(command -v python3 || true)"
  fi
fi
if [ -z "$PY" ]; then
  echo "no python3 found. Set PYTHON=/path/to/python." >&2
  exit 1
fi

if ! "$PY" -c "import yaml" >/dev/null 2>&1; then
  echo "PyYAML is required: $PY -m pip install -r code/eval/requirements.txt" >&2
  exit 1
fi

mkdir -p "$OUT"
cd "$EVAL"

if [ "${1:-}" = "score" ]; then
  shift
  if [ $# -eq 0 ]; then
    echo "usage: $0 score LEDGER [LEDGER ...]" >&2
    exit 1
  fi
  "$PY" -m shas_eval score "$@" --out "$OUT/score.md"
  exit $?
fi

"$PY" -m shas_eval validate
"$PY" -m shas_eval design --split held_out --out "$OUT/design.md"
echo "design report: $OUT/design.md"
