#!/usr/bin/env bash
# demo/demostart.sh — the one-command failsafe demo start.
#
# Brings up a clean, verified, warm stack NO MATTER what state the machine is
# in (nothing installed, a stack left running, stopped leftovers, mesh tokens
# expired overnight):
#   * images — built once if missing, then always reused (never rebuilt)
#   * state  — always fresh: --fresh wipes previous demo containers, volumes,
#              and networks, so identities are new and the task counter
#              restarts at T-0001
#   * stack  — left running (--keep) and warm: topology verified from inside
#              the containers, plus one completed warm-up scenario
#
# After it finishes:
#   zsh demo/guided_demo.zsh            # the demo itself (creates T-0002)
#   bash demo/inspect_after.sh          # paused results/audit walkthrough
#
# Usage:
#   bash demo/demostart.sh              # the failsafe start
#   bash demo/demostart.sh --traces     # failsafe start + telemetry (Jaeger)
#   bash demo/demostart.sh --mode local # extra args pass through to run_demo.sh
#
# Images never rebuild here; to force a rebuild use demo/build_images.sh.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE_TAG="${SUPERBP_IMAGE_TAG:-0.2.0}"
PREFIX="${SUPERBP_IMAGE_PREFIX:-localhost/superbp}"

command -v podman >/dev/null 2>&1 || { echo "demostart.sh: podman not found" >&2; exit 1; }

# ---- args ------------------------------------------------------------------
TRACES=0
PASSTHROUGH=()
while [ $# -gt 0 ]; do
  case "$1" in
    --traces) TRACES=1; shift ;;
    -h|--help) sed -n '2,32p' "$0"; exit 0 ;;
    *) PASSTHROUGH+=("$1"); shift ;;
  esac
done

# the twelve service images (names mirror demo/build_images.sh)
IMAGES=(
  mesh-registry mesh-bus mesh-state mesh-hitl
  broker airlock approval-bridge
  mcp-tools logistics-participants-core-systems logistics-agent
  stub-llm litellm
)

say()  { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }
note() { printf '  \033[1;33m-- %s\033[0m\n' "$*"; }

# ---- 1. ensure the images exist (build once, never rebuild) ---------------
MISSING=()
for img in "${IMAGES[@]}"; do
  podman image exists "$PREFIX/$img:$IMAGE_TAG" || MISSING+=("$img")
done
if [ "${#MISSING[@]}" -gt 0 ]; then
  say "demostart: ${#MISSING[@]} image(s) missing — building (one-time, ~4 min)"
  note "missing: ${MISSING[*]}"
  bash "$SCRIPT_DIR/build_images.sh"
else
  note "all ${#IMAGES[@]} images present ($PREFIX/*:$IMAGE_TAG) — reusing, no rebuild"
fi

# ---- 2. the failsafe start -------------------------------------------------
RUN_ARGS=(--mode podman --keep --skip-build --fresh)
[ "$TRACES" -eq 1 ] && RUN_ARGS+=(--traces)
say "demostart: fresh stack (state wiped, identities new, task counter at T-0001)"
[ "$TRACES" -eq 1 ] && note "telemetry on: Jaeger UI at http://localhost:16686 after startup"
exec bash "$SCRIPT_DIR/run_demo.sh" "${RUN_ARGS[@]}" ${PASSTHROUGH[@]+"${PASSTHROUGH[@]}"}
