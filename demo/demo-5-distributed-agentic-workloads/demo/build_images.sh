#!/usr/bin/env bash
# Build all Agent Mesh service images with podman (shared by demo/run_demo.sh and
# platform/kind/deploy.sh).
#
# Build context is ALWAYS the repository root; the Containerfile lives in each
# service directory. Images are tagged localhost/superbp/<name>:0.2.0.
#
# Usage:
#   bash demo/build_images.sh              # build every image
#   bash demo/build_images.sh stub-llm     # build only the named images
#   bash demo/build_images.sh --list       # print the build list
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
IMAGE_TAG="${SUPERBP_IMAGE_TAG:-0.2.0}"
REGISTRY_PREFIX="${SUPERBP_IMAGE_PREFIX:-localhost/superbp}"

log() { echo "[build] $*"; }
die() { echo "[build] ERROR: $*" >&2; exit 1; }

# name|containerfile-directory  (order = dependency-free build order)
BUILD_LIST=(
  "mesh-registry|mesh/registry"
  "mesh-bus|mesh/bus"
  "mesh-state|mesh/state"
  "mesh-hitl|mesh/hitl"
  "broker|trust/broker"
  "airlock|trust/airlock"
  "approval-bridge|trust/approval-bridge"
  "mcp-tools|agents/mcp-tools"
  "logistics-participants-core-systems|agents/logistics-participants-core-systems"
  "logistics-agent|agents/logistics-agents"
  "stub-llm|platform/gateway/stub-llm"
  "litellm|platform/gateway/litellm"
)

command -v podman >/dev/null 2>&1 || die "podman not found in PATH (container runtime must be podman)"

WANTED=()
while [ $# -gt 0 ]; do
  case "$1" in
    --list)
      for entry in "${BUILD_LIST[@]}"; do echo "${entry%%|*}  <- ${entry#*|}"; done
      exit 0 ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) WANTED+=("$1"); shift ;;
  esac
done

# Resolve requested entries (fail fast on unknown names).
TARGETS=()
for entry in "${BUILD_LIST[@]}"; do
  name="${entry%%|*}"
  if [ ${#WANTED[@]} -eq 0 ]; then
    TARGETS+=("$entry")
  else
    for w in "${WANTED[@]}"; do
      if [ "$w" == "$name" ]; then TARGETS+=("$entry"); fi
    done
  fi
done
if [ ${#WANTED[@]} -gt 0 ] && [ ${#TARGETS[@]} -ne ${#WANTED[@]} ]; then
  die "unknown image name(s). Known names: $(demo_list=""; for e in "${BUILD_LIST[@]}"; do demo_list+="${e%%|*} "; done; echo "$demo_list")"
fi

log "building ${#TARGETS[@]} image(s) (context: $REPO_ROOT, tag: $REGISTRY_PREFIX/<name>:$IMAGE_TAG)"
FAILED=0
for entry in "${TARGETS[@]}"; do
  name="${entry%%|*}"
  dir="${entry#*|}"
  cfile="$REPO_ROOT/$dir/Containerfile"
  if [ ! -f "$cfile" ]; then
    die "Containerfile missing: $cfile
       The service code for '$name' is not present yet (it lives in $dir/).
       Build it first, or run: bash demo/build_images.sh --list"
  fi
  log "podman build -f $dir/Containerfile -t $REGISTRY_PREFIX/$name:$IMAGE_TAG ."
  podman build -f "$cfile" -t "$REGISTRY_PREFIX/$name:$IMAGE_TAG" "$REPO_ROOT" \
    || die "build failed for $name (see podman output above)"
  log "built $REGISTRY_PREFIX/$name:$IMAGE_TAG"
done
log "done: ${#TARGETS[@]} image(s) built"
