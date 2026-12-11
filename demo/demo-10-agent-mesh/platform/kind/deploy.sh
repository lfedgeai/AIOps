#!/usr/bin/env bash
# Deploy the Agent Mesh onto the kind cluster "superbp" (podman provider).
#
#   (a) build ALL service images with podman        (demo/build_images.sh)
#   (b) load each image into kind                    (podman save + kind load
#       image-archive — see the note at load_image() for why not docker-image)
#   (c) kubectl apply -f platform/manifests/        (namespace superblueprint)
#   (d) kubectl rollout status for every deployment (fail fast on timeout)
#   (e) print a summary and the entry URLs
#
# Usage:
#   bash platform/kind/deploy.sh [--only-manifests] [--skip-observability]
#     --only-manifests      skip image build + load (images already in the cluster)
#     --skip-observability  do not apply platform/manifests/60-observability.yaml
#                           (for offline clusters without the collector image)
#
# Prereqs: cluster exists (bash platform/kind/up.sh), kubectl in PATH.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
KIND="$SCRIPT_DIR/bin/kind"
CLUSTER_NAME="superbp"
NAMESPACE="superblueprint"
MANIFESTS_DIR="$SCRIPT_DIR/../manifests"
IMAGE_TAG="${SUPERBP_IMAGE_TAG:-0.2.0}"
REGISTRY_PREFIX="${SUPERBP_IMAGE_PREFIX:-localhost/superbp}"
ROLLOUT_TIMEOUT="${ROLLOUT_TIMEOUT:-240s}"
# Pinned third-party image used by the observability manifest.
OTEL_IMAGE="docker.io/otel/opentelemetry-collector-contrib:0.111.0"

# Deployments in rollout-check order (dependencies start first): shared plane,
# the buyer org's approval plane, then per-org edge -> mcp -> broker -> airlock
# -> agent, then the gateway.
DEPLOYMENTS=(
  mesh-registry mesh-bus mesh-state
  hitl-buyer approval-bridge
  core-buyer mcp-buyer broker-buyer airlock-buyer buyer-agent
  core-vendor-eu mcp-vendor-eu broker-vendor-eu airlock-vendor-eu vendor-eu
  core-vendor-apac mcp-vendor-apac broker-vendor-apac airlock-vendor-apac vendor-apac
  core-vendor-us mcp-vendor-us broker-vendor-us airlock-vendor-us vendor-us
  core-carrier-alt mcp-carrier-alt broker-carrier-alt airlock-carrier-alt carrier-alt
  core-carrier-sea mcp-carrier-sea broker-carrier-sea airlock-carrier-sea carrier-sea
  stub-llm litellm
  otel-collector
)

export KIND_EXPERIMENTAL_PROVIDER=podman

log() { echo "[deploy] $*"; }
die() { echo "[deploy] ERROR: $*" >&2; exit 1; }

# Load an image into the kind node. Uses `podman save` + `kind load
# image-archive` because `kind load docker-image` fails with "image not present
# locally" for podman stores on current kind releases (v0.33/v0.34-alpha), even
# for images `podman image inspect` resolves. The archive path is
# provider-agnostic and produces the same result.
LOAD_TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$LOAD_TMP_DIR"' EXIT
load_image() { # load_image <image>
  local img="$1"
  local tar="$LOAD_TMP_DIR/$(echo "$img" | tr '/:' '__').tar"
  podman save -o "$tar" "$img" >/dev/null 2>&1 || die "podman save failed for $img"
  "$KIND" load image-archive "$tar" --name "$CLUSTER_NAME" >/dev/null \
    || die "kind load failed for $img (was it built?)"
  rm -f "$tar"
  log "loaded $img into kind"
}

ONLY_MANIFESTS=0
SKIP_OBSERVABILITY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --only-manifests) ONLY_MANIFESTS=1; shift ;;
    --skip-observability) SKIP_OBSERVABILITY=1; shift ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) die "unknown argument: $1 (use --only-manifests / --skip-observability)" ;;
  esac
done

command -v kubectl >/dev/null 2>&1 || die "kubectl not found in PATH"
if [ ! -x "$KIND" ]; then
  command -v kind >/dev/null 2>&1 || die "kind not found (expected at $KIND or in PATH; run platform/kind/up.sh)"
  KIND="kind"
fi

"$KIND" get clusters 2>/dev/null | grep -qx "$CLUSTER_NAME" \
  || die "kind cluster '$CLUSTER_NAME' not found — run: bash platform/kind/up.sh"

kubectl config use-context "kind-$CLUSTER_NAME" >/dev/null \
  || die "could not switch kubectl to context kind-$CLUSTER_NAME"

# ------------------------------------------------------------ (a)+(b) images
if [ "$ONLY_MANIFESTS" -eq 0 ]; then
  log "(a) building service images (demo/build_images.sh)"
  bash "$REPO_ROOT/demo/build_images.sh"

  log "(b) loading images into kind"
  IMAGES=(
    mesh-registry mesh-bus mesh-state mesh-hitl
    broker airlock approval-bridge
    mcp-tools logistics-participants-core-systems logistics-agent
    stub-llm litellm
  )
  for name in "${IMAGES[@]}"; do
    load_image "$REGISTRY_PREFIX/$name:$IMAGE_TAG"
  done

  if [ "$SKIP_OBSERVABILITY" -eq 0 ]; then
    # Third-party collector image: pull once and load into the cluster. If the
    # host is offline, rerun with --skip-observability or pre-load manually.
    if ! podman image exists "$OTEL_IMAGE"; then
      log "pulling $OTEL_IMAGE (one-time; needed by 60-observability.yaml)"
      podman pull "$OTEL_IMAGE" \
        || die "could not pull $OTEL_IMAGE (offline?). Options: pre-load it with
             'KIND_EXPERIMENTAL_PROVIDER=podman $KIND load image-archive <tar> --name $CLUSTER_NAME',
             or rerun with --skip-observability"
    fi
    load_image "$OTEL_IMAGE"
  fi
else
  log "(a+b) skipped (--only-manifests)"
fi

# ------------------------------------------------------------- (c) manifests
log "(c) applying manifests from $MANIFESTS_DIR (namespace $NAMESPACE)"
if [ "$SKIP_OBSERVABILITY" -eq 1 ]; then
  for f in "$MANIFESTS_DIR"/*.yaml; do
    case "$(basename "$f")" in
      60-observability.yaml) log "skipping $(basename "$f") (--skip-observability)"; continue ;;
    esac
    kubectl apply -f "$f" || die "kubectl apply failed for $f"
  done
  # observability is not part of the rollout check when skipped
  NEW_DEPLOYMENTS=()
  for d in "${DEPLOYMENTS[@]}"; do
    [ "$d" == "otel-collector" ] && continue
    NEW_DEPLOYMENTS+=("$d")
  done
  DEPLOYMENTS=("${NEW_DEPLOYMENTS[@]}")
else
  for f in "$MANIFESTS_DIR"/*.yaml; do
    kubectl apply -f "$f" || die "kubectl apply failed for $f"
  done
fi

# -------------------------------------------------------------- (d) rollout
log "(d) waiting for rollouts (timeout $ROLLOUT_TIMEOUT each)"
for d in "${DEPLOYMENTS[@]}"; do
  log "rollout status deploy/$d"
  kubectl -n "$NAMESPACE" rollout status "deploy/$d" --timeout="$ROLLOUT_TIMEOUT" \
    || die "deployment $d did not become ready — inspect with:
         kubectl -n $NAMESPACE describe deploy/$d
         kubectl -n $NAMESPACE get pods -l app.kubernetes.io/name=$d"
done

# --------------------------------------------------------------- (e) summary
log "all ${#DEPLOYMENTS[@]} deployments ready in namespace '$NAMESPACE'"
cat <<'SUMMARY'

============================================================
 Agent Mesh deployed on kind (namespace: superblueprint)
============================================================
 Entry URLs (NodePorts):
   airlock            http://127.0.0.1:8082   (POST /chat)
   hitl-buyer          http://127.0.0.1:8103   (approval board, GET /)
 Internal services (ClusterIP; use kubectl port-forward or demo/run_demo.sh):
   broker-buyer 8080, buyer-agent 8090, core-buyer 8111, registry 8100

 Next:
   bash demo/run_demo.sh --mode k8s     # run the end-to-end scenario
   kubectl -n superblueprint get pods   # inspect the stack
   kubectl -n superblueprint logs deploy/otel-collector  # telemetry
============================================================
SUMMARY
