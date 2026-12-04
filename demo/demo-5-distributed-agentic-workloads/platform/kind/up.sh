#!/usr/bin/env bash
# Create the kind cluster "superbp" on the podman provider (idempotent).
#
# Installs kind to platform/kind/bin/kind if missing (curl from
# https://kind.sigs.k8s.io/dl/latest — arch detected), then creates the cluster
# from platform/kind/kind.yaml and waits for readiness.
#
# Requires: podman, kubectl (kubectl only for the readiness wait and context
# note; install it separately, e.g. from https://kubernetes.io/docs/tasks/tools/).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
KIND_BIN_DIR="$SCRIPT_DIR/bin"
KIND="$KIND_BIN_DIR/kind"
CLUSTER_NAME="superbp"
export KIND_EXPERIMENTAL_PROVIDER=podman

log() { echo "[kind-up] $*"; }
die() { echo "[kind-up] ERROR: $*" >&2; exit 1; }

command -v podman >/dev/null 2>&1 || die "podman not found in PATH (container runtime must be podman)"

# ---------------------------------------------------------------- install kind
if [ ! -x "$KIND" ]; then
  mkdir -p "$KIND_BIN_DIR"
  case "$(uname -m)" in
    x86_64) KIND_ARCH="amd64" ;;
    aarch64|arm64) KIND_ARCH="arm64" ;;
    *) die "unsupported architecture for kind download: $(uname -m)" ;;
  esac
  OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
  # Pinned to the latest STABLE release (the /dl/latest/ endpoint currently
  # serves an alpha); override with KIND_VERSION=vX.Y.Z.
  KIND_VERSION="${KIND_VERSION:-v0.33.0}"
  log "downloading kind ${KIND_VERSION} (${OS}-${KIND_ARCH}) to $KIND"
  curl -fsSL "https://kind.sigs.k8s.io/dl/${KIND_VERSION}/kind-${OS}-${KIND_ARCH}" -o "$KIND" \
    || die "kind download failed (network required once; or place a kind binary at $KIND)"
  chmod +x "$KIND"
fi

# ---------------------------------------------------------------- idempotency
if "$KIND" get clusters 2>/dev/null | grep -qx "$CLUSTER_NAME"; then
  log "cluster '$CLUSTER_NAME' already exists — nothing to do"
else
  log "creating kind cluster '$CLUSTER_NAME' (podman provider)"
  "$KIND" create cluster --name "$CLUSTER_NAME" --config "$SCRIPT_DIR/kind.yaml" \
    || die "kind create cluster failed"
fi

# ---------------------------------------------------------------- readiness
if command -v kubectl >/dev/null 2>&1; then
  log "waiting for nodes to be Ready (kubectl context: kind-$CLUSTER_NAME)"
  kubectl config use-context "kind-$CLUSTER_NAME" >/dev/null \
    || die "could not switch kubectl to context kind-$CLUSTER_NAME"
  kubectl wait --for=condition=Ready nodes --all --timeout=300s \
    || die "nodes did not become Ready within 300s"
  log "cluster ready. kubectl context: kind-$CLUSTER_NAME"
  log "next: bash platform/kind/deploy.sh   (build + load images + apply manifests)"
else
  log "kubectl not found in PATH — kind has already waited for node readiness,"
  log "but install kubectl to deploy manifests (platform/kind/deploy.sh needs it)."
fi
