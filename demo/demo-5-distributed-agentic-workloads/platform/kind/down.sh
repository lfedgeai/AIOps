#!/usr/bin/env bash
# Delete the kind cluster "superbp" (podman provider). Errors are ignored so the
# script is always safe to run (also usable as a cleanup step).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KIND="$SCRIPT_DIR/bin/kind"
CLUSTER_NAME="superbp"

export KIND_EXPERIMENTAL_PROVIDER=podman

if [ ! -x "$KIND" ]; then
  if command -v kind >/dev/null 2>&1; then
    KIND="kind"
  else
    echo "[kind-down] kind binary not found — nothing to delete"
    exit 0
  fi
fi

echo "[kind-down] deleting kind cluster '$CLUSTER_NAME' (errors ignored)"
"$KIND" delete cluster --name "$CLUSTER_NAME" || true
exit 0
