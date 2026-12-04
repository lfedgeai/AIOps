#!/usr/bin/env bash
# Run the LiteLLM model-routing proxy (port 4000) in front of the offline stub model.
#
# Usage:
#   bash platform/gateway/litellm/run.sh [--port PORT] [--host HOST] [--config PATH]
#
# Environment:
#   STUB_BASE         stub-llm OpenAI base URL (default http://127.0.0.1:8099/v1);
#                     only used with the templated litellm-config.yaml
#   LITELLM_MASTER_KEY gateway bearer key (demo default "sk-superbp-demo"; agents
#                     must be given the same value via SUPERBP_LLM_API_KEY)
#   LITELLM_CONFIG    explicit config path (overrides --config and the default)
#   PYTHON            python interpreter to use (default: repo .venv, then python3)
#
# The pip path is preferred over `podman run ghcr.io/berriai/litellm` for offline
# reproducibility. If the gateway is absent entirely, agents fall back to
# deterministic output (superbp_common.llm.LLMClient.chat_with_fallback), so this
# component is strictly optional for the demo.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"

PORT="${LITELLM_PORT:-4000}"
HOST="${LITELLM_HOST:-0.0.0.0}"
CONFIG="${LITELLM_CONFIG:-}"

while [ $# -gt 0 ]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --host) HOST="$2"; shift 2 ;;
    --config) CONFIG="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,15p' "$0"; exit 0 ;;
    *)
      echo "run.sh: unknown argument: $1 (use --port/--host/--config)" >&2; exit 2 ;;
  esac
done

# Python interpreter: repo venv if present, else python3 from PATH.
if [ -z "${PYTHON:-}" ]; then
  if [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON="$REPO_ROOT/.venv/bin/python"
  else
    PYTHON="python3"
  fi
fi

# LiteLLM CLI entry point (venv-local if present).
if [ -x "$REPO_ROOT/.venv/bin/litellm" ]; then
  LITELLM_BIN="$REPO_ROOT/.venv/bin/litellm"
else
  LITELLM_BIN="$PYTHON -m litellm"
fi

# Install litellm if missing (pinned to the 1.x line; see README.md for pinning).
if ! "$PYTHON" -c "import litellm" >/dev/null 2>&1; then
  echo "run.sh: litellm not importable with $PYTHON — installing 'litellm[proxy]==1.*'"
  "$PYTHON" -m pip install 'litellm[proxy]==1.*'
fi

# Config selection: explicit path > templated config with STUB_BASE default.
if [ -z "$CONFIG" ]; then
  CONFIG="$SCRIPT_DIR/litellm-config.yaml"
  export STUB_BASE="${STUB_BASE:-http://127.0.0.1:8099/v1}"
fi
if [ ! -f "$CONFIG" ]; then
  echo "run.sh: config not found: $CONFIG" >&2
  exit 1
fi

# LiteLLM >= 1.10x refuses to start without a master key. Default the demo key;
# agents get the same value via SUPERBP_LLM_API_KEY.
export LITELLM_MASTER_KEY="${LITELLM_MASTER_KEY:-sk-superbp-demo}"

echo "run.sh: starting LiteLLM proxy on ${HOST}:${PORT} (config: $CONFIG, STUB_BASE=${STUB_BASE:-n/a})"
exec $LITELLM_BIN --config "$CONFIG" --port "$PORT" --host "$HOST"
