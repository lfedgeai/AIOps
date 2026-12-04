#!/usr/bin/env bash
# demo/run_local.sh — run the FULL Agent Mesh as local processes from the repo
# .venv, then execute demo/scenario.sh against it.
#
# Usage:
#   bash demo/run_local.sh [--keep]
#     --keep  leave the stack running after the scenario (kill the printed pids
#             to stop it later; rerun scenario.sh at will)
#
# Prereqs: `make install` (repo .venv with common + all services installed).
# State goes to demo/data-local/<service>/ and logs to demo/logs/<service>.log.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$REPO_ROOT"

KEEP=0
while [ $# -gt 0 ]; do
  case "$1" in
    --keep) KEEP=1; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "run_local.sh: unknown argument: $1" >&2; exit 2 ;;
  esac
done

VENV_DIR="$REPO_ROOT/.venv"
# PYTHON override lets CI / testing point at another interpreter with the
# services installed; the repo venv is the default (created by `make install`).
PYTHON="${PYTHON:-$VENV_DIR/bin/python}"
[ -x "$PYTHON" ] || { echo "run_local.sh: python interpreter not found/executable: $PYTHON (run 'make install' first, or set PYTHON=...)" >&2; exit 1; }

DATA_DIR="$SCRIPT_DIR/data-local"
LOG_DIR="$SCRIPT_DIR/logs"
mkdir -p "$DATA_DIR" "$LOG_DIR"

if [ -t 1 ]; then
  say()  { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }
  note() { printf '\033[1;33m  -- %s\033[0m\n' "$*"; }
else
  say()  { printf '\n== %s ==\n' "$*"; }
  note() { printf '  -- %s\n' "$*"; }
fi
die() { echo "run_local.sh: ERROR: $*" >&2; exit 1; }

PIDS=()

cleanup() {
  if [ "$KEEP" -eq 1 ] && [ ${#PIDS[@]} -gt 0 ]; then
    note "--keep: stack still running (pids: ${PIDS[*]}), logs in $LOG_DIR"
    note "stop it later with: kill ${PIDS[*]}"
    return
  fi
  if [ ${#PIDS[@]} -gt 0 ]; then
    note "tearing down ${#PIDS[@]} process(es)"
    kill "${PIDS[@]}" 2>/dev/null || true
    wait "${PIDS[@]}" 2>/dev/null || true
  fi
}
trap cleanup EXIT

wait_health() { # wait_health <port> <name> [timeout-s]
  local port="$1" name="$2" timeout="${3:-90}" i=0
  until curl -fsS --max-time 3 "http://127.0.0.1:$port/healthz" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -ge "$timeout" ]; then
      echo "run_local.sh: $name did not become healthy on :$port within ${timeout}s" >&2
      echo "---- last 25 log lines ($LOG_DIR/$name.log) ----" >&2
      tail -n 25 "$LOG_DIR/$name.log" >&2 || true
      return 1
    fi
    sleep 1
  done
}

# Resolve a uvicorn import target ("<module>:app") for a service. The candidate
# list covers the plausible package layouts of the service directories; the
# first importable module exposing an ASGI `app` wins.
resolve_target() { # resolve_target <service> <candidate-modules...>
  local svc="$1"; shift
  local cand
  for cand in "$@"; do
    if "$PYTHON" -c "import importlib; m = importlib.import_module('$cand'); assert getattr(m, 'app', None)" \
      >/dev/null 2>&1; then
      echo "$cand:app"
      return 0
    fi
  done
  echo "run_local.sh: could not import an ASGI app for '$svc'." >&2
  echo "  tried modules: $* (is the service installed into the venv? run 'make install')" >&2
  echo "  debug with: $PYTHON -c 'import $1'" >&2
  return 1
}

# start_service <name> <port> <target> [VAR=VALUE ...]
start_service() {
  local name="$1" port="$2" target="$3"; shift 3
  local log="$LOG_DIR/$name.log"
  note "starting $name on :$port (log: demo/logs/$name.log)"
  env "$@" \
    PORT="$port" \
    SUPERBP_DATA_DIR="$DATA_DIR/$name" \
    SUPERBP_OTEL="${SUPERBP_OTEL:-0}" \
    PYTHONUNBUFFERED=1 \
    "$PYTHON" -m uvicorn "$target" --host 127.0.0.1 --port "$port" >"$log" 2>&1 &
  PIDS+=("$!")
  wait_health "$port" "$name" || exit 1
}

say "Agent Mesh local-process stack"
if command -v ss >/dev/null 2>&1; then
  BUSY=0
  for port in 8080 8082 8084 8090 8091 8092 8093 8094 8095 8096 8097 8099 \
              8100 8101 8102 8103 4000; do
    if ss -ltn "sport = :$port" 2>/dev/null | grep -q LISTEN; then
      echo "run_local.sh: port $port is already in use" >&2
      BUSY=1
    fi
  done
  if [ "$BUSY" -eq 1 ]; then
    echo "run_local.sh: stop the conflicting stack first (e.g. 'podman stop kind-control-plane')," >&2
    echo "              or use 'make demo-podman' / 'make demo-k8s'." >&2
    exit 1
  fi
fi
note "python : $PYTHON"
note "data   : demo/data-local/<service>/"
note "logs   : demo/logs/<service>.log"
note "otel   : SUPERBP_OTEL=${SUPERBP_OTEL:-0} (set 1 + start a collector to trace)"

# ------------------------------------------------------------- resolve modules
say "resolving service modules"
TARGET_MESH_REGISTRY="$(resolve_target mesh-registry \
  mesh_registry.app mesh_registry registry.app superbp_registry.app)" || exit 1
TARGET_MESH_BUS="$(resolve_target mesh-bus \
  mesh_bus.app mesh_bus bus.app superbp_bus.app)" || exit 1
TARGET_MESH_STATE="$(resolve_target mesh-state \
  mesh_state.app mesh_state state.app superbp_state.app)" || exit 1
TARGET_MESH_HITL="$(resolve_target mesh-hitl \
  mesh_hitl.app mesh_hitl hitl.app superbp_hitl.app)" || exit 1
TARGET_LOGISTICS_PARTICIPANTS_CORE_SYSTEMS="$(resolve_target logistics-participants-core-systems \
  logistics_participants_core_systems.app logistics_participants_core_systems superbp_logistics_participants_core_systems.app)" || exit 1
TARGET_MCP_TOOLS="$(resolve_target mcp-tools \
  mcp_tools.app mcp_tools superbp_mcp_tools.app)" || exit 1
TARGET_BROKER="$(resolve_target broker \
  trust_broker.app broker.app broker superbp_broker.app)" || exit 1
TARGET_AIRLOCK="$(resolve_target airlock \
  trust_airlock.app airlock.app airlock superbp_airlock.app)" || exit 1
TARGET_APPROVAL_BRIDGE="$(resolve_target approval-bridge \
  trust_approval_bridge.app approval_bridge.app approval_bridge \
  superbp_approval_bridge.app)" || exit 1
TARGET_STUB_LLM="$(resolve_target stub-llm stub_llm.app stub_llm)" || exit 1
TARGET_LOGISTICS_AGENT="$(resolve_target logistics-agents \
  logistics_agents.app logistics_agent.app logistics_agents \
  superbp_logistics_agent.app)" || exit 1

# ------------------------------------------------------------------ mesh plane
say "starting mesh control plane"
start_service mesh-registry 8100 "$TARGET_MESH_REGISTRY" ENROLLMENT_SECRET=demo-enroll
start_service mesh-bus 8101 "$TARGET_MESH_BUS" \
  ADMIN_TOKEN=mesh-admin \
  BUS_EGRESS_TOKEN=bus-egress-demo-token \
  BUS_REQUIRE_EGRESS=1 \
  BROKER_IDENTITY_URL=http://127.0.0.1:8080
start_service mesh-state 8102 "$TARGET_MESH_STATE"
start_service mesh-hitl 8103 "$TARGET_MESH_HITL"

# ---------------------------------------------------------------- trust plane
say "starting trust plane + logistics edge"
start_service logistics-participants-core-systems 8096 "$TARGET_LOGISTICS_PARTICIPANTS_CORE_SYSTEMS" \
  SUPERBP_SEED=1 CORE_SYSTEMS_TOKEN=demo-edge
start_service mcp-tools 8095 "$TARGET_MCP_TOOLS" \
  MCP_TOOLS_TOKEN=demo-mcp CORE_SYSTEMS_TOKEN=demo-edge \
  CORE_SYSTEMS_URL=http://127.0.0.1:8096
start_service broker 8080 "$TARGET_BROKER" \
  ADMIN_TOKEN=mesh-admin BRIDGE_TOKEN=demo-bridge MCP_TOOLS_TOKEN=demo-mcp \
  MESH_BUS_URL=http://127.0.0.1:8101 BUS_EGRESS_TOKEN=bus-egress-demo-token
start_service airlock 8082 "$TARGET_AIRLOCK" \
  AIRLOCK_TOKEN=airlock-demo-token \
  AIRLOCK_UPSTREAM_URL=http://127.0.0.1:8090 \
  MESH_REGISTRY_URL=http://127.0.0.1:8100 ENROLLMENT_SECRET=demo-enroll \
  TRUST_MAP=priya=human
start_service approval-bridge 8084 "$TARGET_APPROVAL_BRIDGE" BRIDGE_TOKEN=demo-bridge

# ------------------------------------------------------------- gateway (LLM)
say "starting the model gateway"
start_service stub-llm 8099 "$(resolve_target stub-llm stub_llm.app stub_llm)"
export SUPERBP_LLM_API_KEY="${SUPERBP_LLM_API_KEY:-sk-superbp-demo}"
if "$PYTHON" -c "import litellm" >/dev/null 2>&1; then
  PYTHON_BIN_DIR="$(cd "$(dirname "$PYTHON")" && pwd)"
  if [ -x "$PYTHON_BIN_DIR/litellm" ]; then LITELLM_CMD=("$PYTHON_BIN_DIR/litellm"); else LITELLM_CMD=("$PYTHON" -m litellm); fi
  note "starting litellm gateway on :4000 (log: demo/logs/litellm.log)"
  STUB_BASE=http://127.0.0.1:8099/v1 \
  LITELLM_MASTER_KEY="${LITELLM_MASTER_KEY:-sk-superbp-demo}" \
    "${LITELLM_CMD[@]}" --config "$REPO_ROOT/platform/gateway/litellm/litellm-config.yaml" \
    --port 4000 --host 127.0.0.1 >"$LOG_DIR/litellm.log" 2>&1 &
  PIDS+=("$!")
  i=0
  until curl -fsS --max-time 3 http://127.0.0.1:4000/health/liveliness >/dev/null 2>&1; do
    i=$((i + 1)); [ "$i" -lt 60 ] || { echo "litellm did not start (see demo/logs/litellm.log)" >&2; exit 1; }
    sleep 1
  done
else
  note "litellm is not installed in the venv — skipping the gateway."
  note "agents fall back to deterministic narration (superbp_common.llm fallback)."
fi

# ---------------------------------------------------------------- agent plane
say "starting six independent agents (buyer + 3 vendors + 2 carriers)"
AGENT_ENV=(
  ENROLLMENT_SECRET=demo-enroll
  INTERNAL_API_TOKEN=demo-internal
  AIRLOCK_REQUIRE_SIGNATURE=1
  SUPERBP_LLM_URL=http://127.0.0.1:4000
  SUPERBP_LLM_MODEL=stub-1
)
start_service buyer-agent 8090 "$TARGET_LOGISTICS_AGENT" \
  "${AGENT_ENV[@]}" AGENT_ROLE=buyer AGENT_NAME=buyer-agent \
  AGENT_PROFILE=BUYER-1 AGENT_ORG=buyer-org
start_service vendor-apac 8091 "$TARGET_LOGISTICS_AGENT" \
  "${AGENT_ENV[@]}" AGENT_ROLE=vendor AGENT_NAME=vendor-apac \
  AGENT_PROFILE=VENDOR-APAC AGENT_ORG=vendor-apac-org
start_service carrier-sea 8092 "$TARGET_LOGISTICS_AGENT" \
  "${AGENT_ENV[@]}" AGENT_ROLE=carrier AGENT_NAME=carrier-sea \
  AGENT_PROFILE=CARRIER-SEA AGENT_ORG=carrier-sea-org
start_service vendor-eu 8093 "$TARGET_LOGISTICS_AGENT" \
  "${AGENT_ENV[@]}" AGENT_ROLE=vendor AGENT_NAME=vendor-eu \
  AGENT_PROFILE=VENDOR-EU AGENT_ORG=vendor-eu-org
start_service vendor-us 8097 "$TARGET_LOGISTICS_AGENT" \
  "${AGENT_ENV[@]}" AGENT_ROLE=vendor AGENT_NAME=vendor-us \
  AGENT_PROFILE=VENDOR-US AGENT_ORG=vendor-us-org
start_service carrier-alt 8094 "$TARGET_LOGISTICS_AGENT" \
  "${AGENT_ENV[@]}" AGENT_ROLE=carrier AGENT_NAME=carrier-alt \
  AGENT_PROFILE=CARRIER-ALT AGENT_ORG=carrier-alt-org

say "stack up — running the scenario"
STATUS=0
bash "$SCRIPT_DIR/scenario.sh" || STATUS=$?
say "scenario finished with exit code $STATUS"
exit "$STATUS"
