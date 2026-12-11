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

say "Agent Mesh local-process stack (federated topology)"
if command -v ss >/dev/null 2>&1; then
  BUSY=0
  for port in 8080 8082 8084 8090 8091 8092 8093 8094 8097 8099 \
              8100 8101 8102 8103 4000 8110 8111 8120 8121 8122 8123 \
              8130 8131 8132 8133 8140 8141 8142 8143 8150 8151 8152 8153 \
              8160 8161 8162 8163; do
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
note "note   : local processes share localhost — the podman mode enforces the"
note "        agent sandbox (airlock+broker only) at L3; here it is enforced"
note "        by the agents having no credentials for anything else."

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
say "starting the shared mesh plane"
start_service mesh-registry 8100 "$TARGET_MESH_REGISTRY" ENROLLMENT_SECRET=demo-enroll
start_service mesh-bus 8101 "$TARGET_MESH_BUS" \
  ADMIN_TOKEN=mesh-admin \
  BUS_EGRESS_TOKEN=bus-egress-demo-token \
  BUS_REQUIRE_EGRESS=1
start_service mesh-state 8102 "$TARGET_MESH_STATE"
start_service hitl-buyer 8103 "$TARGET_MESH_HITL"
start_service approval-bridge 8084 "$TARGET_APPROVAL_BRIDGE" \
  BRIDGE_TOKEN=demo-bridge BROKER_URL=http://127.0.0.1:8080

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

# ------------------------------------------------- per-org trust + tools plane
# org|short|toolset|agent-name|profile|agent-port|airlock|broker|mcp|edge
ORGS=(
  "buyer-org|buyer|buyer|buyer-agent|BUYER-1|8090|8082|8080|8110|8111"
  "vendor-eu-org|vendor-eu|vendor|vendor-eu|VENDOR-EU|8093|8120|8121|8122|8123"
  "vendor-apac-org|vendor-apac|vendor|vendor-apac|VENDOR-APAC|8091|8130|8131|8132|8133"
  "vendor-us-org|vendor-us|vendor|vendor-us|VENDOR-US|8097|8140|8141|8142|8143"
  "carrier-alt-org|carrier-alt|carrier|carrier-alt|CARRIER-ALT|8094|8150|8151|8152|8153"
  "carrier-sea-org|carrier-sea|carrier|carrier-sea|CARRIER-SEA|8092|8160|8161|8162|8163"
)
org_field() { echo "$1" | cut -d'|' -f"$(($2 + 1))"; }
CONTROL_PEERS=""
for row in "${ORGS[@]}"; do
  entry="$(org_field "$row" 0)=http://127.0.0.1:$(org_field "$row" 6)"
  if [ -z "$CONTROL_PEERS" ]; then CONTROL_PEERS="$entry"; else CONTROL_PEERS="$CONTROL_PEERS,$entry"; fi
done

say "starting per-org edge → mcp-tools → broker → airlock (6 organisations)"
for row in "${ORGS[@]}"; do
  org="$(org_field "$row" 0)"; short="$(org_field "$row" 1)"; toolset="$(org_field "$row" 2)"
  agent_name="$(org_field "$row" 3)"; agent_port="$(org_field "$row" 5)"
  airlock_port="$(org_field "$row" 6)"; broker_port="$(org_field "$row" 7)"
  mcp_port="$(org_field "$row" 8)"; edge_port="$(org_field "$row" 9)"

  start_service "core-$short" "$edge_port" "$TARGET_LOGISTICS_PARTICIPANTS_CORE_SYSTEMS" \
    SUPERBP_SEED=1 EDGE_ORG="$org" CORE_SYSTEMS_TOKEN="demo-edge-$short"
  start_service "mcp-$short" "$mcp_port" "$TARGET_MCP_TOOLS" \
    MCP_TOOLSET="$toolset" MCP_TOOLS_TOKEN="demo-mcp-$short" \
    CORE_SYSTEMS_TOKEN="demo-edge-$short" \
    LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL="http://127.0.0.1:$edge_port"
  start_service "broker-$short" "$broker_port" "$TARGET_BROKER" \
    BROKER_ORG="$org" AGENT_NAME="broker-$short" BROKER_TOOLSET="$toolset" \
    ADMIN_TOKEN="admin-$short" BRIDGE_TOKEN=demo-bridge \
    MCP_TOOLS_URL="http://127.0.0.1:$mcp_port" MCP_TOOLS_TOKEN="demo-mcp-$short" \
    AIRLOCK_URL="http://127.0.0.1:$airlock_port" AIRLOCK_CONTROL_TOKEN="demo-control-$short" \
    MESH_REGISTRY_URL=http://127.0.0.1:8100 ENROLLMENT_SECRET=demo-enroll \
    MESH_BUS_URL=http://127.0.0.1:8101 BUS_EGRESS_TOKEN=bus-egress-demo-token \
    SUPERBP_LLM_URL=http://127.0.0.1:4000 SUPERBP_LLM_API_KEY="${SUPERBP_LLM_API_KEY}"
  airlock_token="airlock-$short-token"
  airlock_env=(
    AIRLOCK_ORG="$org" AGENT_NAME="airlock-$short"
    AIRLOCK_TOKEN="$airlock_token"
    AIRLOCK_BROKER_URL="http://127.0.0.1:$broker_port"
    AIRLOCK_CONTROL_TOKEN="demo-control-$short"
    AIRLOCK_CONTROL_PEERS="$CONTROL_PEERS"
    ENROLLMENT_SECRET=demo-enroll
    TRUST_MAP=
  )
  if [ "$short" = "buyer" ]; then
    airlock_env+=(AIRLOCK_UPSTREAM_URL="http://127.0.0.1:8090" TRUST_MAP=priya=human AIRLOCK_TOKEN=airlock-demo-token)
  fi
  start_service "airlock-$short" "$airlock_port" "$TARGET_AIRLOCK" "${airlock_env[@]}"
done

# ---------------------------------------------------------------- agent plane
say "starting the six agents (each pointing at its OWN org's broker)"
for row in "${ORGS[@]}"; do
  org="$(org_field "$row" 0)"; short="$(org_field "$row" 1)"; role="$(org_field "$row" 2)"
  agent_name="$(org_field "$row" 3)"; profile="$(org_field "$row" 4)"
  agent_port="$(org_field "$row" 5)"; broker_port="$(org_field "$row" 7)"
  agent_env=(
    ENROLLMENT_SECRET=demo-enroll
    BROKER_URL="http://127.0.0.1:$broker_port"
    SUPERBP_LLM_URL="http://127.0.0.1:$broker_port/v1/relay/llm"
    SUPERBP_LLM_MODEL=stub-1
    AGENT_ROLE="$role" AGENT_NAME="$agent_name"
    AGENT_PROFILE="$profile" AGENT_ORG="$org"
  )
  if [ "$short" = "buyer" ]; then
    agent_env+=(INTERNAL_API_TOKEN=demo-internal AIRLOCK_REQUIRE_SIGNATURE=1)
  fi
  # the buyer waits up to ten minutes for the human decision
  agent_env+=(APPROVAL_TIMEOUT_SECONDS=600)
  start_service "$agent_name" "$agent_port" "$TARGET_LOGISTICS_AGENT" "${agent_env[@]}"
done

say "stack up — running the scenario"
STATUS=0
bash "$SCRIPT_DIR/scenario.sh" || STATUS=$?
say "scenario finished with exit code $STATUS"
exit "$STATUS"
