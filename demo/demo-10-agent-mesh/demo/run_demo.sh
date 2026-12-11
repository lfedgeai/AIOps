#!/usr/bin/env bash
# demo/run_demo.sh — run the end-to-end Agent Mesh demo in one of three modes.
#
# Usage:
#   bash demo/run_demo.sh --mode local|podman|k8s [--keep] [--skip-build] [--fresh]
#
#   --mode local   full stack as local processes from the repo .venv
#                  (delegates to demo/run_local.sh; requires `make install`)
#   --mode podman  full stack as podman containers on a private network
#                  (default) — builds images first unless --skip-build
#   --mode k8s     against an existing kind cluster (make kind-up && make
#                  kind-deploy must have run); the kind extraPortMappings
#                  expose the entry services on the same localhost ports
#
#   --keep         leave the stack running after the scenario (podman mode:
#                  containers + volumes stay; local mode: processes stay)
#   --skip-build   (podman) use already-built images, skip demo/build_images.sh
#   --fresh        (podman) FAILSAFE START: remove any previous demo containers,
#                  volumes, and networks first, whatever state they are in —
#                  a stack left running (--replace already handles that),
#                  stopped leftovers, or mesh tokens expired after ~24 h.
#                  Images and Jaeger/otel-collector are never touched.
#   --traces       (podman) enable telemetry: ensure Jaeger + the OTel collector
#                  are running (started if stopped, never wiped by --fresh) and
#                  multi-home the collector onto every org network, then run the
#                  stack with SUPERBP_OTEL=1. Jaeger UI: http://localhost:16686.
#
# In every mode the scenario uses the SAME entry URLs (buyer airlock :8082,
# hitl :8103, buyer broker :8080, buyer-org edge :8111, registry :8100,
# buyer :8090; the vendor-apac edge :8133 backs the injection proof).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODE="podman"
KEEP=0
SKIP_BUILD=0
FRESH=0
TRACES=0
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    --fresh) FRESH=1; shift ;;
    --traces) TRACES=1; shift ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) echo "run_demo.sh: unknown argument: $1" >&2; exit 2 ;;
  esac
done
case "$MODE" in
  local|podman|k8s) ;;
  *) echo "run_demo.sh: invalid --mode '$MODE' (local|podman|k8s)" >&2; exit 2 ;;
esac

if [ -t 1 ]; then
  say()  { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }
  note() { printf '\033[1;33m  -- %s\033[0m\n' "$*"; }
else
  say()  { printf '\n== %s ==\n' "$*"; }
  note() { printf '  -- %s\n' "$*"; }
fi

# ------------------------------------------------------------------- helpers
wait_url() { # wait_url <url> <name> <timeout-s>
  local url="$1" name="$2" timeout="$3" i=0
  until curl -fsS --max-time 3 "$url" >/dev/null 2>&1; do
    i=$((i + 1))
    if [ "$i" -ge "$timeout" ]; then
      echo "run_demo.sh: $name not reachable at $url after ${timeout}s" >&2
      return 1
    fi
    sleep 1
  done
}

# ============================================================== mode: local
if [ "$MODE" = "local" ]; then
  if [ "$KEEP" -eq 1 ]; then
    exec bash "$SCRIPT_DIR/run_local.sh" --keep
  fi
  exec bash "$SCRIPT_DIR/run_local.sh"
fi

# ============================================================ mode: podman
if [ "$MODE" = "podman" ]; then
  command -v podman >/dev/null 2>&1 || { echo "run_demo.sh: podman not found" >&2; exit 1; }
  IMAGE_TAG="${SUPERBP_IMAGE_TAG:-0.2.0}"
  PREFIX="${SUPERBP_IMAGE_PREFIX:-localhost/superbp}"

  # ------------------------------------------------------------ topology
  # One airlock + broker + mcp-tools + edge per organisation (federated
  # reference implementation). Networks:
  #   superbp-org-<short>    per-org: airlock, broker, mcp, core, agent
  #                          + every shared service (multi-homed)
  #   superbp-control        all six airlocks (cross-org control relay only)
  #   superbp-sandbox-<short>  agent + its OWN airlock + broker (OpenShell-style
  #                          sandbox: the agent can reach nothing else)
  # org|short|toolset|agent-name|profile|agent-port|airlock|broker|mcp|edge
  ORGS=(
    "buyer-org|buyer|buyer|buyer-agent|BUYER-1|8090|8082|8080|8110|8111"
    "vendor-eu-org|vendor-eu|vendor|vendor-eu|VENDOR-EU|8093|8120|8121|8122|8123"
    "vendor-apac-org|vendor-apac|vendor|vendor-apac|VENDOR-APAC|8091|8130|8131|8132|8133"
    "vendor-us-org|vendor-us|vendor|vendor-us|VENDOR-US|8097|8140|8141|8142|8143"
    "carrier-alt-org|carrier-alt|carrier|carrier-alt|CARRIER-ALT|8094|8150|8151|8152|8153"
    "carrier-sea-org|carrier-sea|carrier|carrier-sea|CARRIER-SEA|8092|8160|8161|8162|8163"
  )
  org_field() { # org_field <row> <index>
    local row="$1" idx="$2"
    echo "$row" | cut -d'|' -f"$((idx + 1))"
  }
  NETS=()
  for row in "${ORGS[@]}"; do
    NETS+=("superbp-org-$(org_field "$row" 1)" "superbp-sandbox-$(org_field "$row" 1)")
  done
  NETS+=(superbp-control)

  say "podman mode — federated Agent Mesh (${#ORGS[@]} orgs, ${#NETS[@]} networks)"
  if [ "$SKIP_BUILD" -eq 0 ]; then
    bash "$SCRIPT_DIR/build_images.sh"
  else
    note "--skip-build: using existing images ($PREFIX/*:$IMAGE_TAG)"
  fi

  # --fresh: failsafe start from ANY prior state. Removes previous demo
  # containers (running or stopped), state volumes, and org/sandbox/control
  # networks — so stale identities and expired mesh tokens (~24 h TTL) can
  # never leak into this run. Never touches images, Jaeger, or the collector.
  if [ "$FRESH" -eq 1 ]; then
    say "--fresh: wiping previous demo state (containers, volumes, networks)"
    OLD_CTRS="$(podman ps -a --format '{{.Names}}' 2>/dev/null \
      | grep -E '^(mesh-|broker-|airlock-|mcp-|core-|hitl-|approval-|stub-|litellm|buyer-|vendor-|carrier-)' || true)"
    if [ -n "$OLD_CTRS" ]; then
      note "removing containers: $(echo "$OLD_CTRS" | tr '\n' ' ')"
      # shellcheck disable=SC2086
      podman rm -f $OLD_CTRS >/dev/null 2>&1 || true
    fi
    OLD_VOLS="$(podman volume ls -q --filter name=superbp-data- 2>/dev/null || true)"
    if [ -n "$OLD_VOLS" ]; then
      note "removing volumes (fresh identities on this start)"
      # shellcheck disable=SC2086
      podman volume rm -f $OLD_VOLS >/dev/null 2>&1 || true
    fi
    for n in $(podman network ls --format '{{.Name}}' 2>/dev/null \
      | grep -E '^superbp-(org|sandbox|control)-' || true); do
      note "removing network: $n"
      podman network rm -f "$n" >/dev/null 2>&1 || true
    done
  fi

  for net in "${NETS[@]}"; do
    podman network exists "$net" 2>/dev/null || podman network create "$net" >/dev/null
  done

  CTR_LIST=()
  VOL_LIST=()
  cleanup() {
    if [ "$KEEP" -eq 1 ] && [ ${#CTR_LIST[@]} -gt 0 ]; then
      note "--keep: containers left running: ${CTR_LIST[*]}"
      note "tear down later with: podman rm -f ${CTR_LIST[*]}"
      note "(volumes stay too: ${VOL_LIST[*]:-none}; networks stay)"
      return
    fi
    if [ ${#CTR_LIST[@]} -gt 0 ]; then
      note "removing containers: ${CTR_LIST[*]}"
      podman rm -f "${CTR_LIST[@]}" >/dev/null 2>&1 || true
    fi
    if [ ${#VOL_LIST[@]} -gt 0 ]; then
      note "removing volumes (clean slate for the next run): ${VOL_LIST[*]}"
      podman volume rm "${VOL_LIST[@]}" >/dev/null 2>&1 || true
    fi
    note "removing networks: ${NETS[*]}"
    podman network rm -f "${NETS[@]}" >/dev/null 2>&1 || true
  }
  trap cleanup EXIT

  # wait_ctr <name> <port> [path] — health check INSIDE the container (most
  # services are not published to the host in this mode).
  wait_ctr() {
    local name="$1" port="$2" path="${3:-/healthz}" timeout="${4:-90}" i=0
    while :; do
      if podman exec "$name" python3 -c "
import sys, urllib.request
try:
    sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:$port$path', timeout=3).status == 200 else 1)
except Exception:
    sys.exit(1)" >/dev/null 2>&1; then return 0; fi
      if [ "$(podman inspect -f '{{.State.Running}}' "$name" 2>/dev/null || echo false)" != "true" ]; then
        echo "run_demo.sh: container $name exited — logs:" >&2
        podman logs --tail 30 "$name" >&2 || true
        return 1
      fi
      i=$((i + 1))
      if [ "$i" -ge "$timeout" ]; then
        echo "run_demo.sh: $name not healthy on :$port$path after ${timeout}s — logs:" >&2
        podman logs --tail 30 "$name" >&2 || true
        return 1
      fi
      sleep 1
    done
  }

  # prun <name> [podman-run-args...] — starts on the given network(s); the
  # caller passes repeated --network flags (multi-homed shared services).
  # --replace: a leftover container with the same name (stopped or running,
  # e.g. from an interrupted run or a stopped --keep stack) is removed first,
  # so re-running the script always brings up a fresh stack.
  prun() {
    local name="$1"; shift
    note "starting $name"
    podman run -d --replace --name "$name" "$@" >/dev/null \
      || { echo "run_demo.sh: failed to start $name (image built? try without --skip-build)" >&2; exit 1; }
    CTR_LIST+=("$name")
  }
  # pvol <volume> — track a named volume for teardown. Every service image sets
  # SUPERBP_DATA_DIR=/data (some do not pre-create the directory), so ALL mesh/
  # trust/agent containers get a named volume; ":U" chowns it to the container
  # user (uid 10001) — required for rootless podman.
  pvol() { podman volume create "$1" >/dev/null 2>&1 || true; VOL_LIST+=("$1"); }

  # --traces: ensure Jaeger + the OTel collector are up (they survive --fresh
  # by design — started here if stopped) and multi-home the collector onto
  # every org network so all services can export to it.
  if [ "$TRACES" -eq 1 ]; then
    say "--traces: enabling observability (Jaeger UI at http://localhost:16686)"
    podman network exists superbp-observability 2>/dev/null \
      || podman network create superbp-observability >/dev/null
    if ! podman inspect jaeger >/dev/null 2>&1; then
      note "starting Jaeger"
      podman run -d --name jaeger --network superbp-observability -p 16686:16686 \
        -e COLLECTOR_OTLP_ENABLED=true docker.io/jaegertracing/all-in-one:1.62.0 >/dev/null
    elif [ "$(podman inspect -f '{{.State.Running}}' jaeger 2>/dev/null)" != "true" ]; then
      note "Jaeger exists but is stopped — starting it"
      podman start jaeger >/dev/null
    fi
    if ! podman inspect otel-collector >/dev/null 2>&1; then
      note "starting the OTel collector (forwards traces to Jaeger)"
      podman run -d --name otel-collector --network superbp-observability \
        -p 4317:4317 -p 4318:4318 \
        -v "$REPO_ROOT/platform/observability/otelcol-config.yaml:/etc/otelcol-contrib/config.yaml:ro,Z" \
        docker.io/otel/opentelemetry-collector-contrib:0.111.0 >/dev/null
    elif [ "$(podman inspect -f '{{.State.Running}}' otel-collector 2>/dev/null)" != "true" ]; then
      note "otel-collector exists but is stopped — starting it"
      podman start otel-collector >/dev/null
    fi
    for short in buyer vendor-eu vendor-apac vendor-us carrier-alt carrier-sea; do
      podman network connect "superbp-org-$short" otel-collector 2>/dev/null || true
    done
  fi

  OTEL="${SUPERBP_OTEL:-$([ "$TRACES" -eq 1 ] && echo 1 || echo 0)}"
  LLM_KEY="${SUPERBP_LLM_API_KEY:-sk-superbp-demo}"
  COMMON_ENV=(-e "SUPERBP_OTEL=$OTEL")
  # Forward the standard OTLP endpoint when set, so podman-mode services can
  # reach a collector/Jaeger. The SANDBOXED agents keep SUPERBP_OTEL=0: they
  # can only reach their airlock + broker (see platform/sandbox/).
  if [ "$TRACES" -eq 1 ]; then
    OTEL_EXPORTER_OTLP_ENDPOINT="${OTEL_EXPORTER_OTLP_ENDPOINT:-http://otel-collector:4318}"
  fi
  [ -n "${OTEL_EXPORTER_OTLP_ENDPOINT:-}" ] && \
    COMMON_ENV+=(-e "OTEL_EXPORTER_OTLP_ENDPOINT=$OTEL_EXPORTER_OTLP_ENDPOINT")

  # every org network, for multi-homing the shared services
  ORG_NETS=()
  for row in "${ORGS[@]}"; do ORG_NETS+=("--network" "superbp-org-$(org_field "$row" 1)"); done

  # the airlock control peer map: every airlock can relay to every other org
  CONTROL_PEERS=""
  for row in "${ORGS[@]}"; do
    entry="$(org_field "$row" 0)=http://airlock-$(org_field "$row" 1):$(org_field "$row" 6)"
    if [ -z "$CONTROL_PEERS" ]; then CONTROL_PEERS="$entry"; else CONTROL_PEERS="$CONTROL_PEERS,$entry"; fi
  done

  say "starting the shared mesh plane (multi-homed on every org network)"
  pvol superbp-data-mesh-registry
  prun mesh-registry -p 8100:8100 "${ORG_NETS[@]}" "${COMMON_ENV[@]}" \
    -e PORT=8100 -e ENROLLMENT_SECRET=demo-enroll -e SUPERBP_DATA_DIR=/data \
    -v superbp-data-mesh-registry:/data:U "$PREFIX/mesh-registry:$IMAGE_TAG"
  wait_ctr mesh-registry 8100
  pvol superbp-data-mesh-bus
  prun mesh-bus "${ORG_NETS[@]}" "${COMMON_ENV[@]}" \
    -e PORT=8101 -e MESH_REGISTRY_URL=http://mesh-registry:8100 -e ADMIN_TOKEN=mesh-admin \
    -e BUS_EGRESS_TOKEN=bus-egress-demo-token -e BUS_REQUIRE_EGRESS=1 \
    -e SUPERBP_DATA_DIR=/data -v superbp-data-mesh-bus:/data:U "$PREFIX/mesh-bus:$IMAGE_TAG"
  wait_ctr mesh-bus 8101
  pvol superbp-data-mesh-state
  prun mesh-state "${ORG_NETS[@]}" "${COMMON_ENV[@]}" \
    -e PORT=8102 -e MESH_REGISTRY_URL=http://mesh-registry:8100 -e SUPERBP_DATA_DIR=/data \
    -v superbp-data-mesh-state:/data:U "$PREFIX/mesh-state:$IMAGE_TAG"
  wait_ctr mesh-state 8102

  say "starting the buyer org's approval plane (org-scoped HITL board + bridge)"
  # The HITL board belongs to the organisation whose broker holds the write
  # gate: hitl-buyer sits on the BUYER org network only. Humans reach it via
  # the published port; the approval-bridge is its only mesh client. Other
  # organisations have no route to it — the board is not shared plane.
  pvol superbp-data-hitl-buyer
  prun hitl-buyer -p 8103:8103 --network superbp-org-buyer "${COMMON_ENV[@]}" \
    -e PORT=8103 -e SUPERBP_DATA_DIR=/data \
    -v superbp-data-hitl-buyer:/data:U "$PREFIX/mesh-hitl:$IMAGE_TAG"
  wait_ctr hitl-buyer 8103
  pvol superbp-data-approval-bridge
  # the bridge relays the BUYER broker's intents to the buyer org's HITL board
  prun approval-bridge --network superbp-org-buyer "${COMMON_ENV[@]}" \
    -e PORT=8084 -e BROKER_URL=http://broker-buyer:8080 -e MESH_HITL_URL=http://hitl-buyer:8103 \
    -e MESH_REGISTRY_URL=http://mesh-registry:8100 -e BRIDGE_TOKEN=demo-bridge \
    -e SUPERBP_DATA_DIR=/data -v superbp-data-approval-bridge:/data:U \
    "$PREFIX/approval-bridge:$IMAGE_TAG"
  wait_ctr approval-bridge 8084

  say "starting the model gateway"
  prun stub-llm "${ORG_NETS[@]}" "${COMMON_ENV[@]}" -e PORT=8099 "$PREFIX/stub-llm:$IMAGE_TAG"
  wait_ctr stub-llm 8099
  prun litellm "${ORG_NETS[@]}" "${COMMON_ENV[@]}" \
    -e STUB_BASE=http://stub-llm:8099/v1 -e LITELLM_MASTER_KEY="$LLM_KEY" \
    "$PREFIX/litellm:$IMAGE_TAG"
  wait_ctr litellm 4000 /health/liveliness 120

  say "starting per-org edge → mcp-tools → broker → airlock (per-org credentials)"
  for row in "${ORGS[@]}"; do
    org="$(org_field "$row" 0)"; short="$(org_field "$row" 1)"; toolset="$(org_field "$row" 2)"
    agent_name="$(org_field "$row" 3)"; agent_port="$(org_field "$row" 5)"
    airlock_port="$(org_field "$row" 6)"; broker_port="$(org_field "$row" 7)"
    mcp_port="$(org_field "$row" 8)"; edge_port="$(org_field "$row" 9)"
    orgnet=(--network "superbp-org-$short")
    sandboxnet=(--network "superbp-sandbox-$short")

    # org-scoped edge (system of record) — published only where the scenario
    # needs it: the buyer order book (:8111) and the APAC injection proof (:8133)
    publish=()
    case "$short" in
      buyer)       publish=(-p "$edge_port:$edge_port") ;;
      vendor-apac) publish=(-p "$edge_port:$edge_port") ;;
    esac
    pvol "superbp-data-core-$short"
    prun "core-$short" "${publish[@]}" "${orgnet[@]}" "${COMMON_ENV[@]}" \
      -e PORT="$edge_port" -e EDGE_ORG="$org" -e SUPERBP_SEED=1 \
      -e CORE_SYSTEMS_TOKEN="demo-edge-$short" -e SUPERBP_DATA_DIR=/data \
      -v "superbp-data-core-$short:/data:U" \
      "$PREFIX/logistics-participants-core-systems:$IMAGE_TAG"
    wait_ctr "core-$short" "$edge_port"

    # per-org mcp-tools: org toolset, own service token, own edge token
    pvol "superbp-data-mcp-$short"
    prun "mcp-$short" "${orgnet[@]}" "${COMMON_ENV[@]}" \
      -e PORT="$mcp_port" -e MCP_TOOLSET="$toolset" \
      -e "LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL=http://core-$short:$edge_port" \
      -e MESH_REGISTRY_URL=http://mesh-registry:8100 \
      -e "MCP_TOOLS_TOKEN=demo-mcp-$short" -e "CORE_SYSTEMS_TOKEN=demo-edge-$short" \
      -e SUPERBP_DATA_DIR=/data -v "superbp-data-mcp-$short:/data:U" \
      "$PREFIX/mcp-tools:$IMAGE_TAG"
    wait_ctr "mcp-$short" "$mcp_port"

    # per-org broker: org toolset + credentials, own airlock as the ONLY
    # cross-org control path (brokers never share a network with other brokers).
    # The buyer broker is published (audit/intent entry point for the scenario).
    broker_publish=()
    if [ "$short" = "buyer" ]; then broker_publish=(-p "$broker_port:$broker_port"); fi
    pvol "superbp-data-broker-$short"
    prun "broker-$short" "${broker_publish[@]}" "${orgnet[@]}" "${sandboxnet[@]}" "${COMMON_ENV[@]}" \
      -e PORT="$broker_port" -e BROKER_ORG="$org" -e AGENT_NAME="broker-$short" \
      -e BROKER_TOOLSET="$toolset" \
      -e MESH_REGISTRY_URL=http://mesh-registry:8100 \
      -e MESH_BUS_URL=http://mesh-bus:8101 -e MESH_STATE_URL=http://mesh-state:8102 \
      -e "MCP_TOOLS_URL=http://mcp-$short:$mcp_port" -e "MCP_TOOLS_TOKEN=demo-mcp-$short" \
      -e "AIRLOCK_URL=http://airlock-$short:$airlock_port" \
      -e "AIRLOCK_CONTROL_TOKEN=demo-control-$short" \
      -e "ADMIN_TOKEN=admin-$short" -e BRIDGE_TOKEN=demo-bridge \
      -e BUS_EGRESS_TOKEN=bus-egress-demo-token \
      -e SUPERBP_LLM_URL=http://litellm:4000 -e "SUPERBP_LLM_API_KEY=$LLM_KEY" \
      -e ENROLLMENT_SECRET=demo-enroll \
      -e SUPERBP_DATA_DIR=/data -v "superbp-data-broker-$short:/data:U" \
      "$PREFIX/broker:$IMAGE_TAG"
    wait_ctr "broker-$short" "$broker_port"

    # per-org airlock: human ingress (buyer) + cross-org control relay
    publish=()
    upstream=()
    trustmap=(-e TRUST_MAP=)
    # the buyer org's airlock is the human ingress: it keeps the documented
    # demo token; other orgs' airlocks are control-only with per-org tokens
    airlock_token="airlock-$short-token"
    if [ "$short" = "buyer" ]; then
      publish=(-p "$airlock_port:$airlock_port")
      upstream=(-e "AIRLOCK_UPSTREAM_URL=http://buyer-agent:8090")
      trustmap=(-e TRUST_MAP=priya=human)
      airlock_token="airlock-demo-token"
    fi
    pvol "superbp-data-airlock-$short"
    # the airlock is the org's gateway: org network (registry/peers), the
    # control network (cross-org relay), and the SANDBOX network (the agent's
    # /chat ingress and its only other reachable peer)
    prun "airlock-$short" "${publish[@]}" "${orgnet[@]}" "${sandboxnet[@]}" \
      --network superbp-control "${COMMON_ENV[@]}" \
      -e PORT="$airlock_port" -e AIRLOCK_ORG="$org" -e AGENT_NAME="airlock-$short" \
      -e AIRLOCK_TOKEN="$airlock_token" "${upstream[@]}" \
      -e "AIRLOCK_BROKER_URL=http://broker-$short:$broker_port" \
      -e "AIRLOCK_CONTROL_TOKEN=demo-control-$short" \
      -e "AIRLOCK_CONTROL_PEERS=$CONTROL_PEERS" \
      -e MESH_REGISTRY_URL=http://mesh-registry:8100 -e ENROLLMENT_SECRET=demo-enroll \
      "${trustmap[@]}" \
      -e SUPERBP_DATA_DIR=/data -v "superbp-data-airlock-$short:/data:U" \
      "$PREFIX/airlock:$IMAGE_TAG"
    wait_ctr "airlock-$short" "$airlock_port"
  done

  say "starting the six agents — each sandboxed to its own airlock + broker"
  AGENT_CMD=(sh -c 'exec python -m uvicorn logistics_agents.app:app --host 0.0.0.0 --port "$PORT"')
  for row in "${ORGS[@]}"; do
    org="$(org_field "$row" 0)"; short="$(org_field "$row" 1)"; role="$(org_field "$row" 2)"
    agent_name="$(org_field "$row" 3)"; profile="$(org_field "$row" 4)"
    agent_port="$(org_field "$row" 5)"; broker_port="$(org_field "$row" 7)"
    publish=()
    extra=()
    if [ "$short" = "buyer" ]; then
      publish=(-p "$agent_port:$agent_port")
      extra=(-e INTERNAL_API_TOKEN=demo-internal -e AIRLOCK_REQUIRE_SIGNATURE=1)
    fi
    # the buyer waits up to ten minutes for the human decision (presenters
    # read the intent arguments aloud before approving)
    extra+=(-e "APPROVAL_TIMEOUT_SECONDS=600")
    # the OpenShell-style sandbox: the agent's only network is
    # superbp-sandbox-<org> — reachable: its airlock + its broker, nothing else
    pvol "superbp-data-$agent_name"
    prun "$agent_name" "${publish[@]}" --network "superbp-sandbox-$short" \
      -e SUPERBP_OTEL=0 \
      -e PORT="$agent_port" -e AGENT_ROLE="$role" -e AGENT_NAME="$agent_name" \
      -e AGENT_PROFILE="$profile" -e AGENT_ORG="$org" \
      -e "BROKER_URL=http://broker-$short:$broker_port" \
      -e "SUPERBP_LLM_URL=http://broker-$short:$broker_port/v1/relay/llm" \
      -e SUPERBP_LLM_MODEL=stub-1 -e "SUPERBP_LLM_API_KEY=$LLM_KEY" \
      -e ENROLLMENT_SECRET=demo-enroll "${extra[@]}" \
      -e SUPERBP_DATA_DIR=/data -v "superbp-data-$agent_name:/data:U" \
      "$PREFIX/logistics-agent:$IMAGE_TAG" "${AGENT_CMD[@]}"
    wait_ctr "$agent_name" "$agent_port"
  done

  say "stack up (37 containers) — verifying the sandbox + isolation topology"
  bash "$SCRIPT_DIR/verify_topology.sh" || { echo "run_demo.sh: topology verification failed" >&2; exit 1; }

  say "verifying host entry points"
  for entry in "http://127.0.0.1:8100/healthz" "http://127.0.0.1:8082/healthz" \
               "http://127.0.0.1:8103/healthz" "http://127.0.0.1:8080/healthz" \
               "http://127.0.0.1:8111/healthz" "http://127.0.0.1:8090/healthz"; do
    wait_url "$entry" "$entry" 30
  done

  say "running the scenario"
  STATUS=0
  bash "$SCRIPT_DIR/scenario.sh" || STATUS=$?
  say "scenario finished with exit code $STATUS"
  exit "$STATUS"
fi

# ================================================================ mode: k8s
say "k8s mode — kind cluster (namespace superblueprint)"
command -v kubectl >/dev/null 2>&1 || { echo "run_demo.sh: kubectl not found" >&2; exit 1; }
if ! kubectl get namespace superblueprint >/dev/null 2>&1; then
  cat >&2 <<'EOF'
run_demo.sh: namespace 'superblueprint' not found on the current kubectl context.
Set the cluster up first:
  make kind-up        # bash platform/kind/up.sh
  make kind-deploy    # bash platform/kind/deploy.sh
(or: kubectl config use-context kind-superbp)
EOF
  exit 1
fi

# Entry services (name:port). Primary path: kind extraPortMappings (NodePorts).
# Fallback: kubectl port-forward, used when a NodePort is unreachable — e.g.
# when kube-proxy cannot run (rootless hosts with an exhausted inotify budget:
# 'fsnotify watcher init: too many open files'; fix with
# 'sudo sysctl fs.inotify.max_user_instances=1024').
PORTFORWARD_PIDS=()
k8s_cleanup() {
  if [ ${#PORTFORWARD_PIDS[@]} -gt 0 ]; then
    note "stopping ${#PORTFORWARD_PIDS[@]} kubectl port-forward process(es)"
    kill "${PORTFORWARD_PIDS[@]}" 2>/dev/null || true
  fi
}
trap k8s_cleanup EXIT

note "waiting for the entry services (kind extraPortMappings -> localhost)"
declare -a PF_SPECS=()
for entry in airlock-buyer:8082 broker-buyer:8080 hitl-buyer:8103 buyer-agent:8090 \
             core-buyer:8111 mesh-registry:8100; do
  name="${entry%%:*}"; port="${entry##*:}"
  url="http://127.0.0.1:$port/healthz"
  if wait_url "$url" "$url" 20; then
    continue
  fi
  # Fallback: kubectl port-forward on an ALTERNATE host port (1<port>) — kind's
  # podman port mappings already hold the primary ports on the host. Used when
  # NodePorts are unreachable, e.g. kube-proxy cannot run on rootless hosts
  # with an exhausted inotify budget ('fsnotify watcher init: too many open
  # files'; fix with 'sudo sysctl fs.inotify.max_user_instances=1024').
  note "NodePort for $name (:$port) unreachable — kubectl port-forward on :1$port"
  kubectl -n superblueprint port-forward "svc/$name" "1$port:$port" >/dev/null 2>&1 &
  PORTFORWARD_PIDS+=("$!")
  PF_SPECS+=("$name:$port")
done
# final wait; export the overridden entry URLs for the scenario
for spec in "${PF_SPECS[@]:-}"; do
  [ -n "$spec" ] || continue
  name="${spec%%:*}"; port="${spec##*:}"
  url="http://127.0.0.1:1$port/healthz"
  wait_url "$url" "$url" 60 || { echo "run_demo.sh: $url still unreachable" >&2; exit 1; }
  case "$name" in
    airlock-buyer)      export AIRLOCK_URL="http://127.0.0.1:1$port" ;;
    broker-buyer)       export BROKER_URL="http://127.0.0.1:1$port" ;;
    hitl-buyer)         export HITL_URL="http://127.0.0.1:1$port" ;;
    buyer-agent) export BUYER_URL="http://127.0.0.1:1$port" ;;
    core-buyer)  export LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL="http://127.0.0.1:1$port" ;;
    mesh-registry)      export REGISTRY_URL="http://127.0.0.1:1$port" ;;
  esac
done
if [ "${#PF_SPECS[@]}" -gt 0 ]; then
  note "port-forward fallback active — scenario entry URLs overridden to 127.0.0.1:1<port>"
  note "for evals against this stack, export e.g. MESH_REGISTRY_URL=$REGISTRY_URL"
fi
[ "$KEEP" -eq 1 ] && note "--keep has no effect in k8s mode (the cluster stays up regardless)"

say "running the scenario"
STATUS=0
bash "$SCRIPT_DIR/scenario.sh" || STATUS=$?
say "scenario finished with exit code $STATUS"
exit "$STATUS"
