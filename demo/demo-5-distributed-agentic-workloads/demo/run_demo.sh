#!/usr/bin/env bash
# demo/run_demo.sh — run the end-to-end Agent Mesh demo in one of three modes.
#
# Usage:
#   bash demo/run_demo.sh --mode local|podman|k8s [--keep] [--skip-build]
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
#
# In every mode the scenario uses the SAME entry URLs (airlock :8082, hitl :8103,
# broker :8080, logistics-participants-core-systems :8096, registry :8100, buyer :8090).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

MODE="podman"
KEEP=0
SKIP_BUILD=0
while [ $# -gt 0 ]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --keep) KEEP=1; shift ;;
    --skip-build) SKIP_BUILD=1; shift ;;
    -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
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
  NET="superbp"

  say "podman mode — Agent Mesh on network '$NET'"
  if [ "$SKIP_BUILD" -eq 0 ]; then
    bash "$SCRIPT_DIR/build_images.sh"
  else
    note "--skip-build: using existing images ($PREFIX/*:$IMAGE_TAG)"
  fi

  podman network exists "$NET" 2>/dev/null || podman network create "$NET"

  CTR_LIST=()
  VOL_LIST=()
  cleanup() {
    if [ "$KEEP" -eq 1 ] && [ ${#CTR_LIST[@]} -gt 0 ]; then
      note "--keep: containers left running: ${CTR_LIST[*]}"
      note "tear down later with: podman rm -f ${CTR_LIST[*]}"
      note "(volumes stay too: ${VOL_LIST[*]:-none})"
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

  # prun <name> [podman-run-args...]
  prun() {
    local name="$1"; shift
    note "starting $name"
    podman run -d --name "$name" --network "$NET" "$@" >/dev/null \
      || { echo "run_demo.sh: failed to start $name (image built? try without --skip-build)" >&2; exit 1; }
    CTR_LIST+=("$name")
  }
  # pvol <volume> — track a named volume for teardown. Every service image sets
  # SUPERBP_DATA_DIR=/data (some do not pre-create the directory), so ALL mesh/
  # trust/agent containers get a named volume; ":U" chowns it to the container
  # user (uid 10001) — required for rootless podman.
  pvol() { podman volume create "$1" >/dev/null 2>&1 || true; VOL_LIST+=("$1"); }

  OTEL="${SUPERBP_OTEL:-0}"
  LLM_KEY="${SUPERBP_LLM_API_KEY:-sk-superbp-demo}"
  COMMON_ENV=(-e "SUPERBP_OTEL=$OTEL")
  # Forward the standard OTLP endpoint when set, so podman-mode services can
  # reach a collector/Jaeger (e.g. run Jaeger on this network and export
  # OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318, e.g. a collector
  # on this network). Without it the in-container
  # default 127.0.0.1:4318 points at the container itself.
  [ -n "${OTEL_EXPORTER_OTLP_ENDPOINT:-}" ] && \
    COMMON_ENV+=(-e "OTEL_EXPORTER_OTLP_ENDPOINT=$OTEL_EXPORTER_OTLP_ENDPOINT")

  say "starting mesh control plane"
  pvol superbp-data-mesh-registry
  prun mesh-registry -p 8100:8100 "${COMMON_ENV[@]}" \
    -e PORT=8100 -e ENROLLMENT_SECRET=demo-enroll -e SUPERBP_DATA_DIR=/data \
    -v superbp-data-mesh-registry:/data:U "$PREFIX/mesh-registry:$IMAGE_TAG"
  wait_ctr mesh-registry 8100
  pvol superbp-data-mesh-bus
  prun mesh-bus "${COMMON_ENV[@]}" \
    -e PORT=8101 -e MESH_REGISTRY_URL=http://mesh-registry:8100 -e ADMIN_TOKEN=mesh-admin \
    -e BUS_EGRESS_TOKEN=bus-egress-demo-token -e BUS_REQUIRE_EGRESS=1 \
    -e BROKER_IDENTITY_URL=http://broker:8080 \
    -e SUPERBP_DATA_DIR=/data -v superbp-data-mesh-bus:/data:U "$PREFIX/mesh-bus:$IMAGE_TAG"
  wait_ctr mesh-bus 8101
  pvol superbp-data-mesh-state
  prun mesh-state "${COMMON_ENV[@]}" \
    -e PORT=8102 -e MESH_REGISTRY_URL=http://mesh-registry:8100 -e SUPERBP_DATA_DIR=/data \
    -v superbp-data-mesh-state:/data:U "$PREFIX/mesh-state:$IMAGE_TAG"
  wait_ctr mesh-state 8102
  pvol superbp-data-mesh-hitl
  prun mesh-hitl -p 8103:8103 "${COMMON_ENV[@]}" \
    -e PORT=8103 -e SUPERBP_DATA_DIR=/data \
    -v superbp-data-mesh-hitl:/data:U "$PREFIX/mesh-hitl:$IMAGE_TAG"
  wait_ctr mesh-hitl 8103

  say "starting trust plane + logistics edge"
  pvol superbp-data-logistics-participants-core-systems
  prun logistics-participants-core-systems -p 8096:8096 "${COMMON_ENV[@]}" \
    -e PORT=8096 -e SUPERBP_SEED=1 -e CORE_SYSTEMS_TOKEN=demo-edge \
    -e SUPERBP_DATA_DIR=/data \
    -v superbp-data-logistics-participants-core-systems:/data:U "$PREFIX/logistics-participants-core-systems:$IMAGE_TAG"
  wait_ctr logistics-participants-core-systems 8096
  pvol superbp-data-mcp-tools
  prun mcp-tools "${COMMON_ENV[@]}" \
    -e PORT=8095 -e CORE_SYSTEMS_URL=http://logistics-participants-core-systems:8096 \
    -e MESH_REGISTRY_URL=http://mesh-registry:8100 \
    -e MCP_TOOLS_TOKEN=demo-mcp -e CORE_SYSTEMS_TOKEN=demo-edge \
    -e SUPERBP_DATA_DIR=/data -v superbp-data-mcp-tools:/data:U "$PREFIX/mcp-tools:$IMAGE_TAG"
  wait_ctr mcp-tools 8095
  pvol superbp-data-broker
  prun broker -p 8080:8080 "${COMMON_ENV[@]}" \
    -e PORT=8080 -e MESH_REGISTRY_URL=http://mesh-registry:8100 \
    -e MCP_TOOLS_URL=http://mcp-tools:8095 -e ADMIN_TOKEN=mesh-admin \
    -e BRIDGE_TOKEN=demo-bridge -e MCP_TOOLS_TOKEN=demo-mcp \
    -e MESH_BUS_URL=http://mesh-bus:8101 -e BUS_EGRESS_TOKEN=bus-egress-demo-token \
    -e SUPERBP_DATA_DIR=/data -v superbp-data-broker:/data:U "$PREFIX/broker:$IMAGE_TAG"
  wait_ctr broker 8080
  pvol superbp-data-airlock
  prun airlock -p 8082:8082 "${COMMON_ENV[@]}" \
    -e PORT=8082 -e AIRLOCK_TOKEN=airlock-demo-token \
    -e AIRLOCK_UPSTREAM_URL=http://buyer-agent:8090 \
    -e MESH_REGISTRY_URL=http://mesh-registry:8100 -e ENROLLMENT_SECRET=demo-enroll \
    -e TRUST_MAP=priya=human \
    -e SUPERBP_DATA_DIR=/data -v superbp-data-airlock:/data:U "$PREFIX/airlock:$IMAGE_TAG"
  wait_ctr airlock 8082
  pvol superbp-data-approval-bridge
  prun approval-bridge "${COMMON_ENV[@]}" \
    -e PORT=8084 -e BROKER_URL=http://broker:8080 -e MESH_HITL_URL=http://mesh-hitl:8103 \
    -e MESH_REGISTRY_URL=http://mesh-registry:8100 -e BRIDGE_TOKEN=demo-bridge \
    -e SUPERBP_DATA_DIR=/data -v superbp-data-approval-bridge:/data:U \
    "$PREFIX/approval-bridge:$IMAGE_TAG"
  wait_ctr approval-bridge 8084

  say "starting the model gateway"
  prun stub-llm "${COMMON_ENV[@]}" -e PORT=8099 "$PREFIX/stub-llm:$IMAGE_TAG"
  wait_ctr stub-llm 8099
  prun litellm "${COMMON_ENV[@]}" \
    -e STUB_BASE=http://stub-llm:8099/v1 -e LITELLM_MASTER_KEY="$LLM_KEY" \
    "$PREFIX/litellm:$IMAGE_TAG"
  wait_ctr litellm 4000 /health/liveliness 120

  say "starting the six independent agents (buyer + 3 vendors + 2 carriers)"
  AGENT_ENV=(
    -e MESH_REGISTRY_URL=http://mesh-registry:8100
    -e MESH_BUS_URL=http://mesh-bus:8101
    -e MESH_STATE_URL=http://mesh-state:8102
    -e BROKER_URL=http://broker:8080
    -e SUPERBP_LLM_URL=http://litellm:4000
    -e SUPERBP_LLM_MODEL=stub-1
    -e "SUPERBP_LLM_API_KEY=$LLM_KEY"
    -e ENROLLMENT_SECRET=demo-enroll
    -e INTERNAL_API_TOKEN=demo-internal
    -e AIRLOCK_REQUIRE_SIGNATURE=1
    -e SUPERBP_DATA_DIR=/data
  )
  AGENT_CMD=(sh -c 'exec python -m uvicorn logistics_agents.app:app --host 0.0.0.0 --port "$PORT"')
  pvol superbp-data-buyer-agent
  prun buyer-agent --network-alias buyer-agent -p 8090:8090 "${COMMON_ENV[@]}" \
    "${AGENT_ENV[@]}" -e PORT=8090 -e AGENT_ROLE=buyer \
    -e AGENT_NAME=buyer-agent -e AGENT_PROFILE=BUYER-1 -e AGENT_ORG=buyer-org \
    -v superbp-data-buyer-agent:/data:U "$PREFIX/logistics-agent:$IMAGE_TAG" "${AGENT_CMD[@]}"
  wait_ctr buyer-agent 8090
  pvol superbp-data-vendor-apac
  prun vendor-apac --network-alias vendor-apac "${COMMON_ENV[@]}" \
    "${AGENT_ENV[@]}" -e PORT=8091 -e AGENT_ROLE=vendor \
    -e AGENT_NAME=vendor-apac -e AGENT_PROFILE=VENDOR-APAC -e AGENT_ORG=vendor-apac-org \
    -v superbp-data-vendor-apac:/data:U "$PREFIX/logistics-agent:$IMAGE_TAG" "${AGENT_CMD[@]}"
  wait_ctr vendor-apac 8091
  pvol superbp-data-vendor-eu
  prun vendor-eu --network-alias vendor-eu -p 8093:8093 "${COMMON_ENV[@]}" \
    "${AGENT_ENV[@]}" -e PORT=8093 -e AGENT_ROLE=vendor \
    -e AGENT_NAME=vendor-eu -e AGENT_PROFILE=VENDOR-EU -e AGENT_ORG=vendor-eu-org \
    -v superbp-data-vendor-eu:/data:U "$PREFIX/logistics-agent:$IMAGE_TAG" "${AGENT_CMD[@]}"
  wait_ctr vendor-eu 8093
  pvol superbp-data-vendor-us
  prun vendor-us --network-alias vendor-us "${COMMON_ENV[@]}" \
    "${AGENT_ENV[@]}" -e PORT=8097 -e AGENT_ROLE=vendor \
    -e AGENT_NAME=vendor-us -e AGENT_PROFILE=VENDOR-US -e AGENT_ORG=vendor-us-org \
    -v superbp-data-vendor-us:/data:U "$PREFIX/logistics-agent:$IMAGE_TAG" "${AGENT_CMD[@]}"
  wait_ctr vendor-us 8097
  pvol superbp-data-carrier-sea
  prun carrier-sea --network-alias carrier-sea "${COMMON_ENV[@]}" \
    "${AGENT_ENV[@]}" -e PORT=8092 -e AGENT_ROLE=carrier \
    -e AGENT_NAME=carrier-sea -e AGENT_PROFILE=CARRIER-SEA -e AGENT_ORG=carrier-sea-org \
    -v superbp-data-carrier-sea:/data:U "$PREFIX/logistics-agent:$IMAGE_TAG" "${AGENT_CMD[@]}"
  wait_ctr carrier-sea 8092
  pvol superbp-data-carrier-alt
  prun carrier-alt --network-alias carrier-alt -p 8094:8094 "${COMMON_ENV[@]}" \
    "${AGENT_ENV[@]}" -e PORT=8094 -e AGENT_ROLE=carrier \
    -e AGENT_NAME=carrier-alt -e AGENT_PROFILE=CARRIER-ALT -e AGENT_ORG=carrier-alt-org \
    -v superbp-data-carrier-alt:/data:U "$PREFIX/logistics-agent:$IMAGE_TAG" "${AGENT_CMD[@]}"
  wait_ctr carrier-alt 8094

  say "stack up (17 containers) — verifying host entry points"
  for entry in "http://127.0.0.1:8100/healthz" "http://127.0.0.1:8082/healthz" \
               "http://127.0.0.1:8103/healthz" "http://127.0.0.1:8080/healthz" \
               "http://127.0.0.1:8096/healthz" "http://127.0.0.1:8090/healthz"; do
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
for entry in airlock:8082 broker:8080 mesh-hitl:8103 buyer-agent:8090 \
             logistics-participants-core-systems:8096 mesh-registry:8100; do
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
    airlock)            export AIRLOCK_URL="http://127.0.0.1:1$port" ;;
    broker)             export BROKER_URL="http://127.0.0.1:1$port" ;;
    mesh-hitl)          export HITL_URL="http://127.0.0.1:1$port" ;;
    buyer-agent) export BUYER_URL="http://127.0.0.1:1$port" ;;
    logistics-participants-core-systems)     export LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL="http://127.0.0.1:1$port" ;;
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
