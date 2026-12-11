#!/usr/bin/env bash
# demo/inspect_before.sh — interactive environment inspection BEFORE the guided demo.
#
# Walks the running stack one command at a time: entry points, containers,
# networks, mesh identities, the agent sandbox, broker isolation, and HITL
# board ownership. Every command is shown with what it does and what to look
# for; press any key after each step to continue (Ctrl-C to quit).
#
# Usage:
#   bash demo/inspect_before.sh               # interactive, pauses everywhere
#   NO_PAUSE=1 bash demo/inspect_before.sh    # no pauses (testing / CI)
#
# Run it against a live stack (starts one if needed):
#   bash demo/run_demo.sh --mode podman --keep --skip-build --fresh
#
# This script deliberately never aborts on a failing command: a probe that
# fails is often the RESULT ("agent cannot reach the bus" is a security
# property, not an error). Failures are reported, not fatal.
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# entry URLs — same defaults as demo/scenario.sh, override via env
REGISTRY_URL="${REGISTRY_URL:-http://127.0.0.1:8100}"
BROKER_URL="${BROKER_URL:-http://127.0.0.1:8080}"
AIRLOCK_URL="${AIRLOCK_URL:-http://127.0.0.1:8082}"
BUYER_URL="${BUYER_URL:-http://127.0.0.1:8090}"
BUYER_EDGE_URL="${BUYER_EDGE_URL:-http://127.0.0.1:8111}"
INTERNAL_TOKEN="${INTERNAL_API_TOKEN:-demo-internal}"

command -v curl >/dev/null 2>&1 || { echo "inspect_before.sh: curl is required" >&2; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "inspect_before.sh: jq is required" >&2; exit 1; }

# ---- presentation ---------------------------------------------------------
if [ -t 1 ]; then
  say()  { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }
  note() { printf '\033[1;33m  -- %s\033[0m\n' "$*"; }
  dim()  { printf '  \033[2m$ %s\033[0m\n' "$*"; }
else
  say()  { printf '\n== %s ==\n' "$*"; }
  note() { printf '  -- %s\n' "$*"; }
  dim()  { printf '  $ %s\n' "$*"; }
fi

# run <command> [expect_fail] — show the command, execute it, classify the exit
run() {
  local cmd="$1" expect="${2:-}"
  dim "$cmd"
  bash -c "$cmd"
  local rc=$?
  if [ "$rc" -ne 0 ]; then
    if [ "$expect" = "expect_fail" ]; then
      note "(exit $rc — EXPECTED: this failure IS the security property)"
    else
      note "(exit $rc — stack not up? start one: bash demo/run_demo.sh --mode podman --keep --skip-build --fresh)"
    fi
  fi
  return 0
}

# pause — wait for a key press; NO_PAUSE=1 or piped stdin skips the wait
pause() {
  if [ "${NO_PAUSE:-0}" = "1" ]; then return 0; fi
  printf '\n\033[1;35m  [PAUSE] press any key to continue (Ctrl-C to quit) ...\033[0m'
  local dummy
  read -rsn1 dummy || true
  printf '\n'
}

say "Environment inspection — BEFORE the guided demo"
note "One command at a time; each step shows what it does and what to look for."
note "The command is printed (dimmed, \$ prefix) before it runs. NO_PAUSE=1 skips waits."
pause

# ---------------------------------------------------------------- 1
say "1/9  Preflight — are the six entry services up?"
note "Every host-published entry point must answer /healthz before the demo"
note "makes sense: registry, buyer airlock, hitl-buyer, buyer broker, buyer"
note "edge (order book), and the buyer agent itself."
run "printf 'registry:    '; curl -fsS --max-time 3 $REGISTRY_URL/healthz; echo; printf 'airlock:     '; curl -fsS --max-time 3 $AIRLOCK_URL/healthz; echo; printf 'hitl-buyer:  '; curl -fsS --max-time 3 http://127.0.0.1:8103/healthz; echo; printf 'broker:      '; curl -fsS --max-time 3 $BROKER_URL/healthz; echo; printf 'buyer edge:  '; curl -fsS --max-time 3 $BUYER_EDGE_URL/healthz; echo; printf 'buyer agent: '; curl -fsS --max-time 3 $BUYER_URL/healthz; echo"
pause

# ---------------------------------------------------------------- 2
say "2/9  The containers — thirty-seven, one set per organisation"
note "Six organisations (buyer + 3 vendors + 2 carriers), each running its own"
note "airlock, broker, mcp-tools, and core-systems — the airlock-*/broker-*/"
note "mcp-*/core-* naming — plus the shared plane (registry, bus, state) and"
note "the buyer org's approval plane (hitl-buyer, approval-bridge)."
run "podman ps --format 'table {{.Names}}\t{{.Status}}'"
pause

# ---------------------------------------------------------------- 3
say "3/9  The networks — this IS the security architecture"
note "Thirteen superbp-* networks in three kinds: superbp-org-<org> (one LAN"
note "per organisation, shared services multi-homed), superbp-sandbox-<org>"
note "(exactly {agent, own airlock, own broker}), and superbp-control (the six"
note "airlocks only — the cross-org control path)."
run "podman network ls | grep superbp"
pause

# ---------------------------------------------------------------- 4
say "4/9  The shared mesh control plane — neutral common infrastructure"
note "Three services are shared by all six organisations, because they must not"
note "belong to any participant:"
note "  mesh-registry  the trust anchor: identity, role, and org authority —"
note "                 every signature on the mesh verifies against a key it holds"
note "  mesh-bus       the signed + sealed message relay between orgs — it cannot"
note "                 belong to either endpoint of a conversation"
note "  mesh-state     task-document KV with per-key ownership"
note "Everything else is NOT shared: hitl-buyer and the approval-bridge belong"
note "to the buyer org (they decide the buyer's write gates — step 8 shows"
note "that), and each org runs its own airlock/broker/mcp/edge. The bus and"
note "state are not host-published, so probe them from inside a broker:"
run "podman ps --format 'table {{.Names}}\t{{.Status}}' | grep -E 'mesh-(registry|bus|state)'"
run "printf 'registry: '; curl -fsS --max-time 3 $REGISTRY_URL/healthz; echo; printf 'bus:      '; podman exec broker-buyer python3 -c \"import urllib.request as u; print(u.urlopen('http://mesh-bus:8101/healthz', timeout=3).status)\"; echo; printf 'state:    '; podman exec broker-buyer python3 -c \"import urllib.request as u; print(u.urlopen('http://mesh-state:8102/healthz', timeout=3).status)\"; echo"
note "bus traffic since startup — sent vs delivered (broadcasts fan out to all"
note "agents, so delivered > sent), forgeries rejected, epoch key rotations,"
note "and pending inbox messages across all agents:"
run "podman exec broker-buyer python3 -c \"import urllib.request, json; print(json.dumps(json.load(urllib.request.urlopen('http://mesh-bus:8101/v1/stats', timeout=3)), indent=1))\""
note "the current bus epoch key (needs the egress token — the broker holds it):"
run "podman exec broker-buyer python3 -c \"import urllib.request, json; r = urllib.request.Request('http://mesh-bus:8101/v1/keys/current', headers={'X-Bus-Egress-Token': 'bus-egress-demo-token'}); d = json.load(urllib.request.urlopen(r, timeout=3)); d.pop('key_b64', None); d.pop('previous_key_b64', None); print(json.dumps(d, indent=1))\""
note "state: the task documents saved so far (key names only — reading a"
note "document needs an agent bearer; the after-inspection does that):"
run "podman exec broker-buyer python3 -c \"import urllib.request, json; print(json.load(urllib.request.urlopen('http://mesh-state:8102/v1/state?prefix=task:', timeout=3)))\""
note "watching the bus work — the pull model, live: every agent polls its"
note "inbox about once per second (Ctrl-C to stop the log tail):"
run "podman logs --tail 6 mesh-bus"
pause

# ---------------------------------------------------------------- 5
say "5/9  The mesh — who is on it?"
note "18 identities: six agents, six brokers, six airlocks — three per"
note "organisation. The registry is the authority for identity AND org; every"
note "signature on the mesh is verified against a key it holds."
run "curl -fsS $REGISTRY_URL/v1/stats | jq ."
note "by role:"
run "curl -fsS '$REGISTRY_URL/v1/agents?role=vendor' | jq -r '.agents[] | [.name, .org] | @tsv'"
run "curl -fsS '$REGISTRY_URL/v1/agents?role=broker' | jq -r '.agents[] | [.name, .org] | @tsv'"
run "curl -fsS '$REGISTRY_URL/v1/agents?role=airlock' | jq -r '.agents[] | [.name, .org] | @tsv'"
pause

# ---------------------------------------------------------------- 6
say "6/9  The agent sandbox — live, from inside the container"
note "The buyer agent's entire reachable universe is its own airlock and"
note "broker. The first two probes must SUCCEED; the third must FAIL —"
note "watch for 'Name or service not known': the agent cannot even RESOLVE"
note "the bus, because podman DNS only resolves names on shared networks."
run "podman exec buyer-agent python3 -c \"import urllib.request as u; u.urlopen('http://broker-buyer:8080/healthz', timeout=3); print('own broker: reachable')\""
run "podman exec buyer-agent python3 -c \"import urllib.request as u; u.urlopen('http://airlock-buyer:8082/healthz', timeout=3); print('own airlock: reachable')\""
run "podman exec buyer-agent python3 -c \"import urllib.request as u; u.urlopen('http://mesh-bus:8101/healthz', timeout=3)\"" expect_fail
pause

# ---------------------------------------------------------------- 7
say "7/9  Broker isolation — no broker-to-broker, at the network layer"
note "The buyer broker reaches the shared plane directly (that is by design:"
note "the registry is the trust anchor). But it has NO route to any other"
note "broker — not forbidden by policy, physically absent."
run "podman exec broker-buyer python3 -c \"import urllib.request as u; u.urlopen('http://mesh-registry:8100/healthz', timeout=3); print('registry (trust anchor): reachable')\""
run "podman exec broker-buyer python3 -c \"import urllib.request as u; u.urlopen('http://broker-vendor-eu:8121/healthz', timeout=3)\"" expect_fail
pause

# ---------------------------------------------------------------- 8
say "8/9  HITL board ownership — the buyer org's approval plane"
note "The board decides the buyer broker's write gates with the buyer's"
note "humans, so it belongs to the buyer org: hitl-buyer sits on the buyer"
note "network only. Its reachable set: the approval-bridge (its only mesh"
note "client) and the human via the published port. Nobody else."
run "podman inspect -f '{{range \$k, \$v := .NetworkSettings.Networks}}{{\$k}} {{end}}' hitl-buyer"
run "podman exec approval-bridge python3 -c \"import urllib.request as u; u.urlopen('http://hitl-buyer:8103/healthz', timeout=3); print('bridge -> board: reachable')\""
run "podman exec broker-vendor-eu python3 -c \"import urllib.request as u; u.urlopen('http://hitl-buyer:8103/healthz', timeout=3)\"" expect_fail
run "curl -fsS http://127.0.0.1:8103/healthz"
note "and the board itself (open http://localhost:8103/ in a browser for the"
note "human view — empty now, an order will be waiting after the demo):"
run "curl -fsS 'http://127.0.0.1:8103/v1/intents?status=pending' | jq '.intents | length'"
pause

# ---------------------------------------------------------------- 9
say "9/9  Current state — the buyer's task counter"
note "The warm-up scenario leaves one completed task. The guided demo will"
note "create the next one; this is the counter it continues from."
run "curl -fsS -H 'X-Internal-Token: $INTERNAL_TOKEN' $BUYER_URL/status | jq .tasks"
note "Environment verified. Ready for: zsh demo/guided_demo.sh"
pause

say "Inspection complete — the environment is ready for the guided demo."
