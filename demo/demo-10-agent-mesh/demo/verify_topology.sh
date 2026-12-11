#!/usr/bin/env bash
# demo/verify_topology.sh — assert the federated sandbox topology of a RUNNING
# podman stack (started by demo/run_demo.sh --mode podman [--keep]).
#
# Proves, from the container's own network namespace:
#   1. every agent is attached ONLY to superbp-sandbox-<org>
#   2. the sandbox network's members are exactly {agent, airlock, broker}
#   3. agents can REACH their airlock + broker and NOTHING else (bus, registry,
#      state, mcp-tools, edges, other orgs' components all refuse)
#   4. no two brokers share a network (broker-to-broker is impossible at L3)
#   5. brokers cannot reach foreign airlocks or foreign brokers
#   6. superbp-control carries only the six airlocks
#
# The declarative source is platform/sandbox/agents.json (OpenShell-style
# sandbox profiles); this script cross-checks the running containers against it.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROFILES="$REPO_ROOT/platform/sandbox/agents.json"

command -v podman >/dev/null 2>&1 || { echo "verify_topology.sh: podman not found" >&2; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "verify_topology.sh: jq not found" >&2; exit 1; }
[ -f "$PROFILES" ] || { echo "verify_topology.sh: missing $PROFILES" >&2; exit 1; }

FAILURES=0
ok()   { printf '  [OK] %s\n' "$*"; }
bad()  { printf '  [FAIL] %s\n' "$*"; FAILURES=$((FAILURES + 1)); }

nets_of() { # network names, one per line, empties dropped (podman adds a trailing blank)
  podman inspect -f '{{range $k, $v := .NetworkSettings.Networks}}{{$k}}\n{{end}}' "$1" 2>/dev/null | grep . | sort -u
}
members_of() { # network member names, one per line, empties dropped
  podman network inspect -f '{{range .Containers}}{{.Name}}\n{{end}}' "$1" 2>/dev/null | grep . | sort -u
}
joined() { tr '\n' ' '; }

# probe <container> <url> <expect: up|down> — HTTP GET from inside the container
probe() {
  local container="$1" url="$2" expect="$3"
  if podman exec "$container" python3 -c "
import sys, urllib.request
try:
    sys.exit(0 if urllib.request.urlopen('$url', timeout=3).status == 200 else 1)
except Exception:
    sys.exit(1)" >/dev/null 2>&1; then
    [ "$expect" = "up" ]
  else
    [ "$expect" = "down" ]
  fi
}
check_probe() { # check_probe <container> <url> <expect> <description>
  if probe "$1" "$2" "$3"; then ok "$4"; else bad "$4"; fi
}

echo "== sandbox profiles (platform/sandbox/agents.json) =="

ORGS=$(jq -r '.orgs | keys[]' "$PROFILES")
for org in $ORGS; do
  short=$(jq -r ".orgs[\"$org\"].short" "$PROFILES")
  agent=$(jq -r ".orgs[\"$org\"].agent" "$PROFILES")
  broker_port=$(jq -r ".orgs[\"$org\"].broker_port" "$PROFILES")
  airlock_port=$(jq -r ".orgs[\"$org\"].airlock_port" "$PROFILES")

  # 1. the agent's ONLY network is the sandbox
  agent_nets="$(nets_of "$agent" | joined)"
  if [ "$agent_nets" = "superbp-sandbox-$short " ]; then
    ok "$agent networks = {superbp-sandbox-$short}"
  else
    bad "$agent networks = {$agent_nets} (expected only superbp-sandbox-$short)"
  fi

  # 2. sandbox members are exactly agent + airlock + broker
  members="$(members_of "superbp-sandbox-$short" | joined)"
  expected="$(printf '%s\n%s\n%s\n' "$agent" "airlock-$short" "broker-$short" | grep . | sort -u | joined)"
  if [ "$members" = "$expected" ]; then
    ok "sandbox-$short members = {$members}"
  else
    bad "sandbox-$short members = {$members} (expected {$expected})"
  fi

  # 3. the agent reaches ONLY its airlock + broker: the own-org pair must be
  #    up; the own-org tools/edge, the shared plane, and everything FOREIGN
  #    must be down
  check_probe "$agent" "http://broker-$short:$broker_port/healthz" up \
    "$agent -> broker-$short reachable"
  check_probe "$agent" "http://airlock-$short:$airlock_port/healthz" up \
    "$agent -> airlock-$short reachable"
  foreign="$(jq -r --arg own "$short" '.orgs | to_entries[] | select(.value.short != $own) | .value.short' "$PROFILES" | head -1)"
  fb_port=$(jq -r --arg s "$foreign" '.orgs | to_entries[] | select(.value.short == $s) | .value.broker_port' "$PROFILES")
  fa_port=$(jq -r --arg s "$foreign" '.orgs | to_entries[] | select(.value.short == $s) | .value.airlock_port' "$PROFILES")
  fe_port=$(jq -r --arg s "$foreign" '.orgs | to_entries[] | select(.value.short == $s) | .value.edge_port' "$PROFILES")
  for target in mesh-bus:8101 mesh-registry:8100 mesh-state:8102 hitl-buyer:8103 \
                "mcp-$short:$(jq -r ".orgs[\"$org\"].mcp_port" "$PROFILES")" \
                "core-$short:$(jq -r ".orgs[\"$org\"].edge_port" "$PROFILES")" \
                "broker-$foreign:$fb_port" "airlock-$foreign:$fa_port" "core-$foreign:$fe_port"; do
    check_probe "$agent" "http://$target/healthz" down \
      "$agent -> $target NOT reachable (sandbox)"
  done
done

echo "== broker isolation (no broker-to-broker at L3) =="
BROKERS=$(jq -r '.orgs | to_entries[] | "broker-\(.value.short)"' "$PROFILES")
broker_list=($BROKERS)
for i in "${!broker_list[@]}"; do
  for j in "${!broker_list[@]}"; do
    [ "$i" -lt "$j" ] || continue
    a="${broker_list[$i]}"; b="${broker_list[$j]}"
  shared=$(comm -12 <(nets_of "$a") <(nets_of "$b") | joined)
    if [ -z "$shared" ]; then
      ok "$a and $b share no network"
    else
      bad "$a and $b share networks: {$shared}"
    fi
  done
done

echo "== broker control surface (own airlock only, shared plane reachable) =="
buyer_broker="broker-buyer"
check_probe "$buyer_broker" "http://mesh-registry:8100/healthz" up \
  "$buyer_broker -> mesh-registry reachable"
check_probe "$buyer_broker" "http://mesh-bus:8101/healthz" up \
  "$buyer_broker -> mesh-bus reachable"
check_probe "$buyer_broker" "http://broker-vendor-eu:8121/healthz" down \
  "$buyer_broker -> broker-vendor-eu NOT reachable (no broker-to-broker)"
check_probe "$buyer_broker" "http://airlock-vendor-eu:8120/healthz" down \
  "$buyer_broker -> airlock-vendor-eu NOT reachable (control transits the own airlock)"
check_probe "broker-vendor-eu" "http://broker-buyer:8080/healthz" down \
  "broker-vendor-eu -> broker-buyer NOT reachable (no broker-to-broker)"

echo "== HITL board ownership (the buyer org's approval plane) =="
hitl_nets="$(nets_of hitl-buyer | joined)"
if [ "$hitl_nets" = "superbp-org-buyer " ]; then
  ok "hitl-buyer networks = {superbp-org-buyer} (buyer org only)"
else
  bad "hitl-buyer networks = {$hitl_nets} (expected only superbp-org-buyer)"
fi
check_probe "approval-bridge" "http://hitl-buyer:8103/healthz" up \
  "approval-bridge -> hitl-buyer reachable (its only mesh client)"
check_probe "broker-vendor-eu" "http://hitl-buyer:8103/healthz" down \
  "broker-vendor-eu -> hitl-buyer NOT reachable (the board belongs to the buyer org)"
check_probe "mcp-vendor-apac" "http://hitl-buyer:8103/healthz" down \
  "mcp-vendor-apac -> hitl-buyer NOT reachable (the board belongs to the buyer org)"
check_probe "buyer-agent" "http://hitl-buyer:8103/healthz" down \
  "buyer-agent -> hitl-buyer NOT reachable (sandboxed; humans only, via the published port)"

echo "== control network (airlocks only) =="
control_members="$(members_of superbp-control | joined)"
expected_airlocks="$(jq -r '.orgs | to_entries[] | "airlock-\(.value.short)"' "$PROFILES" | grep . | sort -u | joined)"
if [ "$control_members" = "$expected_airlocks" ]; then
  ok "superbp-control members = {$control_members}"
else
  bad "superbp-control members = {$control_members} (expected {$expected_airlocks})"
fi

if [ "$FAILURES" -gt 0 ]; then
  echo "verify_topology.sh: $FAILURES check(s) FAILED" >&2
  exit 1
fi
echo "verify_topology.sh: sandbox + isolation topology verified"
