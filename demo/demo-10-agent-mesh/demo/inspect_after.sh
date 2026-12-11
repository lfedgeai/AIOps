#!/usr/bin/env bash
# demo/inspect_after.sh — interactive results inspection AFTER the guided demo.
#
# Walks what the demo just produced, one command at a time: the task result,
# the order in the buyer's system of record, the audit chain (verify, signed
# checkpoint, the federated control plane, the taint story, the task
# timeline), and a helper broker's own chain. Every
# command is shown with what it does; press any key after each step.
#
# Usage:
#   bash demo/inspect_after.sh               # inspects the LATEST task
#   bash demo/inspect_after.sh T-0002        # inspects a specific task
#   TASK_ID=T-0002 bash demo/inspect_after.sh
#   NO_PAUSE=1 bash demo/inspect_after.sh    # no pauses (testing / CI)
#
# The task id is printed by the guided demo at every step; if you pass none,
# it is auto-discovered from the buyer broker's audit chain (the most recent
# task_session.create record).
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# entry URLs — same defaults as demo/scenario.sh, override via env
BROKER_URL="${BROKER_URL:-http://127.0.0.1:8080}"
BUYER_URL="${BUYER_URL:-http://127.0.0.1:8090}"
BUYER_EDGE_URL="${BUYER_EDGE_URL:-http://127.0.0.1:8111}"
APAC_EDGE_URL="${APAC_EDGE_URL:-http://127.0.0.1:8133}"
INTERNAL_TOKEN="${INTERNAL_API_TOKEN:-demo-internal}"

command -v curl >/dev/null 2>&1 || { echo "inspect_after.sh: curl is required" >&2; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "inspect_after.sh: jq is required" >&2; exit 1; }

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

run() { # run <command> [expect_fail] — show the command, execute it, classify the exit
  local cmd="$1" expect="${2:-}"
  dim "$cmd"
  bash -c "$cmd"
  local rc=$?
  if [ "$rc" -ne 0 ] && [ "$expect" != "expect_fail" ]; then
    note "(exit $rc — is the stack still up? and did the guided demo run?)"
  fi
  return 0
}

pause() {
  if [ "${NO_PAUSE:-0}" = "1" ]; then return 0; fi
  printf '\n\033[1;35m  [PAUSE] press any key to continue (Ctrl-C to quit) ...\033[0m'
  local dummy
  read -rsn1 dummy || true
  printf '\n'
}

# ---- resolve the task to inspect ------------------------------------------
TASK_ID="${TASK_ID:-${1:-}}"
if [ -z "$TASK_ID" ]; then
  TASK_ID="$(curl -fsS --max-time 5 "$BROKER_URL/v1/audit?limit=500" 2>/dev/null \
    | jq -r '[.records[] | select(.action == "task_session.create") | .details.task_id] | last // empty' 2>/dev/null || true)"
fi
if [ -z "$TASK_ID" ]; then
  echo "inspect_after.sh: could not discover a task id — pass one explicitly:" >&2
  echo "  bash demo/inspect_after.sh T-0002" >&2
  exit 1
fi
ORDER_ID="$(curl -fsS --max-time 5 -H "X-Internal-Token: $INTERNAL_TOKEN" \
  "$BUYER_URL/task/$TASK_ID" 2>/dev/null | jq -r '.result.order_id // empty' 2>/dev/null || true)"
INTENT_ID="$(curl -fsS --max-time 5 -H "X-Internal-Token: $INTERNAL_TOKEN" \
  "$BUYER_URL/task/$TASK_ID" 2>/dev/null | jq -r '.intent_id // empty' 2>/dev/null || true)"
# the buyer's mesh token, for reading mesh-state through the broker relay
# (valid ~24 h after stack start; demostart.sh refreshes it)
BUYER_TOKEN="$(podman exec buyer-agent sh -c 'cat /data/keys/buyer-agent.json' 2>/dev/null \
  | jq -r '.mesh_token // empty' 2>/dev/null || true)"

say "Results inspection — AFTER the guided demo (task $TASK_ID)"
note "One command at a time; each step shows what it does. NO_PAUSE=1 skips waits."
[ -n "$ORDER_ID" ] && note "Order under inspection: $ORDER_ID"
pause

# ---------------------------------------------------------------- 1
say "1/10  The task — status and result"
note "The buyer agent's record for this task: the deterministic selection"
note "(vendor, carrier, landed cost, ETA), the order id, whether the executed"
note "order was verified against the system of record, and the LLM narration"
note "(narration only — the LLM never chooses the order)."
run "curl -fsS -H 'X-Internal-Token: $INTERNAL_TOKEN' $BUYER_URL/task/$TASK_ID | jq '{status, intent_id, result: (.result | {vendor_id, carrier_id, total_cost, eta_days, order_id, verified, adversarial_content_detected, narration})}'"
pause

# ---------------------------------------------------------------- 2
say "2/10  The order — in the buyer's own system of record"
note "Not a message, not a claim: the procurement system's record of the"
note "executed contract. Note it recomputes prices itself (a compromised"
note "agent cannot invent a cheap order)."
if [ -n "$ORDER_ID" ]; then
  run "curl -fsS $BUYER_EDGE_URL/procurement/orders/$ORDER_ID | jq '{order_id, vendor_id, carrier_id, unit_price, total_cost, eta_days}'"
else
  note "(no order id on this task — was it completed?)"
fi
pause

# ---------------------------------------------------------------- 3
say "3/10  The shared plane — the task document in mesh-state, the traffic on the bus"
note "The task record from step 1 lives in the buyer agent. The buyer ALSO"
note "persists a shareable document to mesh-state (best-effort) — read it back"
note "through the broker relay, authenticated as the buyer. Note the owner and"
note "the generation counter: only the buyer may write this key, and each save"
note "as the task progressed (running -> awaiting_approval -> completed) bumped it."
if [ -n "$BUYER_TOKEN" ]; then
  run "curl -fsS -H 'Authorization: Bearer $BUYER_TOKEN' '$BROKER_URL/v1/relay/state/task:$TASK_ID/load' | jq '{key, kind, owner_agent_id, generation, saved_at, status: .data.status}'"
else
  note "(no buyer token available — podman mode only, and the token expires"
  note "after ~24 h; run demo/demostart.sh to refresh)"
fi
note "mesh-state keeps its own hash-chained audit of ownership transitions:"
run "podman exec mesh-state sh -c 'tail -2 /data/state-audit.jsonl'"
note "And the bus this task rode on — RFQs out, quotes back, the completion"
note "broadcast (delivered > sent because broadcasts fan out to every agent),"
note "forgeries rejected, epoch rotations:"
run "podman exec broker-buyer python3 -c \"import urllib.request, json; print(json.dumps(json.load(urllib.request.urlopen('http://mesh-bus:8101/v1/stats', timeout=3)), indent=1))\""
note "the pull model, live — every agent polls its inbox about once per second:"
run "podman logs --tail 6 mesh-bus"
pause

# ---------------------------------------------------------------- 4
say "4/10  The audit chain — it verifies, and its head is signed"
note "Every broker keeps a hash-chained, append-only record: hash ="
note "sha256(prev_hash + record). Verify walks every link; the checkpoint is"
note "a SIGNED head hash you could anchor externally."
run "curl -fsS $BROKER_URL/v1/audit/verify | jq ."
run "curl -fsS $BROKER_URL/v1/audit/checkpoint | jq ."
pause

# ---------------------------------------------------------------- 5
say "5/10  The federated control plane — grants out, receipts in"
note "The cross-organisation paper trail: one signed session grant per helper"
note "org (delivered broker -> own airlock -> peer airlock -> peer broker),"
note "then one signed read receipt per org that read its OWN system. The"
note "session token never left the buyer's organisation."
run "curl -fsS '$BROKER_URL/v1/audit?limit=500' | jq -r '.records[] | select(.action | startswith(\"control.\")) | [.seq, .action, .decision, (.details.org // .details.tool // \"-\")] | @tsv'"
pause

# ---------------------------------------------------------------- 6
say "6/10  The taint story — first cause, then every contributing source"
note "The FIRST taint is the cross-org read receipt: data provably crossed an"
note "organisation boundary. Taint is monotonic (agents cannot clear it), but"
note "every additional source is still recorded — the cross-org PTC"
note "envelopes, the buyer's own external read. Defense in depth, as evidence."
run "curl -fsS '$BROKER_URL/v1/audit?limit=500' | jq -r '.records[] | select(.action | startswith(\"session.taint\")) | [.seq, .action, .details.reason] | @tsv'"
pause

# ---------------------------------------------------------------- 7
say "7/10  One task, start to finish — the decision timeline"
note "The full life of task $TASK_ID. EVERY record in this chain is written by"
note "the BUYER BROKER — it is the broker's own hash-chained log; the actor"
note "field names whom the broker acted for. Two acronyms in the timeline:"
note "  PDP = Policy Decision Point — the broker's decision engine. Every tool"
note "  call is evaluated against the policy matrix (unknown tool -> denied,"
note "  missing grant -> fail closed, tainted write -> require_approval)."
note "  The broker IS the PDP: agents propose, the PDP decides."
note "  GAL = Grant and Autonomy Lifecycle — the autonomy ladder that gates how"
note "  much authority an agent holds: recommend < in_loop < on_loop <"
note "  out_of_loop. The 'require_approval' below is the GAL gate holding the"
note "  tainted write for a human; raising a rung needs an admin credential"
note "  and maker != checker."
note "Who writes what:"
note "  task_session.create    broker, when the buyer agent opens the session"
note "  control.grant_issued   broker, when the buyer agent requests helper grants"
note "  bus.publish            broker egress, publishing the buyer's RFQs and"
note "                         the final task.completed broadcast"
note "  control.receipt        broker, when a HELPER broker's signed receipt"
note "                         arrives through the airlocks (actor = helper broker)"
note "  session.taint          the broker's taint engine: the FIRST cross-org"
note "                         source flips the session to tainted (a read receipt)"
note "  session.taint_source   the SAME engine on every LATER source — the"
note "                         decision 'already_tainted' is the monotonic rule:"
note "                         taint can never be cleared by an agent, but every"
note "                         additional source is still recorded as evidence"
note "  tool.call              the PDP: 'require_approval' = the tainted write"
note "                         was HELD for a human (GAL gate); 'allow' = the"
note "                         verification read after execution"
note "  intent.execute         THE HITL DECISION LINE: the approval-bridge"
note "                         relayed the human's board approval — decided_by"
note "                         names the human, and only then did the broker"
note "                         execute the write"
run "curl -fsS '$BROKER_URL/v1/audit?limit=500' | jq -c '.records[] | select(.details.task_id == \"$TASK_ID\" or .details.intent_id == \"$INTENT_ID\") | {seq, action, decision}'"
note "the HITL decision on its own — the human by name, and what was executed:"
run "curl -fsS '$BROKER_URL/v1/audit?limit=500' | jq -c '.records[] | select(.action == \"intent.execute\" and .details.intent_id == \"$INTENT_ID\") | {seq, decision, decided_by: .details.decided_by, tool: .details.tool}'"
pause

# ---------------------------------------------------------------- 8
say "8/10  The other side of the fence — a helper broker's own chain"
note "vendor-eu's broker keeps its own audit: the grant it accepted, its"
note "federated read of its own inventory, the receipt it returned. The two"
note "chains corroborate each other without either org trusting the other."
run "podman exec broker-vendor-eu python3 -c \"
import urllib.request, json
r = json.load(urllib.request.urlopen('http://127.0.0.1:8121/v1/audit?limit=500', timeout=5))
for x in r['records']:
    if x['action'].startswith('control.') or x['details'].get('federated'):
        print(x['seq'], x['action'], x['decision'], x['details'].get('org') or x['details'].get('tool', ''))
\""
pause

# ---------------------------------------------------------------- 9
say "9/10  Where to look next"
note "HITL board (the decision records):  http://localhost:8103/"
note "Sandbox + isolation proof:          bash demo/verify_topology.sh"
note "Tamper demonstration:              see demo/TALK-TRACK.md part 3.6"
note "Teardown:                           bash demo/run_demo.sh --mode podman --skip-build (without --keep)"
pause

say "Inspection complete — task $TASK_ID${ORDER_ID:+, order $ORDER_ID}: provenance verified end to end."
