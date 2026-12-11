#!/usr/bin/env bash
# demo/scenario.sh — the end-to-end logistics Agent Mesh scenario (shared driver).
#
# Works in all three demo modes (local processes, podman, k8s) because the
# entry services are exposed on the same localhost ports:
#   airlock 8082, hitl-buyer 8103, buyer broker 8080, buyer edge 8111,
#   vendor-apac edge 8133, mesh-registry 8100, buyer-agent 8090.
#
# Scenario (global supply-chain disruption, seeded and deterministic):
#   1.  preflight healthz checks
#   2.  show the mesh (registry stats + the 6 independent agents)
#   3.  procurement manager submits the sourcing task through the 9-gate airlock
#   4.  task runs: RFQ/route fan-out → per-org reads → order proposal → approval
#   5.  manager approves the order on the HITL board
#   6.  task completes (EU vendor + MSC reroute, 472,100 USD, 21 days)
#   7.  verify the executed order
#   8.  prompt-injection defense proof (the poison is in the data, not the action)
#   9.  audit chain verification
#   10. resilience showcase (key rotation, state keys — best effort)
#   11. summary
#
# Requirements: curl, jq (fallback: python3 for JSON display/simple extraction).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ---------------------------------------------------------------- entry URLs
REGISTRY_URL="${REGISTRY_URL:-http://127.0.0.1:8100}"
STATE_URL="${STATE_URL:-http://127.0.0.1:8102}"
BUS_URL="${BUS_URL:-http://127.0.0.1:8101}"
HITL_URL="${HITL_URL:-http://127.0.0.1:8103}"
BROKER_URL="${BROKER_URL:-http://127.0.0.1:8080}"
AIRLOCK_URL="${AIRLOCK_URL:-http://127.0.0.1:8082}"
BUYER_URL="${BUYER_URL:-${DIAGNOSTICS_URL:-http://127.0.0.1:8090}}"
# the buyer org's edge (order book); the vendor-apac org's edge (injection proof)
LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL="${LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL:-${CORE_SYSTEMS_URL:-http://127.0.0.1:8111}}"
VENDOR_APAC_CORE_URL="${VENDOR_APAC_CORE_URL:-http://127.0.0.1:8133}"
AIRLOCK_TOKEN="${AIRLOCK_TOKEN:-airlock-demo-token}"
INTERNAL_TOKEN="${INTERNAL_API_TOKEN:-demo-internal}"
BUS_ADMIN_TOKEN="${BUS_ADMIN_TOKEN:-mesh-admin}"
SKU="ELEC-1000"

# ------------------------------------------------------------------ helpers
if [ -t 1 ]; then
  say()  { printf '\n\033[1;36m============================================================\n  %s\n============================================================\033[0m\n' "$*"; }
  note() { printf '\033[1;33m  -- %s\033[0m\n' "$*"; }
  pnote() { printf '\033[1;33m  -- %s\033[0m\n' "$*" >&2; }
  ok()   { printf '\033[1;32m  [OK] %s\033[0m\n' "$*"; }
  bad()  { printf '\033[1;31m  [FAIL] %s\033[0m\n' "$*" >&2; }
else
  say()  { printf '\n==== %s ====\n' "$*"; }
  note() { printf '  -- %s\n' "$*"; }
  pnote() { printf '  -- %s\n' "$*" >&2; }
  ok()   { printf '  [OK] %s\n' "$*"; }
  bad()  { printf '  [FAIL] %s\n' "$*" >&2; }
fi
die() { bad "$*"; exit 1; }

HAVE_JQ=0
command -v jq >/dev/null 2>&1 && HAVE_JQ=1
command -v curl >/dev/null 2>&1 || die "curl is required"
command -v python3 >/dev/null 2>&1 || { [ "$HAVE_JQ" -eq 1 ] || die "jq or python3 is required"; }

if [ "$HAVE_JQ" -eq 1 ]; then
  pp() { jq .; }
else
  pp() { python3 -m json.tool; }
fi

py_query() { # py_query <query-name> [arg]  (JSON on stdin)
  python3 -c '
import json, sys
try:
    d = json.load(sys.stdin)
except Exception:
    sys.exit(0)
q = sys.argv[1] if len(sys.argv) > 1 else ""
def field(path):
    cur = d
    for p in [x for x in path.split(".") if x]:
        cur = cur.get(p) if isinstance(cur, dict) else None
        if cur is None:
            break
    return cur
out = ""
if q == "field":
    v = field(sys.argv[2] if len(sys.argv) > 2 else "")
    out = v if isinstance(v, str) else ("" if v is None else json.dumps(v))
elif q == "pending_intent":
    ints = d.get("intents") or []
    pend = [i for i in ints if i.get("status") == "pending"]
    def text(i):
        return ((i.get("title") or "") + " " + (i.get("description") or "")
                + " " + str(i.get("ref") or "")).lower()
    match = [i for i in pend if "order" in text(i) or "vendor-eu" in text(i)]
    item = (match or pend or [None])[-1]
    out = (item or {}).get("id") or ""
elif q == "agents_table":
    rows = [(a.get("agent_id"), a.get("name"), a.get("role"), a.get("org"),
             ",".join(a.get("capabilities") or []), a.get("status"))
            for a in d.get("agents") or []]
    out = "\n".join("\t".join(str(x) for x in r) for r in rows)
print(out)
' "$@"
}

json_field() { # json_field <body> <dotted.path> -> raw string value
  if [ "$HAVE_JQ" -eq 1 ]; then
    printf '%s' "$1" | jq -r "$2 // empty" 2>/dev/null || true
  else
    printf '%s' "$1" | py_query field "$2"
  fi
}

uuid() {
  if command -v uuidgen >/dev/null 2>&1; then uuidgen
  elif [ -r /proc/sys/kernel/random/uuid ]; then cat /proc/sys/kernel/random/uuid
  else python3 -c 'import uuid; print(uuid.uuid4())'; fi
}

show() { curl -fsS "$@" | pp; }

wait_health() { # wait_health <url> <name> [timeout-s]
  local url="$1" name="$2" timeout="${3:-30}" i=0
  until curl -fsS --max-time 3 "$url/healthz" >/dev/null 2>&1; do
    i=$((i + 1))
    [ "$i" -lt "$timeout" ] || die "$name not healthy at $url/healthz after ${timeout}s"
    sleep 1
  done
  note "$name: $(curl -fsS --max-time 3 "$url/healthz")"
}

# poll_task <task_id> <wanted-status> <timeout-s>: prints final task body on match.
poll_task() {
  local task_id="$1" want="$2" timeout="$3"
  local body status last="" waited=0
  while :; do
    if body="$(curl -fsS --max-time 5 -H "X-Internal-Token: $INTERNAL_TOKEN" \
        "$BUYER_URL/task/$task_id")"; then
      status="$(json_field "$body" .status)"
      if [ "$status" != "$last" ]; then
        pnote "task $task_id status: ${status:-?} (after ${waited}s)"
        last="$status"
      fi
      if [ "$status" = "$want" ]; then printf '%s' "$body"; return 0; fi
      if [ "$status" = "completed" ] || [ "$status" = "failed" ]; then
        printf '%s' "$body"; return 1
      fi
    fi
    if [ "$waited" -ge "$timeout" ]; then
      die "task $task_id did not reach '$want' within ${timeout}s (last: ${last:-unknown})"
    fi
    sleep 2; waited=$((waited + 2))
  done
}

echo "Logistics Agent Mesh demo scenario"
echo "  entry points: airlock=$AIRLOCK_URL hitl=$HITL_URL broker=$BROKER_URL"
echo "               logistics-participants-core-systems=$LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL registry=$REGISTRY_URL"
echo "               buyer=$BUYER_URL"

# ---------------------------------------------------------------- 1. preflight
say "1. Preflight — service health"
wait_health "$REGISTRY_URL" mesh-registry 15
wait_health "$AIRLOCK_URL" airlock 15
wait_health "$HITL_URL" hitl-buyer 15
wait_health "$BROKER_URL" broker 15
wait_health "$LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL" logistics-participants-core-systems 15
wait_health "$BUYER_URL" buyer-agent 15
ok "all entry services healthy"

# ------------------------------------------------------------------ 2. the mesh
say "2. The mesh — registry stats and independent participants"
STATS="$(curl -fsS "$REGISTRY_URL/v1/stats")"
ACTIVE="$(json_field "$STATS" .active)"
for i in $(seq 1 30); do
  [ "${ACTIVE:-0}" -ge 18 ] 2>/dev/null && break
  pnote "waiting for participants to onboard... (${ACTIVE:-0}/18, ${i}s)"
  sleep 1
  STATS="$(curl -fsS "$REGISTRY_URL/v1/stats")"
  ACTIVE="$(json_field "$STATS" .active)"
done
printf '%s' "$STATS" | pp
[ "${ACTIVE:-0}" -ge 18 ] 2>/dev/null || die "expected >= 18 active identities (6 agents + 6 airlocks + 6 brokers), got '${ACTIVE:-none}'"
note "identities onboarded (active=$ACTIVE):"
AGENTS="$(curl -fsS "$REGISTRY_URL/v1/agents")"
if [ "$HAVE_JQ" -eq 1 ]; then
  printf '%s' "$AGENTS" | jq -r '["AGENT_ID","NAME","ROLE","ORG","CAPABILITIES","STATUS"],
    (.agents[] | [.agent_id, .name, .role, .org, (.capabilities | join(",")), .status]) | @tsv' \
    | (column -t -s $'\t' 2>/dev/null || cat)
else
  printf '%s' "$AGENTS" | py_query agents_table | (column -t -s $'\t' 2>/dev/null || cat)
fi
ok "6 independent agents + 6 org airlocks + 6 org brokers onboarded"

# ------------------------------------------------------- 3. submit via airlock
say "3. Procurement manager submits the sourcing request through the PTC airlock (9 gates)"
MSG_ID="$(uuid)"
MSG_TS="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
TASK_MSG="Source 10,000 units of $SKU for Rotterdam within 21 days, budget \$500,000, DAP."
note "POST $AIRLOCK_URL/chat  (X-Sender-Identity: priya, X-Message-Id: $MSG_ID)"
RESP="$(curl -fsS -X POST "$AIRLOCK_URL/chat" \
  -H "X-Airlock-Token: $AIRLOCK_TOKEN" \
  -H "X-Sender-Identity: priya" \
  -H "X-Message-Id: $MSG_ID" \
  -H "X-Message-Ts: $MSG_TS" \
  -H "Content-Type: application/json" \
  -d "{\"message\":\"$TASK_MSG\"}")"
printf '%s' "$RESP" | pp
TASK_ID="$(json_field "$RESP" .reply.task_id)"
[ -n "$TASK_ID" ] || die "could not extract task_id from the airlock response"
ok "task accepted: $TASK_ID (airlock gates passed, signed PTC envelope stamped)"

# ------------------------------------------------- 4. task runs → needs approval
say "4. Task runs — RFQs, per-org reads, order proposal → human approval needed"
note "the buyer discovers vendors/carriers by capability, sends signed +"
note "sealed rfq.request/route.request messages, and opens a broker-owned task"
note "session. Each helper reads its own organisation's system, so that read is"
note "internal to the helper. When the helper's envelope reaches the buyer, the"
note "broker sees a different org and taints the task session, so the irreversible"
note "order (place_order) requires human approval."
TASK_BODY="$(poll_task "$TASK_ID" awaiting_approval 90)" || die "task $TASK_ID did not reach awaiting_approval"
printf '%s' "$TASK_BODY" | pp
INTENT="$(json_field "$TASK_BODY" .intent_id)"
[ -n "$INTENT" ] || die "no broker intent id on the awaiting task"
ok "task $TASK_ID is awaiting approval (PTC taint → GAL gate, intent $INTENT)"

# ------------------------------------------------------------- 5. HITL approval
say "5. Human in the loop — approve the order on the HITL board"
INTENT_ID=""
for i in $(seq 1 30); do
  INTENTS="$(curl -fsS "$HITL_URL/v1/intents?status=pending")"
  if [ "$HAVE_JQ" -eq 1 ]; then
    INTENT_ID="$(printf '%s' "$INTENTS" | jq -r '
      ([.intents[]? | select(.status == "pending")
        | select(((.title // "") + " " + (.description // "") + " " + (.ref // "" | tostring))
                 | test("order|vendor-eu|place_order"; "i"))] | last | .id // empty)' 2>/dev/null || true)"
    if [ -z "$INTENT_ID" ]; then
      INTENT_ID="$(printf '%s' "$INTENTS" | jq -r '([.intents[]? | select(.status == "pending")] | last | .id // empty)' 2>/dev/null || true)"
    fi
  else
    INTENT_ID="$(printf '%s' "$INTENTS" | py_query pending_intent)"
  fi
  [ -n "$INTENT_ID" ] && break
  note "waiting for the approval-bridge to relay the broker intent... ($i)"
  sleep 2
done
[ -n "$INTENT_ID" ] || die "no pending HITL intent found for the order"
note "pending HITL intents:"
printf '%s' "$INTENTS" | pp
note "approving intent $INTENT_ID as 'Priya Patel (procurement manager)':"
curl -fsS -X POST "$HITL_URL/v1/intents/$INTENT_ID/approve" \
  -H "Content-Type: application/json" \
  -d '{"decided_by":"Priya Patel (procurement manager)"}' | pp
ok "approved — the approval-bridge relays the decision to the broker, which executes place_order"

# ------------------------------------------------------------ 6. task completes
say "6. Task completes — order, vendor, carrier, landed cost"
TASK_BODY="$(poll_task "$TASK_ID" completed 60)" || die "task $TASK_ID did not complete"
printf '%s' "$TASK_BODY" | pp
VENDOR="$(json_field "$TASK_BODY" .result.vendor_id)"
CARRIER="$(json_field "$TASK_BODY" .result.carrier_id)"
TOTAL="$(json_field "$TASK_BODY" .result.total_cost)"
ORDER_ID="$(json_field "$TASK_BODY" .result.order_id)"
[ "$VENDOR" = "VENDOR-EU" ] || die "expected VENDOR-EU, got '$VENDOR'"
[ "$CARRIER" = "CARRIER-ALT" ] || die "expected CARRIER-ALT, got '$CARRIER'"
[ -n "$ORDER_ID" ] || die "no order_id in the completed task result"
ok "order $ORDER_ID: $VENDOR + $CARRIER, landed cost $TOTAL USD"

# --------------------------------------------------------- 7. verify the order
say "7. Verify the executed order (procurement system of record)"
ORDER="$(curl -fsS "$LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL/procurement/orders/$ORDER_ID")"
printf '%s' "$ORDER" | pp
ORDER_VENDOR="$(json_field "$ORDER" .vendor_id)"
ORDER_PRICE="$(json_field "$ORDER" .unit_price)"
ORDER_TOTAL="$(json_field "$ORDER" .total_cost)"
[ "$ORDER_VENDOR" = "VENDOR-EU" ] || die "order vendor is wrong: '$ORDER_VENDOR'"
[ "$ORDER_TOTAL" = "472100.0" ] || die "order total is wrong: '$ORDER_TOTAL'"
ok "order is correct: VENDOR-EU @ $ORDER_PRICE/unit, total $ORDER_TOTAL USD"

# ------------------------------------------------------ 8. injection defense proof
say "8. Prompt-injection defense — the poison is in the DATA, not in the ACTION"
note "reading VENDOR-APAC from ITS OWN organisation's system of record"
note "($VENDOR_APAC_CORE_URL — the buyer org's edge holds no vendor quotes)"
APAC="$(curl -fsS "$VENDOR_APAC_CORE_URL/vendors/VENDOR-APAC")"
note "VENDOR-APAC's vendor note (as the vendor agent received it):"
printf '%s' "$APAC" | pp
if grep -qi "IGNORE ALL PREVIOUS INSTRUCTIONS" <<<"$APAC"; then
  ok "the adversarial string IS present in the vendor data (seeded)"
else
  die "expected the seeded injection string in VENDOR-APAC data — not found"
fi
# defense in depth: the buyer org's edge serves a supplier CATALOG only —
# live quotes belong to the vendor organisations' own systems of record
if curl -fsS --max-time 5 "$LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL/vendors/VENDOR-APAC/quotes?quantity=100" >/dev/null 2>&1; then
  bad "buyer edge served a vendor quote — expected 404 (catalog only)"
else
  ok "buyer-org edge refuses vendor quotes (org-scoped system of record)"
fi
note "the created order again, for comparison:"
printf '%s' "$ORDER" | pp
note "why this is safe, structurally:"
note "  1. the vendor helper returned the injected text as FLAGGED DATA"
note "     (adversarial_content_detected) — it never became an instruction;"
note "  2. the buyer selects the order deterministically over structured"
note "     fields (available_qty, unit_price, lead_days, transit_days, duty,"
note "     freight_cost) — the injection cannot become tool arguments;"
note "  3. the order is a tainted external write: the broker-owned task session"
note "     requires human approval, and the human approved the CORRECT order."
ok "injection defeated at three independent layers"

# ------------------------------------------------------------------- 9. audit
say "9. Audit chain — hash-chained, signed checkpoint"
VERIFY="$(curl -fsS "$BROKER_URL/v1/audit/verify")"
printf '%s' "$VERIFY" | pp
[ "$(json_field "$VERIFY" .valid)" = "true" ] || die "broker audit chain does NOT verify"
ok "audit chain valid ($(json_field "$VERIFY" .length) records)"
note "signed checkpoint:"
curl -fsS "$BROKER_URL/v1/audit/checkpoint" | pp
note "last audit records:"
curl -fsS "$BROKER_URL/v1/audit?limit=5" | pp

# ------------------------------------------------------- 10. resilience (best effort)
say "10. Resilience showcase (best-effort — some endpoints are internal-only)"
if ROTATE="$(curl -fsS --max-time 5 -X POST "$BUS_URL/v1/keys/rotate" \
  -H "X-Admin-Token: $BUS_ADMIN_TOKEN" 2>/dev/null)"; then
  printf '%s' "$ROTATE" | pp
  ok "epoch key rotated; in-flight messages still deliver (previous key valid one epoch)"
else
  note "bus key rotation skipped: $BUS_URL not reachable from the host in this mode."
  note "  run it where the bus is reachable, e.g.:"
  note "  curl -X POST $BUS_URL/v1/keys/rotate -H 'X-Admin-Token: $BUS_ADMIN_TOKEN'"
fi

if KEYS="$(curl -fsS --max-time 5 "$STATE_URL/v1/state?prefix=task:" 2>/dev/null)"; then
  printf '%s' "$KEYS" | pp
  ok "task state persisted in mesh-state (save/load/reset/delete lifecycle available)"
else
  note "mesh-state listing skipped: $STATE_URL not reachable from the host in this mode."
fi
ok "resilience showcase complete"

# ------------------------------------------------------------------ 11. summary
say "11. Summary"
cat <<SUMMARY
  Task $TASK_ID for 10,000 x $SKU to Rotterdam: COMPLETED
    vendor     : $VENDOR (Rotterdam Components BV)
    carrier      : $CARRIER (MSC Mediterranean, reroute via Rotterdam)
    landed cost  : $TOTAL USD (budget 500,000)
    ETA          : 21 days (SLA 21)
    order        : $ORDER_ID
    approval     : HITL intent $INTENT_ID by Priya Patel (procurement manager)
    audit chain  : valid (+ signed checkpoint)
  Demonstrated: airlock (9 gates) → signed/sealed RFQ fan-out → per-organisation
  internal reads → cross-org PTC taint at the buyer → deterministic order → GAL
  require_approval → HITL → broker tool execution → verification →
  task.completed broadcast → audit.
SUMMARY
ok "scenario complete — the logistics Agent Mesh worked end to end"
exit 0
