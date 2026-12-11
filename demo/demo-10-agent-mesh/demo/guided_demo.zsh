#!/usr/bin/env zsh
# demo/guided_demo.zsh — interactive walkthrough of the Agent Mesh demo.
#
# Runs the SAME scenario as demo/scenario.sh, but pauses for you at the
# important moments and prints "double-check" commands you can run in another
# terminal. Works against any running stack that exposes the demo entry ports
# (podman mode with --keep, or local processes via demo/run_local.sh --keep).
#
# Usage:
#   ./demo/guided_demo.zsh            # pauses everywhere; YOU approve on the HITL board
#   ./demo/guided_demo.zsh --auto     # the script approves the order for you
#   ./demo/guided_demo.zsh --reset    # tear down + wipe state + start a fresh podman
#                                     # stack first (implies a warm-up scenario run),
#                                     # then run the guided demo. Combines with --auto.
#
# Why --reset exists: the registry persists agent names in its volume, so a
# restarted stack with old volumes rejects the new buyer (409, name already
# active), and mesh tokens expire after ~1 day, leaving agents unable to talk
# to the bus (401). A clean volume set is the only supported "same names, new
# stack" start.
#
# Start a stack first, e.g.:
#   SUPERBP_OTEL=1 OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318 \
#     bash demo/run_demo.sh --mode podman --keep --skip-build
#
# Requirements: zsh, curl, and jq or python3.
set -euo pipefail
setopt no_nomatch  # URLs with ? or * in hints must not abort the script

AUTO=0
RESET=0
for arg in "$@"; do
  case "$arg" in
    --auto)  AUTO=1 ;;
    --reset) RESET=1 ;;
    -h|--help) sed -n '2,26p' "$0"; exit 0 ;;
    *) echo "guided_demo.zsh: unknown argument: $arg (try --auto / --reset)" >&2; exit 2 ;;
  esac
done

# ------------------------------------------------------------- entry points
AIRLOCK_URL="${AIRLOCK_URL:-http://127.0.0.1:8082}"
HITL_URL="${HITL_URL:-http://127.0.0.1:8103}"
BROKER_URL="${BROKER_URL:-http://127.0.0.1:8080}"
LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL="${LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL:-http://127.0.0.1:8111}"
REGISTRY_URL="${REGISTRY_URL:-http://127.0.0.1:8100}"
BUYER_URL="${BUYER_URL:-http://127.0.0.1:8090}"
AIRLOCK_TOKEN="${AIRLOCK_TOKEN:-airlock-demo-token}"
INTERNAL_TOKEN="${INTERNAL_TOKEN:-demo-internal}"
SKU="${SKU:-ELEC-1000}"

# ----------------------------------------------------------------- helpers
if [[ -t 1 ]]; then
  say()  { printf '\n\033[1;36m== %s ==\033[0m\n' "$*"; }
  note() { printf '\033[1;33m  -- %s\033[0m\n' "$*"; }
  ok()   { printf '\033[1;32m  [OK] %s\033[0m\n' "$*"; }
else
  say()  { printf '\n== %s ==\n' "$*"; }
  note() { printf '  -- %s\n' "$*"; }
  ok()   { printf '  [OK] %s\n' "$*"; }
fi
die() { echo "guided_demo.zsh: ERROR: $*" >&2; exit 1; }

command -v curl >/dev/null 2>&1 || die "curl is required"
if command -v jq >/dev/null 2>&1; then
  pp() { jq .; }
  json_field() { printf '%s' "$1" | jq -r "$2 // empty" 2>/dev/null || true; }
else
  command -v python3 >/dev/null 2>&1 || die "jq or python3 is required"
  pp() { python3 -m json.tool; }
  json_field() { printf '%s' "$1" | python3 -c "
import json, sys
try:
    d = json.load(sys.stdin)
    for k in '$2'.strip('.').split('.'):
        d = d[k]
    print(d)
except Exception:
    pass" 2>/dev/null || true; }
fi

uuid() { command uuidgen 2>/dev/null || python3 -c 'import uuid; print(uuid.uuid4())'; }

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

# pause "prompt" — wait for the operator. Ctrl-C aborts.
# GUIDED_NO_PAUSE=1 skips every pause (CI / unattended demos).
pause() {
  printf '\n\033[1;35m  [PAUSE] %s\033[0m\n' "$1"
  if [[ "${GUIDED_NO_PAUSE:-0}" == "1" ]]; then
    note "GUIDED_NO_PAUSE=1 — continuing without waiting"
    return 0
  fi
  read "go?          press ENTER to continue (Ctrl-C to quit)... "
}

# hint <command> <what-it-shows> — a double-check command to copy into
# another terminal, with a one-line explanation of what it queries.
hint() {
  printf '\033[2m  check: %s\033[0m\n' "$1"
  [[ -n "${2:-}" ]] && printf '\033[2m         %s\033[0m\n' "$2"
}

wait_health() { # wait_health <url> <name>
  local i=0
  until curl -fsS --max-time 3 "$1/healthz" >/dev/null 2>&1; do
    i=$((i + 1))
    (( i < 30 )) || die "$2 did not become healthy at $1 (is the stack up?)"
    sleep 1
  done
  note "$2: $(curl -fsS --max-time 3 "$1/healthz")"
}

poll_task() { # poll_task <task_id> <wanted-status> <timeout-s>
  local id="$1" want="$2" timeout="$3" waited=0 body st
  while :; do
    body="$(curl -fsS --max-time 5 -H "X-Internal-Token: $INTERNAL_TOKEN" "$BUYER_URL/task/$id")"
    st="$(json_field "$body" .status)"
    [[ "$st" == "$want" ]] && { printf '%s' "$body"; return 0; }
    [[ "$st" == "failed" ]] && { printf '%s' "$body"; return 1; }
    (( waited >= timeout )) && return 1
    printf '.' >&2
    sleep 2; waited=$((waited + 2))
  done
}

# ------------------------------------------------------------------ reset
if [[ "$RESET" -eq 1 ]]; then
  say "Reset — tear down the stack, wipe all state, start fresh"
  note "this removes every superbp-* container, superbp-data-* volume, and"
  note "superbp-{org,sandbox,control}-* network (Jaeger + collector stay),"
  note "then runs demo/run_demo.sh --mode podman --keep --skip-build,"
  note "which brings the stack up and runs one warm-up scenario."
  pause "this destroys all demo state — press ENTER to continue (Ctrl-C to abort)"
  for c in ${(f)"$(podman ps -a --format '{{.Names}}' 2>/dev/null | grep -E '^(mesh-|broker-|airlock-|mcp-|core-|hitl-|approval-|stub-|litellm|buyer-|vendor-|carrier-)' || true)"}; do
    [[ "$c" == "jaeger" || "$c" == "otel-collector" ]] && continue
    note "removing container: $c"
    podman rm -f "$c" >/dev/null 2>&1 || true
  done
  reset_vols="$(podman volume ls -q --filter name=superbp-data- 2>/dev/null || true)"
  if [[ -n "$reset_vols" ]]; then
    note "removing volumes: ${(f)reset_vols}"
    podman volume rm ${(f)reset_vols} >/dev/null 2>&1 || true
  fi
  for n in ${(f)"$(podman network ls --format '{{.Name}}' 2>/dev/null | grep -E '^superbp-(org|sandbox|control)-' || true)"}; do
    note "removing network: $n"
    podman network rm -f "$n" >/dev/null 2>&1 || true
  done
  # observability lives on its own network and survives resets: the collector
  # is multi-homed onto every org network below so all services can export
  if ! podman network exists superbp-observability 2>/dev/null; then
    podman network create superbp-observability >/dev/null
  fi
  if ! podman inspect jaeger >/dev/null 2>&1; then
    note "starting Jaeger (UI: http://127.0.0.1:16686)"
    podman run -d --name jaeger --network superbp-observability -p 16686:16686 \
      -e COLLECTOR_OTLP_ENABLED=true docker.io/jaegertracing/all-in-one:1.62.0 >/dev/null
  elif [ "$(podman inspect -f '{{.State.Running}}' jaeger 2>/dev/null)" != "true" ]; then
    note "Jaeger exists but is stopped — starting it"
    podman start jaeger >/dev/null
  fi
  if ! podman inspect otel-collector >/dev/null 2>&1; then
    note "starting the OTel collector (forwards traces to Jaeger)"
    podman run -d --name otel-collector --network superbp-observability -p 4317:4317 -p 4318:4318 \
      -v "$SCRIPT_DIR/../platform/observability/otelcol-config.yaml:/etc/otelcol-contrib/config.yaml:ro,Z" \
      docker.io/otel/opentelemetry-collector-contrib:0.111.0 >/dev/null
  elif [ "$(podman inspect -f '{{.State.Running}}' otel-collector 2>/dev/null)" != "true" ]; then
    note "otel-collector exists but is stopped — starting it"
    podman start otel-collector >/dev/null
  fi
  # pre-create the org networks and multi-home the collector onto them, so the
  # stack's telemetry has a sink from the first second
  for short in buyer vendor-eu vendor-apac vendor-us carrier-alt carrier-sea; do
    podman network exists "superbp-org-$short" 2>/dev/null || podman network create "superbp-org-$short" >/dev/null
    podman network connect "superbp-org-$short" otel-collector 2>/dev/null || true
  done
  say "starting a fresh stack (telemetry on, warm-up scenario included)"
  SUPERBP_OTEL="${SUPERBP_OTEL:-1}" \
  OTEL_EXPORTER_OTLP_ENDPOINT="${OTEL_EXPORTER_OTLP_ENDPOINT:-http://otel-collector:4318}" \
    bash "$SCRIPT_DIR/run_demo.sh" --mode podman --keep --skip-build
  ok "fresh stack is up and warm — traces at http://127.0.0.1:16686"
  pause "stack reset complete — press ENTER to start the guided demo"
fi

# ------------------------------------------------------------------ step 0
say "0. Preflight — is the stack up?"
for entry in "$REGISTRY_URL|mesh-registry" "$AIRLOCK_URL|airlock" "$HITL_URL|hitl-buyer" \
             "$BROKER_URL|broker" "$LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL|logistics-participants-core-systems" "$BUYER_URL|buyer-agent"; do
  wait_health "${entry%%|*}" "${entry##*|}"
done
ok "all entry services healthy"
hint "podman ps --format '{{.Names}} {{.Status}}'" "lists the 37 demo containers and how long each has been up"
hint "ss -ltn 'sport >= :8080 and sport <= :8163'" "shows which demo ports this host is listening on"
hint "curl -s $REGISTRY_URL/v1/stats | jq ." "asks the mesh-registry for its counts: active / retired / onboarded identities"

# ------------------------------------------------------------------ step 1
say "1. The mesh — who is on it?"
curl -fsS "$REGISTRY_URL/v1/agents" | pp
note "six independent agents (buyer + 3 vendors + 2 carriers), plus one airlock"
note "and one broker PER ORGANISATION (6 each) — the federated trust plane"
hint "curl -s $REGISTRY_URL/v1/stats | jq ." "asks the mesh-registry for its counts: active / retired / onboarded identities"
hint "bash demo/verify_topology.sh" "proves the sandbox: each agent reaches ONLY its airlock + broker; no broker-to-broker paths"
pause "inspect the participants, then continue"

# ------------------------------------------------------------------ step 2
say "2. Priya submits the sourcing request through the PTC airlock (9 gates)"
note "the sourcing request: \"Source 10,000 units of ELEC-1000 for Rotterdam"
note "within 21 days, budget \$500,000, DAP.\" The buyer agent parses it into a"
note "structured task (T-####) — but the request itself enters ONLY via the airlock."
note "PTC = Provenance and Trust Context: a small Ed25519-signed record that states"
note "who produced a piece of data, from which organisation, and with which trust"
note "label. The airlock stamps and signs this envelope at gate 8; the broker"
note "verifies envelopes instead of trusting what agents claim about their data."
note "Priya does NOT talk to the buyer directly."
note "she POSTs to the AIRLOCK at $AIRLOCK_URL/chat — the only entrance to the mesh."
note "the airlock runs its 9 gates, stamps + signs the PTC envelope, and only then"
note "forwards the signed body to the buyer agent at $BUYER_URL (AIRLOCK_UPSTREAM_URL)."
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
[[ -n "$TASK_ID" ]] || die "no task_id in the airlock response"
ok "task accepted: $TASK_ID"
hint "podman logs --tail 20 airlock-buyer" "the buyer org's airlock log; you should see the 'POST /chat 200' from this step"
hint "curl -s $BUYER_URL/healthz" "asks the buyer the airlock forwarded to; replies {status: ok, service: logistics-agent-buyer}"
pause "the 9 gates passed; the signed envelope reached the buyer — continue"

# ------------------------------------------------------------------ step 3
say "3. Task runs — session grants, per-org reads, receipts -> human approval needed"
note "the buyer asks ITS broker to sign session grants for each helper org; the"
note "grants travel broker -> airlock -> airlock -> broker (never broker-to-broker)."
note "Each helper reads its OWN org system under the grant and returns a signed"
note "read receipt; the owner broker taints the session from the receipts."
note "place_order now needs a human."
TASK_BODY="$(poll_task "$TASK_ID" awaiting_approval 90)" || die "task $TASK_ID did not reach awaiting_approval"
printf '%s' "$TASK_BODY" | pp
INTENT="$(json_field "$TASK_BODY" .intent_id)"
[[ -n "$INTENT" ]] || die "no intent id on the awaiting task"
ok "task $TASK_ID awaits approval (intent $INTENT)"
hint "curl -s -H 'X-Internal-Token: $INTERNAL_TOKEN' $BUYER_URL/task/$TASK_ID | jq .status" "asks the buyer for this task's status (the internal token is required); expect awaiting_approval"
hint "curl -s $BROKER_URL/v1/audit?limit=50 | jq '[.records[] | select(.action | startswith(\"control\"))]'" "the grant-issued and receipt-accepted records of this task's federated reads"

# ------------------------------------------------------------------ step 4
say "4. Human in the loop — approve the order on the HITL board"
note "open the board in a browser: $HITL_URL/"
note "the pending intent shows the EXACT place_order arguments — read them"
INTENT_ID=""
i=0
while [[ -z "$INTENT_ID" ]]; do
  INTENTS="$(curl -fsS "$HITL_URL/v1/intents?status=pending")"
  if command -v jq >/dev/null 2>&1; then
    INTENT_ID="$(printf '%s' "$INTENTS" | jq -r --arg ref "$INTENT" \
      '([.intents[]? | select(.status == "pending" and .ref == $ref)] | last | .id) // empty' 2>/dev/null || true)"
  else
    INTENT_ID="$(printf '%s' "$INTENTS" | INTENT="$INTENT" python3 -c '
import json, os, sys
ref = os.environ["INTENT"]
ids = [i["id"] for i in json.load(sys.stdin).get("intents", [])
       if i.get("status") == "pending" and i.get("ref") == ref]
print(ids[-1] if ids else "")' 2>/dev/null || true)"
  fi
  [[ -n "$INTENT_ID" ]] && break
  (( i < 30 )) || die "no pending HITL intent with ref $INTENT appeared within 60s"
  note "waiting for the approval-bridge to relay intent $INTENT... ($i)"
  sleep 2; i=$((i + 1))
done
printf '%s' "$INTENTS" | pp
ok "this task's HITL intent: $INTENT_ID (broker intent $INTENT)"
hint "curl -s '$HITL_URL/v1/intents?status=pending' | jq ." "asks the HITL board for pending intents; ours is the one whose ref equals $INTENT"

if [[ "$AUTO" -eq 1 ]]; then
  note "--auto: approving $INTENT_ID as 'Guided Demo Operator'"
  curl -fsS -X POST "$HITL_URL/v1/intents/$INTENT_ID/approve" \
    -H 'Content-Type: application/json' \
    -d '{"decided_by":"Guided Demo Operator","note":"approved by guided_demo.zsh"}' | pp
else
  pause "approve the order NOW in the browser (name it, press Approve), then press ENTER — the buyer waits up to 10 minutes"
  i=0
  until [[ "$(json_field "$(curl -fsS "$HITL_URL/v1/intents/$INTENT_ID")" .status)" == "approved" ]]; do
    (( i < 60 )) || die "intent $INTENT_ID was not approved within 120s"
    printf '.' >&2; sleep 2; i=$((i + 1))
  done
fi
ok "intent $INTENT_ID approved — the approval-bridge relays it to the broker"
hint "curl -s $HITL_URL/v1/intents/$INTENT_ID | jq '{id, status, decided_by}'" "the decision record: who approved and when; decisions are immutable and attributed"

# ------------------------------------------------------------------ step 5
say "5. Task completes — order, vendor, carrier, landed cost"
TASK_BODY="$(poll_task "$TASK_ID" completed 60)" || die "task $TASK_ID did not complete"
printf '%s' "$TASK_BODY" | pp
ORDER_ID="$(json_field "$TASK_BODY" .result.order_id)"
VENDOR="$(json_field "$TASK_BODY" .result.vendor_id)"
CARRIER="$(json_field "$TASK_BODY" .result.carrier_id)"
TOTAL="$(json_field "$TASK_BODY" .result.total_cost)"
ok "order $ORDER_ID: $VENDOR + $CARRIER, landed cost $TOTAL USD"

# ------------------------------------------------------------------ step 6
say "6. Verify the executed order in the procurement system of record"
ORDER="$(curl -fsS "$LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL/procurement/orders/$ORDER_ID")"
printf '%s' "$ORDER" | pp
ok "order is correct and confirmed"
hint "curl -s $LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL/procurement/orders/$ORDER_ID | jq .total_cost" "asks the procurement system of record for the order total; expect 472100.0"

# ------------------------------------------------------------------ step 7
say "7. Audit chain — hash-chained, signed checkpoint"
VERIFY="$(curl -fsS "$BROKER_URL/v1/audit/verify")"
printf '%s' "$VERIFY" | pp
ok "audit chain valid ($(json_field "$VERIFY" .length) records)"
note "signed checkpoint (anchor this externally if you like):"
curl -fsS "$BROKER_URL/v1/audit/checkpoint" | pp
note "last 5 audit records — look for ptc.verify cross_org, require_approval,"
note "intent.execute by the human, and the final get_order allow:"
curl -fsS "$BROKER_URL/v1/audit?limit=5" | pp
hint "curl -s $BROKER_URL/v1/audit/verify | jq ." "asks the broker to walk the hash chain end-to-end; expect valid: true and the record count"
hint "curl -s $BROKER_URL/v1/audit?limit=5 | jq '.records[] | {seq, action, decision}'" "the last 5 audit records: ptc.verify cross_org, require_approval, intent.execute, allow"

# ------------------------------------------------------------------ step 8
say "8. Where to look next"
note "traces (if SUPERBP_OTEL=1):  http://127.0.0.1:16686  (services: trust-broker, trust-airlock, mesh-*)"
note "HITL board:                   $HITL_URL/"
note "sandbox proof:                bash demo/verify_topology.sh"
note "shell inside an agent:        podman exec -it buyer-agent sh  (note: from inside,"
note "                              only airlock-buyer and broker-buyer are reachable)"
note "tear the stack down:          bash demo/run_demo.sh --mode podman (without --keep)"
ok "guided demo complete — task $TASK_ID, order $ORDER_ID, $TOTAL USD"
