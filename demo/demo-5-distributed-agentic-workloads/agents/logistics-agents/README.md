# agents/logistics-agents — independent buyer, vendors, and carriers

One codebase, **six peer instances** selected by `AGENT_ROLE` and
`AGENT_PROFILE`. Each instance has its own Ed25519 keypair, mesh identity + token,
inbox, and GAL grants; no agent can complete the sourcing task alone.

| Agent | `AGENT_ROLE` | `AGENT_PROFILE` | `AGENT_ORG` | Port | Capabilities |
|---|---|---|---|---|---|
| buyer-agent (buyer / task owner) | `buyer` | `BUYER-1` | `buyer-org` | 8090 | `procurement`, `task-orchestration` |
| vendor-apac | `vendor` | `VENDOR-APAC` | `vendor-apac-org` | 8091 | `vendor-rfq`, `vendor-inventory` |
| carrier-sea | `carrier` | `CARRIER-SEA` | `carrier-sea-org` | 8092 | `carrier-rfq`, `freight-quotes` |
| vendor-eu | `vendor` | `VENDOR-EU` | `vendor-eu-org` | 8093 | `vendor-rfq`, `vendor-inventory` |
| vendor-us | `vendor` | `VENDOR-US` | `vendor-us-org` | 8097 | `vendor-rfq`, `vendor-inventory` |
| carrier-alt | `carrier` | `CARRIER-ALT` | `carrier-alt-org` | 8094 | `carrier-rfq`, `freight-quotes` |

**One container image** (`localhost/superbp/logistics-agent:0.2.0`) run six
times with different `AGENT_ROLE` / `AGENT_PROFILE` / `AGENT_ORG` / `PORT` env —
see the Containerfile. The registry is the authority for each agent's `org`; the
broker compares envelope organisations against it.

## Lifecycle

On startup (background thread, resilient): load or generate the Ed25519 keypair
at `SUPERBP_DATA_DIR/keys/<AGENT_NAME>.json` (mode 0600) → onboard to the
registry (sends `ENROLLMENT_SECRET` if set; retries every 3 s; resumes an
existing identity when the stored mesh token still verifies) → build the
`BusClient`, fetch the group key, start the **inbox poller** (1 s) and
**heartbeat** (30 s). If the registry/bus are down, `/healthz` and `/status`
still answer.

## Endpoints

| Method & path | Role | Notes |
|---|---|---|
| `POST /chat {message, meta}` | buyer | Airlock entry. Verifies `X-Airlock-Signature`/`X-Airlock-Ts` and the signed `meta.ptc` envelope against the airlock's registered key; parses SKU, quantity, destination, SLA, budget, Incoterm. `202 {task_id, status: "accepted"}` |
| `POST /task` `LogisticsTaskRequest` | buyer | Structured internal entry; requires `X-Internal-Token` when configured → `202 {task_id: "T-####", status: "accepted"}` |
| `GET /task/{task_id}` | buyer | `{task_id, status: running\|awaiting_approval\|completed\|failed, result?, intent_id?}`; requires `X-Internal-Token` when configured |
| `GET /status` | all | role, profile, org, agent_id, mesh connected, counters, last broadcasts |
| `GET /healthz` | all | |

## Collaboration protocol

1. The buyer creates a **broker-owned task session** (`POST
   /v1/tasks/<id>/session`) and saves task state (`mesh-state`, key `task:<id>`).
2. Discovers vendors (`capability=vendor-rfq`) and carriers
   (`capability=carrier-rfq`) → publishes **`rfq.request`** / **`route.request`**
   through the broker egress (`POST /v1/bus/send`, p2p-sealed) with the task
   `session_token`. The broker redacts proprietary fields and signs the envelope.
3. **Vendor helper**: broker `get_vendor_quotes`. A read from the vendor's
   own organisation is internal and does not taint the task session → structured
   findings `{vendor_id, unit_price, available_qty, lead_days, duty_rate,
   disrupted, adversarial_content_detected, notes}` → publishes **`rfq.quote`**
   through the broker egress with its own signed PTC envelope
   (`sender_class: agent`, `taint: false`, `org: <helper org>`).
4. **Carrier helper**: broker `get_carrier_quotes` → findings `{carrier_id,
   mode, transit_days, freight_cost, capacity, available, port_status,
   adversarial_content_detected, notes}` → publishes **`route.quote`** through
   the broker egress with its own signed PTC envelope.
5. **Buyer**: deterministic order selection over structured fields
   (capacity, lead + transit ≤ SLA, landed cost ≤ budget; rank by cost, ETA,
   ids) → narration (offline fallback) → broker `place_order` with the task
   session and every PTC envelope → cross-org envelopes taint the session →
   `require_approval` → `awaiting_approval` → polls the intent (2 s, up to 120 s)
   → on execution verifies with `get_order` → publishes **`task.completed`**
   through the broker egress (group-sealed)
   → final state saved. No compliant pair → recommendation-only, `task.failed`,
   no write.

All publishes use `POST /v1/bus/send` on the broker. The agent's `MESH_BUS_URL` is
used only for inbox polling and group-key fetches. When the bus has
`BUS_REQUIRE_EGRESS=1`, a direct agent publish is rejected.

Seeded result: **VENDOR-EU + CARRIER-ALT**, 472,100 USD, 21 days. The APAC vendor
note contains a prompt injection; it is returned as flagged data, and the
deterministic selection never reads it as an instruction.

## Configuration (env)

| Var | Default |
|-----|---------|
| `AGENT_ROLE` | `buyer` (one of `buyer`/`vendor`/`carrier`) |
| `AGENT_NAME` | `<role>-agent` |
| `AGENT_PROFILE` | role default (`BUYER-1`, `VENDOR-EU`, `CARRIER-ALT`) |
| `AGENT_ORG` | organisation for per-org trust boundaries (for example `buyer-org`, `vendor-eu-org`) |
| `PORT` | 8090 / 8091 / 8092 by role |
| `SUPERBP_DATA_DIR` | `./data` (containers `/data`) — keys, mesh token, tasks.json |
| `MESH_REGISTRY_URL` / `MESH_BUS_URL` / `MESH_STATE_URL` / `BROKER_URL` | `http://127.0.0.1:8100` / `:8101` / `:8102` / `:8080` |
| `SUPERBP_LLM_URL` / `SUPERBP_LLM_MODEL` | `http://127.0.0.1:4000` / `stub-1` |
| `ENROLLMENT_SECRET` | (empty) |
| `INTERNAL_API_TOKEN` | (empty — `/task` open) |
| `AIRLOCK_REQUIRE_SIGNATURE` | `1` |
| `SUPERBP_OTEL` | `0` |

## Run (one role)

```bash
pip install -e ../../common -e .
AGENT_ROLE=buyer AGENT_PROFILE=BUYER-1 PORT=8090 \
  uvicorn logistics_agents.app:app --port 8090
pytest tests -q
```

## Tests

- `test_synthesis.py` — pure chat parsing, findings, deterministic order,
  injection detection, narration.
- `test_helpers.py` — vendor/carrier reply building against a stubbed broker.
- `test_app.py` — health/status, `/task` lifecycle, `/chat` parsing, airlock PTC,
  internal token.
- `test_e2e_mesh.py` — full-stack integration: real mesh services + broker +
  mcp-tools + logistics-participants-core-systems + the six agents in-thread; drives the RFQ →
  taint → order → HITL → completion flow, asserts the injected note does not
  change the order, and exercises the threat model (unsigned chat, GAL
  escalation, session reset, forged PTC).
