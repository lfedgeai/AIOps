# trust/broker — GAL broker (one per organisation)

The **GAL broker** — policy decision point (PDP), the only component allowed to
execute tools, the only bus egress for A2A publishes, plus grant management,
broker-owned task sessions, and the hash-chained audit log. Agents authenticate
with their mesh token (verified against the registry, cached 30 s).

**Federated deployment**: one broker per organisation (`BROKER_ORG`). It serves
only its own org's agents (403 otherwise), decides only its own toolset
(`BROKER_TOOLSET`: `buyer`/`vendor`/`carrier`/`full`), and holds only its own
org's MCP credentials. Cross-org control — session grants out, read receipts
in — transits the airlocks: the broker's ONLY cross-org egress is its own
airlock's `/v1/control/relay`, and its `/v1/control/*` surface accepts only
its own airlock's signed forward. **A broker never dials another broker or a
foreign airlock.** The session token never leaves the owner's organisation:
helpers read under signed SessionGrants and return signed ReadReceipts; the
owner broker owns the taint state, must see a receipt for every issued grant
before deciding a write, and is the only component that executes the write.

Sandboxed agents reach only their airlock and this broker, so the broker also
relays shared-plane traffic for them (`/v1/relay/*`: registry discovery and
onboarding, bus inbox and group keys, mesh-state, heartbeats, LLM gateway) —
each relay authenticates the caller and rejects foreign-org agents.

See `docs/CONTRACTS.md` (trust/broker) for the full endpoint contract,
PDP matrix, and env vars.

## Bus egress (`POST /v1/bus/send`)

Agents publish through the broker. The request is a `BusPublishRequest` with
`to_agent`, `msg_type`, `topic`, `payload`, and `seal` (`p2p` or `group`). The
broker applies policy, redacts proprietary fields, seals the payload, signs the
envelope with its key, and relays it to the bus with `X-Bus-Egress-Token`.

Allowed types:

- p2p: `rfq.request`, `route.request`, `rfq.quote`, `route.quote`
- broadcast (`to_agent="*"`, group seal): `task.completed`, `task.failed`,
  `mesh.announcement`

The payload cap is 64 KiB. The redaction list removes cost, margin, and internal
note fields at any depth. The response lists the redacted paths. The audit
record `bus.publish` stores the message id, task id, redacted paths, and the
hashes of the original and published payloads. The broker never stores the
payload content in the audit.

The bus verifies the broker signature by resolving the egress request's
`X-Egress-Broker` identity against the registry (role `broker`, active) — one
bus serves many brokers, one per organisation, each verified with its own key.
With `BUS_REQUIRE_EGRESS=1`, the bus rejects direct agent publishes. The broker
is a content trust anchor: it can read and rewrite egress plaintext before
sealing. Helper PTC envelopes on quote data remain independently signed.

## Tool manifest (`GET /v1/manifest`)

| Tool | R/W | Int/Ext | Reversible | action_class |
|------|-----|---------|-----------|--------------|
| `get_vendor_quotes` | read | external | — | `vendor-read` |
| `get_carrier_quotes` | read | external | — | `logistics-read` |
| `get_port_status` | read | external | — | `logistics-read` |
| `search_trade_knowledge` | read | external | — | `trade-read` |
| `get_order` | read | external | — | `order-read` |
| `place_order` | write | external | **no** | `order-write` |
| `mesh_status` | read | internal | — | `mesh-read` |

## Task sessions and taint

The original design trusted caller-supplied `PTCEnvelope.taint` and a caller-chosen
`session_id`; a compromised agent could omit the envelope, invent a fresh session,
or reset its own session. Taint is now broker-owned:

1. The task owner calls `POST /v1/tasks/{task_id}/session` and receives a random
   `session_token` (only its SHA-256 hash is stored).
2. The owner shares the token with vendors/carriers inside the sealed RFQ/route
   request. Any authenticated agent may use it for **reads**; only the owner may use
   it for **writes**.
3. A read from a system inside the caller's own organisation does not taint the
   session: the broker compares the caller's registry `org` with the `org` field on
   the tool result. A read from another organisation sets `tainted=true`.
4. The owner's `place_order` uses the same token; the broker checks its own session
   state. A new `session_id`, a caller-set `taint`, or a forged envelope cannot clear
   it.
5. `POST /v1/sessions/{id}/reset` requires `X-Admin-Token`; the reset is audited.

`ptc_envelopes` are still verified: each must carry a valid Ed25519 signature from
`issuer`. Unsigned/unknown/invalid envelopes are treated as tainted, never ignored.
The issuer's public key is resolved through the registry (agents) or the broker's own
identity (`svc:broker`). For agent issuers, the broker resolves the organisation from
the registry and treats the registry as authoritative; an envelope whose `org` claim
differs from the registry taints the session as an organisation mismatch. A verified
envelope from another organisation taints the receiving task session, whatever its own
`taint` flag says.

## PDP decision matrix (`POST /v1/call`, Bearer mesh token)

| Case | Decision |
|------|----------|
| unknown tool | `denied` |
| read internal | `allow` |
| read external, caller org = result org | `allow`, no taint, internal PTC envelope |
| read external, caller org ≠ result org | `allow` + **taint session** + signed PTC envelope |
| PTC envelope org claim ≠ registry org | **taint session** (organisation mismatch) |
| write, tainted session | `require_approval` (+ auto-demote after 3 taint escalations) |
| write internal reversible, untainted, rung ≥ `in_loop` | `allow` |
| write external reversible, untainted, rung ≥ `on_loop` | `allow` |
| write external irreversible, untainted, rung ≥ `out_of_loop` | `allow` |
| write, untainted but below threshold | `require_approval` |
| external irreversible write without a task session | `require_approval` |
| missing grant | `require_approval` (fail closed) |

`require_approval` creates an `Intent` (`I-####`) holding the queued tool call;
`POST /v1/intents/{id}/decision` (requires `X-Bridge-Token`, and rejects a retired
requesting agent) executes it via the MCP tool server or permanently blocks it.

## GAL grants

- First call by an agent auto-creates `in_loop` grants for every action class
  (maker = checker = `"system"`, HMAC-SHA256 signature with the broker secret at
  `SUPERBP_DATA_DIR/broker-secret.txt`, mode 0600). Missing action classes are
  repaired on the next call.
- `POST /v1/grants/{agent}/escalate` requires `X-Admin-Token`; `400` when
  maker == checker. Rung can never exceed `out_of_loop`.
- `POST /v1/grants/{agent}/demote` requires `X-Admin-Token`; default lowers one
  rung (floor `recommend`).
- Grants carry a TTL (`GRANT_TTL_SECONDS`, default 3600): expiry resets to
  `in_loop` (audited) and the grant is re-signed.
- **Auto-demote**: 3 taint-driven `require_approval`s in one session demote the
  grant one rung (audited), then the counter resets.

## Endpoints

`POST /v1/call` · `POST /v1/tasks/{id}/session` · `GET /v1/intents[?status=]` ·
`GET /v1/intents/{id}` · `POST /v1/intents/{id}/decision` · `POST
/v1/sessions/{id}/reset` · `GET /v1/grants/{agent}` · `POST
/v1/grants/{agent}/escalate` · `POST /v1/grants/{agent}/demote` · `GET
/v1/audit[?limit=]` · `GET /v1/audit/verify` · `GET /v1/audit/checkpoint` · `GET
/v1/identity` · `GET /v1/manifest` · `GET /healthz`

Every decision, grant change, task-session create/reset, and intent execution is
appended to the hash-chained audit (`SUPERBP_DATA_DIR/broker-audit.jsonl`). `GET
/v1/audit/checkpoint` returns the head hash signed with the broker's Ed25519 key for
external anchoring. State persists as JSON (`grants.json`, `intents.json`,
`sessions.json`, `task-sessions.json`, `broker-secret.txt`, `keys/broker.json`).

## Configuration (env)

| Var | Default |
|-----|---------|
| `PORT` | `8080` |
| `MESH_REGISTRY_URL` | `http://127.0.0.1:8100` |
| `MCP_TOOLS_URL` | `http://127.0.0.1:8095` |
| `ADMIN_TOKEN` | `mesh-admin` |
| `BRIDGE_TOKEN` | `bridge-demo-token` |
| `MCP_TOOLS_TOKEN` | (empty) |
| `GRANT_TTL_SECONDS` | `3600` |
| `TASK_SESSION_TTL_SECONDS` | `3600` |
| `SUPERBP_DATA_DIR` | `./data` (containers `/data`) |

## Run

```bash
pip install -e ../../common -e .
uvicorn trust_broker.app:app --port 8080
pytest tests -q
```

Container image: `localhost/superbp/broker:0.2.0` (build context = repo root).
