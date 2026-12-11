# mesh-bus

The **secure agent-to-agent (A2A) relay** of the Agent Mesh control plane
(SuperAI SuperBlueprint §5.2.3 — unified lightweight dynamic encryption, key
rotation, trust establishment). Every message is Ed25519-signed; payloads are
p2p-sealed (X25519 SealedBox to the recipient) or group-sealed with a rotating
**epoch key**. **The bus can never read sealed payloads** — it relays opaque
ciphertext and never imports the decryption primitives (enforced by a test).

## What it does

`POST /v1/send` pipeline, in order:

1. Auth: bearer mesh token (direct) or `X-Bus-Egress-Token` (broker). With
   `BUS_REQUIRE_EGRESS=1`, direct publishes are rejected — **403**.
2. `from_agent` must equal the token's agent on the direct path — **403** on
   mismatch. On the egress path the broker authenticated the originator and kept
   `from_agent` as that agent.
3. Sender must be a known, active agent (record fetched fresh from the registry)
   — **403** for retired/unknown senders.
4. Signature verified with the sender's *registered* public key (direct) or the
   broker's cached identity key (egress) — **401** on a bad signature (counter
   incremented).
5. Recipient policy: `to_agent="*"` (broadcast) only for topics starting with
   `mesh.` or `msg_type` in `{task.completed, task.failed}` — **403** otherwise.
   A specific recipient must exist and be active — **404**.
6. Stale-epoch policy: any message with a sealed payload and
   `epoch < current_epoch - 1` — **409 `stale_epoch`**. The previous key stays
   valid for one epoch of grace.
7. Message-id dedup (LRU, max 4096): replays return `202 {"status": "duplicate"}`
   without delivery.
8. Delivery: append to per-agent in-memory inbox queues (max 1000, drop-oldest).
   Broadcasts fan out to every **active** agent **except the sender**.

Agents do not publish directly in the demo or cluster profile. They call the
broker's `POST /v1/bus/send`; the broker applies content policy, seals, signs,
and relays. The bus still delivers inbound messages directly to each agent
inbox. The broker gets the current epoch key from `GET /v1/keys/current` with
the same egress token.

Epochs are zero-indexed: the first key (generated at startup) is epoch 0, and
`POST /v1/keys/rotate` or TTL expiry increments by one. Rotation keeps the
previous key valid for exactly one more epoch via the stale-epoch rule.

## Endpoints

| Method & path | Auth | Response |
|---|---|---|
| `POST /v1/send` | Bearer (sender) or `X-Bus-Egress-Token` (broker) | `202 {status: "delivered"\|"duplicate"}` / `401` / `403` / `404` / `409 stale_epoch` |
| `GET /v1/inbox/{agent_id}?peek=1` | Bearer (that agent) | `200 {messages: [MeshMessage]}` — delivery order; consumed on read unless `peek=1` |
| `GET /v1/keys/current` | Bearer (any active agent) or `X-Bus-Egress-Token` | `200 {epoch, key_b64, expires_at}` |
| `POST /v1/keys/rotate` | `X-Admin-Token` (bus `ADMIN_TOKEN`) | `200 {epoch, expires_at}` |
| `GET /v1/stats` | — | `{sent, delivered, duplicates_dropped, invalid_signature, epoch, messages_pending}` |
| `GET /healthz` | — | `{"status": "ok", "service": "mesh-bus"}` |

Stats semantics: `sent` counts unique accepted messages, `delivered` counts
inbox appends (a broadcast to N agents counts once in `sent`, N in `delivered`).

## Environment variables

| Var | Default | Purpose |
|---|---|---|
| `PORT` | `8101` | listen port (also honored by `python -m mesh_bus.app`) |
| `MESH_REGISTRY_URL` | `http://127.0.0.1:8100` | registry location (read at request time) |
| `KEY_TTL_SECONDS` | `900` | epoch key TTL; rotation is checked lazily on each request |
| `ADMIN_TOKEN` | `mesh-admin` | `X-Admin-Token` value for `/v1/keys/rotate` |
| `BUS_EGRESS_TOKEN` | `bus-egress-demo-token` | `X-Bus-Egress-Token` value for broker publishes and group-key fetches |
| `BUS_REQUIRE_EGRESS` | `0` | `1` rejects direct agent publishes |
| `X-Egress-Broker` (header) | — | the egressing broker's registry agent_id; the bus resolves its key from the registry (role `broker`, active, 60 s cache) — one bus serves one broker per organisation |
| `BUS_MAX_MESSAGE_AGE_SECONDS` | `300` | signed-message freshness window |

## Running

```bash
pip install -e common -e mesh/bus
python -m mesh_bus.app                          # http://0.0.0.0:8101
uvicorn mesh_bus.app:app --host 0.0.0.0 --port 8101
```

Container (build context = repository root, image `localhost/superbp/mesh-bus:0.1.0`):

```bash
podman build -f mesh/bus/Containerfile -t localhost/superbp/mesh-bus:0.1.0 .
```

## Testing

```bash
pytest mesh/bus -q
```

Unit tests run offline with a faked registry gateway; the cross-service flow
(real HTTP, real signatures, real epoch keys) is covered by
`mesh/tests/test_mesh_integration.py`.

## Design notes

- **Persistence**: none. Epoch keys, inboxes, dedup, and stats are in-memory and
  reset on restart (persisting epoch keys was optional; after a restart agents
  fetch the new epoch key from `/v1/keys/current` before their next group-seal).
- **Stale-epoch scope**: the rule applies to every message with a sealed payload.
  The bus cannot distinguish p2p-sealed from group-sealed messages without
  reading ciphertext (which it must never do). Senders that p2p-seal should set
  `epoch` to the current epoch; the shared `BusClient` defaults `epoch` to 0,
  which still delivers while the bus epoch is ≤ 1 (i.e., until two rotations).
- **Broadcast fan-out** excludes the sender (prevents feedback loops in the
  pull-based inbox pollers) and retired agents.
- Plaintext `payload` messages are allowed (signed, not encrypted) for
  non-sensitive control messages; encrypted transport is required for task data.
