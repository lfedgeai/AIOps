# trust/approval-bridge (port 8084)

Connects the **GAL broker's** `require_approval` intents to the **mesh HITL
board** so a human decides where agent autonomy ends:

```
broker GET /v1/intents?status=pending        (poll every BRIDGE_POLL_SECONDS, default 2s)
  -> new intent? create HitlIntent (source "broker", ref = intent id,
     title "Approve {tool}", description = reason + args summary)
hitl   GET /v1/intents?source=broker         (watch for decisions)
  -> approved/rejected? POST broker /v1/intents/{ref}/decision {decided_by, note}
```

Idempotent: relayed and decisioned intent ids are tracked in memory and in
`SUPERBP_DATA_DIR/bridge-state.json` (survives restarts). Resilient to peer
downtime: poll failures are logged and retried on the next tick.

## Endpoints

- `GET /healthz` — liveness.
- `GET /status` — relayed/decisioned counts, error count, last poll timestamp.

## Configuration (env)

| Var | Default |
|-----|---------|
| `PORT` | `8084` |
| `BROKER_URL` | `http://127.0.0.1:8080` |
| `MESH_HITL_URL` | `http://127.0.0.1:8103` |
| `SUPERBP_DATA_DIR` | `./data` (containers `/data`) |
| `BRIDGE_POLL_SECONDS` | `2.0` |
| `SUPERBP_OTEL` | `0` |

## Run

```bash
pip install -e ../../common -e .
uvicorn trust_approval_bridge.app:app --port 8084   # or: python -m trust_approval_bridge.app
pytest tests -q
```

Container image: `localhost/superbp/trust-approval-bridge:0.1.0` (build context = repo root).
