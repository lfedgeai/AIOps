# mesh-state

**State lifecycle and ownership transfer** for the Agent Mesh control plane
(SuperAI SuperBlueprint §5.2.1): save / load / reset / delete plus two-phase
ownership transfer with co-owner quorum — the persistence seam where an
EdgeLake-style distributed store would plug in.

## What it does

- Every state key is one JSON document at `SUPERBP_DATA_DIR/state/<safe-key>.json`
  (atomic writes). Keys must match `[A-Za-z0-9:_-]+` — 400 otherwise.
- `save` creates a document owned by the caller with `generation: 1`. The owner
  or a co-owner may overwrite (`generation += 1`); anyone else gets 403. A save
  during a pending transfer preserves the pending transfer.
- `load` is open to any active mesh member. `reset` (data → `{"reset": true}`)
  and `delete` are owner-only.
- **Ownership transfer (two-phase, both parties authenticated):**
  1. `POST .../ownership/transfer` (owner): sets `pending_transfer`, target must
     be an active agent (404 otherwise) → `202 {pending_transfer}`.
  2. `POST .../ownership/ack` (new owner or a co-owner): acks are recorded per
     agent (idempotent). The transfer completes when the new owner has acked
     **and** — if `co_owners` is non-empty — a strict majority of co_owners has
     acked. Completion: `owner_agent_id = to_agent_id`, `co_owners = []`,
     `pending_transfer = None`.
- Every transition is appended to the hash-chained audit at
  `SUPERBP_DATA_DIR/state-audit.jsonl` (`superbp_common.audit.HashChainAudit`),
  with actions `state.save`, `state.reset`, `state.delete`,
  `state.transfer_requested`, `state.transfer_ack`, `state.transfer_completed`.
  Tampering with the file breaks the chain and is detectable via `verify()`.

Bearer tokens are verified against mesh-registry exactly like the bus does
(`POST /v1/tokens/verify`, 30 s cache, `MESH_REGISTRY_URL` read at request time).

## Endpoints

| Method & path | Auth | Response |
|---|---|---|
| `POST /v1/state/{key}/save` | Bearer | `201 StateDoc` / `403` / `400` bad key |
| `GET /v1/state/{key}/load` | Bearer (any active agent) | `200 StateDoc` / `404` |
| `POST /v1/state/{key}/reset` | Bearer (owner) | `200 StateDoc` |
| `DELETE /v1/state/{key}` | Bearer (owner) | `200 {deleted: true}` |
| `POST /v1/state/{key}/ownership/transfer` | Bearer (owner) | `202 {pending_transfer}` / `404` target not active |
| `POST /v1/state/{key}/ownership/ack` | Bearer (new owner / co-owner) | `200 StateDoc` — completes on quorum |
| `GET /v1/state?prefix=` | — | `{keys: [...]}` (no auth; only names are exposed) |
| `GET /healthz` | — | `{"status": "ok", "service": "mesh-state"}` |

## Environment variables

| Var | Default | Purpose |
|---|---|---|
| `PORT` | `8102` | listen port (also honored by `python -m mesh_state.app`) |
| `SUPERBP_DATA_DIR` | `./data` | persistence dir (`state/`, `state-audit.jsonl`) |
| `MESH_REGISTRY_URL` | `http://127.0.0.1:8100` | registry location (read at request time) |

## Running

```bash
pip install -e common -e mesh/state
python -m mesh_state.app                         # http://0.0.0.0:8102
uvicorn mesh_state.app:app --host 0.0.0.0 --port 8102
```

Container (build context = repository root, image `localhost/superbp/mesh-state:0.1.0`):

```bash
podman build -f mesh/state/Containerfile -t localhost/superbp/mesh-state:0.1.0 .
```

## Testing

```bash
pytest mesh/state -q
```

Unit tests run offline with a faked registry gateway; the real-HTTP flow is
covered by `mesh/tests/test_mesh_integration.py`.

## Design notes

- A re-requested transfer replaces any pending one (fresh acks) so a stalled
  handover can be re-targeted by the owner.
- `saved_at` reflects data saves (save/reset) only; ownership changes are
  recorded in the audit chain, not in `saved_at`.
- Key listing is unauthenticated because it exposes names only; all reads of
  document *contents* require an active mesh token.
