# mesh-registry

Agent **identity, lifecycle, and discovery** for the Agent Mesh control plane
(SuperAI SuperBlueprint §5.2 / §11). Peers authenticate with Ed25519-verified
agent records and HMAC mesh tokens minted here.

## What it does

- **Onboarding** (`POST /v1/agents/onboard`): registers an `AgentRecord` (uuid4
  `agent_id`, status `active`) with the agent's base64 Ed25519 public key and
  returns a one-time mesh token (`v1.<agent_id>.<hmac>`), valid for
  `TOKEN_TTL_SECONDS` (default 24 h). Optionally protected by `ENROLLMENT_SECRET`
  (default empty = open enrollment; 403 on mismatch). 409 if the name is already
  active. The token's HMAC secret is a random 32-byte hex generated once and
  persisted at `SUPERBP_DATA_DIR/registry-secret.txt`, so tokens survive restarts.
  The record also stores the agent's `org`, which the broker uses for
  per-organisation trust boundaries.
- **Discovery** (`GET /v1/agents`): filter by `status` (default `active`;
  `status=all` disables the filter), `capability` (record.capabilities contains
  the value), and `zone`. This is how the buyer task owner finds vendors and
  carriers without hardcoded addresses.
- **Lifecycle**: heartbeats update `last_heartbeat`; retirement (self token or
  `X-Admin-Token`) sets status `retired` and invalidates tokens.
- **Token verification** (`POST /v1/tokens/verify`): checks the HMAC signature, agent
  existence, active status, and expiry. The raw token is never stored. The bus, state
  service, and broker call this on every authenticated request (30 s cache on
  their side), so it is a fast in-memory check.

## Endpoints

| Method & path | Auth | Response |
|---|---|---|
| `POST /v1/agents/onboard` | — | `201 OnboardResponse` / `403` secret mismatch / `409` name active |
| `POST /v1/agents/{id}/heartbeat` | Bearer (that agent) | `200 {ok, last_heartbeat}` / `401` / `404` / `403` foreign token |
| `GET /v1/agents?status=&capability=&zone=` | — | `200 {agents: [AgentRecord]}` |
| `GET /v1/agents/{id}` | — | `200 AgentRecord` / `404` |
| `POST /v1/agents/{id}/retire` | Bearer (that agent) or `X-Admin-Token` | `200 {ok, status: "retired"}` |
| `POST /v1/tokens/verify` | — | `200 {valid, agent_id?, name?, status?}` |
| `GET /v1/stats` | — | `{active, retired, onboarded_total}` |
| `GET /healthz` | — | `{"status": "ok", "service": "mesh-registry"}` |

A retired agent name may be reused by a new onboarding (only *active* names
conflict). The public key is stored as given; it is not validated at onboarding —
a garbage key simply fails signature verification at the bus.

## Environment variables

| Var | Default | Purpose |
|---|---|---|
| `PORT` | `8100` | listen port (also honored by `python -m mesh_registry.app`) |
| `SUPERBP_DATA_DIR` | `./data` | persistence dir (`registry.json`, `registry-secret.txt`) |
| `ENROLLMENT_SECRET` | `` (open) | optional onboarding shared secret |
| `TOKEN_TTL_SECONDS` | `86400` | mesh token TTL |
| `ADMIN_TOKEN` | `mesh-admin` | `X-Admin-Token` value for retirement |

## Running

```bash
pip install -e common -e mesh/registry
python -m mesh_registry.app                       # http://0.0.0.0:8100
uvicorn mesh_registry.app:app --host 0.0.0.0 --port 8100
```

Container (build context = repository root, image `localhost/superbp/mesh-registry:0.2.0`):

```bash
podman build -f mesh/registry/Containerfile -t localhost/superbp/mesh-registry:0.2.0 .
```

The Containerfile `CMD` hardcodes port 8100 (exec-form CMD cannot expand `$PORT`);
`python -m mesh_registry.app` reads `PORT` at runtime.

## Testing

```bash
pytest mesh/registry -q
```

Tests run fully offline using `fastapi.testclient.TestClient` with temp data dirs.

## Design notes

- `registry.json` is written atomically (temp file + `os.replace`, mode 0600) and
  holds records plus token expiries — never the raw bearer token.
- `require_token(request)` is the in-process auth helper used by authenticated
  endpoints — the registry itself never calls its own HTTP API.
- Token verification fails closed on an invalid HMAC, unknown agent, retired
  status, or expired TTL.
