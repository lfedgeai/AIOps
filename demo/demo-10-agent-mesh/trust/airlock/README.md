# trust/airlock — PTC Airlock (one per organisation)

The **PTC receiver** of the trust plane: every inbound message from outside the
mesh (e.g. a procurement manager's sourcing request) passes through the 9-gate
pipeline before it reaches the buyer agent. Implements the
Sandbox→Airlock→Broker "Trust Bricks" pattern from the SuperAI SuperBlueprint
(§5.1).

**Federated deployment**: one airlock per organisation (`AIRLOCK_ORG`). Besides
the human ingress (buyer org only, `AIRLOCK_UPSTREAM_URL`), every airlock is
the organisation's **cross-org control relay**: it relays signed session grants
and read receipts between organisations (`POST /v1/control/relay` from the
local broker, signed hop to the peer org's airlock, service-profile gates,
signed forward to the local broker). This is the ONLY cross-org path in the
mesh — brokers never dial brokers or foreign airlocks, and in podman mode they
cannot (no shared network; `demo/verify_topology.sh` proves it).

The airlock is also the **only ingress the buyer trusts**. It signs the
exact JSON body forwarded to `/chat`; the buyer verifies the signature and
freshness against the airlock's registered public key **and that the issuer is
its own organisation's airlock**. A direct unsigned `POST
/chat` is rejected, so the gates cannot be skipped by reaching the agent port.

## The 9 gates (in order)

| # | Gate | Drop reason |
|---|------|-------------|
| 1 | Transport auth — constant-time compare of `X-Airlock-Token` vs `AIRLOCK_TOKEN` | `authenticity_failed` |
| 2 | Sender identity — `X-Sender-Identity` header present | `malformed` |
| 3 | Schema — body is `{"message": str, "meta": {}}` | `malformed` |
| 4 | Freshness — `X-Message-Ts` RFC 3339, \|now−ts\| ≤ 300 s | `expired` |
| 5 | Trust map — `TRUST_MAP` env `identity=class,...`; unknown → `external`/untrusted | `unmapped` (only when `TRUST_MAP_STRICT=1`) |
| 6 | Dedup — `X-Message-Id` uuid, LRU 1024 | `silent` |
| 7 | Injection screen — regex screen (**ships OFF**, `SCREEN_ENABLED=0`) | `screen_refused` |
| 8 | Stamp — build and **sign** a `PTCEnvelope` (sender_class, trust label, taint, provenance, issuer) | — |
| 9 | Emit — sign the forwarded body; `POST {AIRLOCK_UPSTREAM_URL}/chat` with `meta.ptc` | — |

Drops return `403 {"detail": {"error": "dropped", "gate": "<n.name>", "reason": "..."}}`.
Accepted messages return `200 {"reply": <upstream body>, "airlock": {...}}`.

Taint at stamp: `human` / `internal` / `agent` sender classes are **trusted**
(`taint: false`); `external` (or any unmapped identity) is **untrusted**
(`taint: true`). The envelope is signed with the airlock's Ed25519 key; the broker
verifies it.

## Identity

On startup the airlock loads or generates `SUPERBP_DATA_DIR/keys/airlock.json`
(mode 0600) and onboards to the registry as role `airlock`, capability
`ptc-airlock` (sending `ENROLLMENT_SECRET` if set). The registry record is the
source of the airlock's public key for the buyer and broker. If onboarding
fails, the airlock keeps signing locally and the upstream rejects the unknown
issuer (fail closed).

## Endpoints

- `POST /chat` — the 9-gate pipeline (headers: `X-Airlock-Token`, `X-Sender-Identity`,
  `X-Message-Ts`, `X-Message-Id`).
- `GET /stats` — per-gate drop counts, dedup LRU size, issuer, onboarded flag.
- `GET /healthz`.

Upstream unreachable → `502`. Upstream HTTP errors are passed through with the
upstream status code.

## Configuration (env)

| Var | Default | Notes |
|-----|---------|-------|
| `PORT` | `8082` | |
| `AIRLOCK_TOKEN` | `airlock-demo-token` | shared secret with the sender |
| `AIRLOCK_UPSTREAM_URL` | `http://127.0.0.1:8090` | the buyer agent |
| `MESH_REGISTRY_URL` | `http://127.0.0.1:8100` | for the airlock service identity |
| `ENROLLMENT_SECRET` | (empty) | forwarded to the registry |
| `TRUST_MAP` | `priya=human` | `identity=class[,identity=class]`; class ∈ human/internal/agent/external |
| `TRUST_MAP_STRICT` | `0` | `1` → drop unmapped identities (`unmapped`) |
| `SCREEN_ENABLED` | `0` | gate 7 is a policy decision — off by default |
| `SUPERBP_DATA_DIR` | `./data` | keys |
| `SUPERBP_OTEL` | `0` | OpenTelemetry export when `1` |

## Run

```bash
pip install -e ../../common -e .
uvicorn trust_airlock.app:app --port 8082
pytest tests -q
```

Container image: `localhost/superbp/airlock:0.2.0` (build context = repo root).
