# mesh-hitl

> **Deployment note (federated topology):** this package is the board *software*.
> The instance that decides an organisation's write gates belongs to that
> organisation — the demo deploys it as **`hitl-buyer`** on the buyer org
> network only, with the approval-bridge as its sole mesh client and humans via
> the published port. See `docs/DIAGRAMS.md` section 2 and `docs/DESIGN-CHOICES.md`.

The **human-in-the-loop (HITL) intent board** of the Agent Mesh. Any component —
the broker (via `trust/approval-bridge`), agents, or demo scripts — can request a
human decision as a `HitlIntent`; humans decide via the REST API, the HTML board,
or the CLI. Decisions are **append-only**: once approved or rejected, an intent
can never be re-decided (409), and every decision is attributed to a free-text
human identity (`decided_by`, e.g. `"Riya Patel (technician)"`).

## What it does

- `POST /v1/intents` creates a pending intent with a sequential id (`H-0001`,
  `H-0002`, …); state (intents + counter) persists to
  `SUPERBP_DATA_DIR/hitl.json` (atomic writes) so ids never collide across
  restarts.
- `GET /v1/intents` lists intents in creation order (oldest first, newest last),
  filterable by `status` and `source`.
- `POST /v1/intents/{id}/approve` / `reject` set `status`, `decided_by`,
  `decided_at`, and an optional `note`. Bodies may be JSON (API clients) or
  form-encoded (the HTML board); form posts redirect back to the board.
- `GET /` serves a minimal HTML board (no JS frameworks): a table of pending
  intents (title / description / requested_by) with approve/reject forms that
  post to the API endpoints. All content is HTML-escaped.
- CLI: `python -m mesh_hitl.cli` (see below).

⚠️ **Hardening note**: the service is unauthenticated by design — it is an
internal demo component sitting behind the mesh boundary. A production
deployment must front it with authentication and rate limiting before exposing
it to humans.

## Endpoints

| Method & path | Body | Response |
|---|---|---|
| `POST /v1/intents` | `{title, description, requested_by, source, ref?, payload?}` | `201 HitlIntent` |
| `GET /v1/intents?status=&source=` | — | `{intents: [HitlIntent]}` (newest last) |
| `GET /v1/intents/{id}` | — | `HitlIntent` / `404` |
| `POST /v1/intents/{id}/approve` | `{decided_by, note?}` | `200 HitlIntent` / `409` already decided |
| `POST /v1/intents/{id}/reject` | `{decided_by, note?}` | `200 HitlIntent` / `409` already decided |
| `GET /` | — | HTML board of pending intents |
| `GET /healthz` | — | `{"status": "ok", "service": "mesh-hitl"}` |

## CLI

```bash
python -m mesh_hitl.cli list [--status pending] [--source broker]
python -m mesh_hitl.cli approve H-0001 --by "Riya Patel (technician)" --note "ok"
python -m mesh_hitl.cli reject  H-0001 --by "Ops Lead" --note "bad batch"
```

Base URL: `MESH_HITL_URL` (default `http://127.0.0.1:8103`) or `--url`. The CLI
uses `superbp_common.mesh_client.HitlClient` and exits non-zero on API errors.

## Environment variables

| Var | Default | Purpose |
|---|---|---|
| `PORT` | `8103` | listen port (also honored by `python -m mesh_hitl.app`) |
| `SUPERBP_DATA_DIR` | `./data` | persistence dir (`hitl.json`) |
| `MESH_HITL_URL` | `http://127.0.0.1:8103` | CLI base URL |

## Running

```bash
pip install -e common -e mesh/hitl
python -m mesh_hitl.app                         # http://0.0.0.0:8103
uvicorn mesh_hitl.app:app --host 0.0.0.0 --port 8103
```

Container (build context = repository root, image `localhost/superbp/mesh-hitl:0.1.0`):

```bash
podman build -f mesh/hitl/Containerfile -t localhost/superbp/mesh-hitl:0.1.0 .
```

## Testing

```bash
pytest mesh/hitl -q
```

API/board tests use `TestClient`; CLI tests run the real app on an ephemeral
loopback port and drive `python -m mesh_hitl.cli` as a subprocess.
