# AGENTS.md

Guidance for AI coding agents (and humans) working in this repository. This repo follows
the [AAIF](https://www.agentic-ai-foundation.org) AGENTS.md convention.

## Project

Reference implementation of the SuperAI SuperBlueprint **Agent Mesh**: a control,
coordination, and trust plane for independent collaborating agents, with a PTC/GAL trust
layer, MCP tool integration, HITL approval, audit, and cloud/edge (kind-on-podman)
deployment. Use case: a global multi-tier supply-chain disruption with six independent
agents (buyer task owner + three vendors + two carriers) negotiating an
order across trust domains.

The reference implementation runs one central airlock and one central broker for all six
agents. The blueprint target is one airlock and one broker per organisation, each with
its own MCP tools and core-system credentials. Broker-to-broker control calls enter
through the receiving organisation's airlock; they do not bypass it.
[`docs/DIAGRAMS.md`](docs/DIAGRAMS.md) section 1 draws the federated target; section 2
labels the central reference implementation. Do not describe the central broker as the
target multi-party topology.

**Read [`docs/CONTRACTS.md`](docs/CONTRACTS.md) before writing any service code.** It is
the single source of truth for ports, endpoints, message schemas, the PDP decision
matrix, and the GAL ladder. Do not break it; if a contract must change, change the doc
and all affected services in the same change.

**Read [`design.md`](design.md) before changing the trust model.** It defines the PTC
envelope, broker-owned task sessions, the airlock trust seam, the threat model
(T1–T16), and the residual risks. Security changes must add or update a threat test.

## Commands

```bash
make install        # create .venv, install common + all services (editable)
make test           # run all pytest suites
make lint           # ruff check
make demo-local     # full stack as local processes + end-to-end scenario
make demo-podman    # full stack on podman + end-to-end scenario
make kind-up        # kind cluster (podman provider)
make kind-deploy    # build + load images + apply k8s manifests
make demo-k8s       # end-to-end scenario against the kind cluster
```

Per-service tests: `.venv/bin/pytest mesh/ trust/ agents/ evals/ -q`.

## Structure & ownership

- `common/superbp_common/` — shared package (schemas, crypto, clients, telemetry, audit).
  Import as `superbp_common`. **Never copy** schema/crypto code into services; extend the
  shared package instead (changes here are contract changes — update `docs/CONTRACTS.md`).
- `mesh/` — control plane services (registry, bus, state, hitl).
- `trust/` — PTC/GAL trust plane (airlock, broker, approval-bridge).
- `agents/` — the six logistics agents (`logistics-agents`), the MCP tools server, and
  the mock vendor/carrier/procurement edge (`logistics-participants-core-systems`).
- `platform/` — kind + manifests + gateway + observability.
- `demo/`, `evals/` — scenario scripts, smoke tests, benchmarks.

## Style

- Python 3.11+. Services: FastAPI + uvicorn + pydantic v2. No other web frameworks.
- One service per directory under `mesh/`, `trust/`, `agents/`. Each service directory
  contains: `pyproject.toml`, the app module, `tests/`, `Containerfile` (build context =
  repo root), and a `README.md`.
- Services are stateless where possible; persist to `SUPERBP_DATA_DIR` (default `./data`,
  in containers `/data`) as JSON files. No external databases.
- Use `superbp_common.config.load_service_settings(name, default_port)` for config.
- All env vars and defaults are listed in `docs/CONTRACTS.md`.
- Type hints on public functions. Docstrings on modules. `ruff check` must pass (line
  length 100).

## Testing rules

- Every service has pytest tests that run **offline** (no external network; LLM calls
  must go through `superbp_common.llm.LLMClient`, which falls back to deterministic
  output when no gateway is reachable — tests rely on the fallback).
- Use FastAPI `TestClient`. For cross-service tests, mock the peer with `httpx`
  `MockTransport` or run the peer app in-process via TestClient.
- The demo must be deterministic: seeded vendor/carrier data produces the known
  `VENDOR-EU + CARRIER-ALT` order (472,100 USD, 21-day ETA).
- `evals/` contains the running-stack smoke test (skipped unless the stack is up) and the
  benchmark script.

## Security posture (do not weaken)

- Every mesh message is Ed25519-signed; p2p payloads are sealed (X25519); broadcast
  payloads use epoch group keys. Key material never leaves the owning process and is
  written with mode 0600.
- PTC envelopes are Ed25519-signed by their issuer. Unsigned, unknown-issuer, or invalid
  envelopes are treated as tainted, never ignored. Do not reintroduce caller-asserted
  taint as the source of truth.
- Taint is broker-owned: the buyer creates a task session and shares its token with
  helpers; the broker tracks taint across their reads. A fresh `session_id`, a caller-set
  `taint` field, or a forged envelope must not clear it. Only an admin reset can.
- Trust boundaries are per organisation. Each agent registers an `org`. A read from the
  agent's own organisation is internal and untainted. Data from another organisation
  taints the receiving task session, whatever the sender's own trust label says.
- The registry is the authority for an agent's `org`. A PTC envelope whose `org` claim
  differs from the registry must taint the session as an organisation mismatch.
- The airlock's 9 gates run in order; a failure at any gate drops the message with the
  gate's drop reason. Gate 7 (injection screening) ships OFF by default — do not enable
  by default, it is a policy decision.
- The airlock signs the exact JSON body forwarded to the buyer. The buyer
  must reject unsigned, stale, or invalidly signed `/chat` requests. The structured
  `/task` route requires `X-Internal-Token` when configured.
- The broker is the only component allowed to execute tools. Agents never call tools
  directly. The broker → MCP tools → edge chain uses service tokens. External
  irreversible writes without a valid task session require approval. Unknown tools are
  denied; missing grants fail closed.
- The broker is the only bus egress. Agents publish through `POST /v1/bus/send`;
  the broker redacts proprietary fields, seals the payload, and signs the envelope
  with its service key. The bus verifies that key and, with
  `BUS_REQUIRE_EGRESS=1`, rejects direct agent publishes. The broker can read egress
  plaintext; this is the documented cost of content inspection.
- GAL escalation requires an admin credential and maker ≠ checker. Auto-demotion triggers
  must remain enabled. Broker intent decisions require `X-Bridge-Token`.
- The bus rejects stale signed messages, unsealed `task.*` messages, and broadcasts of
  non-allowed message types.
- The audit chain is append-only and hash-chained; `verify` must detect tampering.
  `GET /v1/audit/checkpoint` returns a signed head hash for external anchoring.

## Container / cluster conventions

- Container runtime is **podman** (never call `docker` in scripts). Image names:
  `localhost/superbp/<service>:0.2.0`.
- kind uses `KIND_EXPERIMENTAL_PROVIDER=podman`.
- Every service exposes `GET /healthz` returning `{"status": "ok", "service": "<name>"}`
  and listens on `0.0.0.0:<port>` from `PORT` env.
- Containers run as non-root, with a `/data` volume for stateful services.
- Kubernetes exposure: only the airlock (operator) and mesh-hitl (human board) are
  NodePorts. Registry, broker, logistics-participants-core-systems, MCP tools, and agents are ClusterIP.
- Enrollment is closed when `ENROLLMENT_SECRET` is set; the demo manifests set a demo
  value, production must use a secret manager.

## Commit discipline

- Conventional commits: `feat(mesh): ...`, `fix(broker): ...`, `docs: ...`,
  `test(agents): ...`, `chore(platform): ...`.
- Never commit secrets, tokens, or generated `data/` directories.
