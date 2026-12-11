AGENTS.md

Guidance for AI coding agents (and humans) working in this repository. This repo follows
the [AAIF](https://www.agentic-ai-foundation.org) AGENTS.md convention.

## Project

Reference implementation of the SuperAI SuperBlueprint **Agent Mesh**: a control,
coordination, and trust plane for independent collaborating agents, with a PTC/GAL trust
layer, MCP tool integration, HITL approval, audit, and cloud/edge (kind-on-podman)
deployment. Use case: a global multi-tier supply-chain disruption with six independent
agents (buyer task owner + three vendors + two carriers) negotiating an
order across trust domains.

**The deployment is federated**: one airlock and one broker per organisation (six
organisations), each broker with its own MCP tools server and its own org-scoped
core-system credentials. Cross-organisation control (session grants out, read receipts
in) transits the airlocks: `owner broker -> own airlock -> peer airlock -> peer broker`.
**A broker never dials another broker or a foreign airlock** — there is no code path for
it, the broker's control surface accepts only its own airlock's signed forward, and in
podman mode brokers share no network with any other broker or foreign airlock.

**Read [`docs/CONTRACTS.md`](docs/CONTRACTS.md) before writing any service code.** It is
the single source of truth for ports, endpoints, message schemas, the PDP decision
matrix, the control protocol (SessionGrant / ReadReceipt / airlock relay), the broker
relay surface for sandboxed agents, and the GAL ladder. Do not break it; if a contract
must change, change the doc and all affected services in the same change.

**Read [`design.md`](design.md) before changing the trust model.** It defines the PTC
envelope, task sessions, the airlock trust seam, the threat model (T1–T19, with T19
documented as an unmitigated residual), and the residual risks. Security changes must
add or update a threat test.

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
- `mesh/` — shared control plane services (registry, bus, state), multi-homed for
  every organisation in podman mode. `mesh/hitl` is the board *software*; the
  instance (`hitl-buyer`) is deployed buyer-org-only.
- `trust/` — PTC/GAL trust plane: one airlock + one broker per org in `trust/airlock`
  and `trust/broker` (same images, `BROKER_ORG`/`AIRLOCK_ORG` env); plus the
  approval-bridge (relays the buyer broker's intents to HITL).
- `agents/` — the six logistics agents (`logistics-agents`), one per-org MCP tools
  server (`mcp-tools`, org toolsets), and the org-scoped mock vendor/carrier/procurement
  edge (`logistics-participants-core-systems`, `EDGE_ORG`).
- `platform/` — kind + manifests (generated: `gen_manifests.py`) + gateway +
  observability + `sandbox/agents.json` (the declarative sandbox profiles) +
  `openshell/` (OpenShell values for k8s sandboxes).
- `demo/`, `evals/` — scenario scripts, `verify_topology.sh` (proves the sandbox and
  no-broker-to-broker properties on a running stack), smoke tests, benchmarks.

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
- Test suites use fixed or dynamically-allocated stub-port blocks; when adding a suite,
  claim a free 289xx block and note it in the file (see `trust/airlock/tests/test_control.py`
  for the current map). Port collisions fail in confusing ways: the readiness probe
  cannot tell whose server answers.

## Testing rules

- Every service has pytest tests that run **offline** (no external network; LLM calls
  must go through `superbp_common.llm.LLMClient`, which falls back to deterministic
  output when no gateway is reachable — tests rely on the fallback).
- Use FastAPI `TestClient`. For cross-service tests, mock the peer with `httpx`
  `MockTransport` or run the peer app in-process via TestClient.
- The demo must be deterministic: seeded vendor/carrier data produces the known
  `VENDOR-EU + CARRIER-ALT` order (472,100 USD, 21-day ETA).
- The federated end-to-end suite (`agents/logistics-agents/tests/test_e2e_mesh.py`)
  runs the whole six-org topology in-thread; the control-plane suites
  (`trust/broker/tests/test_control.py`, `trust/airlock/tests/test_control.py`) drive
  grants, receipts, and every airlock service-profile gate.
- `evals/` contains the running-stack smoke test (skipped unless the stack is up) and
  the benchmark script.

## Topology (per organisation, six organisations)

```
agent (sandbox) ──▶ airlock-<org> ──▶ broker-<org> ──▶ mcp-<org> ──▶ core-<org>
                        │  ▲                │
   human (buyer only) ──┘  │                ├── shared: registry / bus / state / hitl / bridge / llm
   cross-org control:      │                └── LLM relay for the sandboxed agent
   broker-A → airlock-A → airlock-B → broker-B   (grants out, receipts in)
```

- Shared plane (podman): `mesh-registry`, `mesh-bus`, `mesh-state`, `mesh-hitl`,
  `approval-bridge`, `stub-llm`, `litellm`, multi-homed on every `superbp-org-<short>`
  network. `superbp-control` carries only the six airlocks.
- Agent sandbox (podman): the agent's only network is `superbp-sandbox-<short>`;
  its members are exactly {agent, own airlock, own broker}. `demo/verify_topology.sh`
  proves it from inside the containers.
- Port map: shared 8084/8099/4000/8100-8103; per-org blocks buyer 8080/8082/8090/8110/8111,
  vendor-eu 812x, vendor-apac 813x, vendor-us 814x, carrier-alt 815x, carrier-sea 816x
  (agent ports stay 8090-8097). Full table in `docs/CONTRACTS.md`.

## Security posture (do not weaken)

- Every mesh message is Ed25519-signed; p2p payloads are sealed (X25519); broadcast
  payloads use epoch group keys. Key material never leaves the owning process and is
  written with mode 0600.
- PTC envelopes are Ed25519-signed by their issuer. Unsigned, unknown-issuer, or invalid
  envelopes are treated as tainted, never ignored. Do not reintroduce caller-asserted
  taint as the source of truth.
- Taint is owned by the task owner's broker. The buyer creates a task session; the
  session token never leaves the buyer's organisation. Cross-org helpers reference the
  session by id and read under a **signed SessionGrant** issued by the owner broker;
  their own broker executes the read on its own org's system and returns a **signed
  ReadReceipt** to the owner broker (through the airlock control relay). The owner broker
  taints the session when receipt data crossed an org boundary, and must see a receipt
  for every issued grant before it decides a write. A fresh `session_id`, a caller-set
  `taint` field, or a forged envelope must not clear it. Only an admin reset can.
- Trust boundaries are per organisation. Each agent registers an `org`. A per-org broker
  serves only its own organisation's agents (403 otherwise) and decides only its own
  toolset (`BROKER_TOOLSET`). Each org's mcp-tools advertises only that org's tools
  (`MCP_TOOLSET`); each org's edge serves only that org's records (`EDGE_ORG`) — the
  buyer edge keeps an approved-supplier catalog for order validation but serves no
  quotes. Per-org service tokens (`MCP_TOOLS_TOKEN`, `CORE_SYSTEMS_TOKEN`) and admin
  tokens are distinct per organisation.
- **No broker-to-broker communication.** Cross-org control enters through the receiving
  organisation's airlock, which authenticates the relay hop (registry role=airlock),
  verifies the origin broker's signature (registry role=broker + org match), applies the
  service-profile gates (audience, schema, freshness, trust map, dedup), and signs the
  forwarded body to its local broker. The broker's `/v1/control/*` endpoints accept only
  its own airlock's signed forward. A broker presenting its own credentials there is
  rejected; in podman mode there is no route at all.
- The registry is the authority for identity, role, and organisation. Brokers and
  airlocks register service identities (role `broker` / `airlock`, capabilities
  `bus-egress`+`ptc-control` / `ptc-airlock`). The bus resolves the egress-signing
  broker by `X-Egress-Broker` header against the registry (one broker per org, many
  brokers on one bus). A PTC envelope whose `org` claim differs from the registry must
  taint the session as an organisation mismatch.
- The airlock's 9 gates run in order for both profiles: the human ingress (gate 5 trust
  map) and the cross-org control service profile (relay signature, audience, schema,
  freshness, origin-broker verification, dedup). A failure at any gate drops the message
  with the gate's drop reason. Gate 7 (injection screening) ships OFF by default for the
  human profile and is a no-op for structured control data — do not enable by default,
  it is a policy decision.
- The airlock signs the exact JSON body forwarded to the buyer. The buyer must reject
  unsigned, stale, or invalidly signed `/chat` requests, and must verify the issuer is
  its own organisation's airlock. The structured `/task` route requires
  `X-Internal-Token` when configured.
- The broker is the only component allowed to execute tools. Agents never call tools
  directly and cannot reach mcp-tools or any edge (podman sandbox, k8s NetworkPolicy,
  OpenShell egress allowlist). Agents reach ONLY their airlock and broker; registry,
  bus, state, heartbeat, and LLM traffic is relayed by the org broker (`/v1/relay/*`,
  same-org enforced). The broker → MCP tools → edge chain uses per-org service tokens.
  External irreversible writes without a valid task session require approval. Unknown
  tools and tools outside the org toolset are denied; missing grants fail closed.
- The broker is the only bus egress. Agents publish through `POST /v1/bus/send`;
  the broker redacts proprietary fields, seals the payload, and signs the envelope
  with its service key. The bus verifies that key against the named broker's registry
  record and, with `BUS_REQUIRE_EGRESS=1`, rejects direct agent publishes. The broker
  can read egress plaintext; this is the documented cost of content inspection.
- GAL escalation requires an admin credential and maker ≠ checker. Auto-demotion triggers
  must remain enabled. Broker intent decisions require `X-Bridge-Token`.
- The bus rejects stale signed messages, unsealed `task.*` messages, and broadcasts of
  non-allowed message types.
- The audit chain is append-only and hash-chained; `verify` must detect tampering.
  Every broker keeps its own chain; `GET /v1/audit/checkpoint` returns a signed head
  hash for external anchoring. Every taint source is recorded even when the session is
  already tainted (`session.taint_source`).

## Container / cluster conventions

- Container runtime is **podman** (never call `docker` in scripts). Image names:
  `localhost/superbp/<service>:0.2.0`.
- kind uses `KIND_EXPERIMENTAL_PROVIDER=podman`.
- Every service exposes `GET /healthz` returning `{"status": "ok", "service": "<name>"}`
  and listens on `0.0.0.0:<port>` from `PORT` env.
- Containers run as non-root, with a `/data` volume for stateful services.
- Kubernetes exposure: only the buyer org's airlock (operator) and hitl-buyer (human
  board) are NodePorts. The HITL board belongs to the organisation whose broker
  holds the write gate: `hitl-buyer` sits on the buyer org network only, with the
  approval-bridge as its sole mesh client; other organisations and sandboxed agents
  have no route to it (asserted by `demo/verify_topology.sh`). Everything else — including all brokers, mcp-tools servers,
  edges, agents, and the shared registry/bus/state — is ClusterIP. Manifests are
  generated (`platform/manifests/gen_manifests.py` from `platform/sandbox/agents.json`)
  and include NetworkPolicies mirroring the podman isolation.
- The sandbox profiles in `platform/sandbox/agents.json` are the declarative contract
  for agent egress (airlock + broker only); podman enforces them at L3, k8s via
  NetworkPolicy + OpenShell (`platform/openshell/`).
- Enrollment is closed when `ENROLLMENT_SECRET` is set; the demo manifests set a demo
  value, production must use a secret manager.

## Commit discipline

- Conventional commits: `feat(mesh): ...`, `fix(broker): ...`, `docs: ...`,
  `test(agents): ...`, `chore(platform): ...`.
- Never commit secrets, tokens, or generated `data/` directories.
