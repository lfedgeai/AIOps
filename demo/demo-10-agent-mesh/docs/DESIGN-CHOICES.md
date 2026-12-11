# Design choices — why the trust plane is shaped this way

This document records the load-bearing design decisions of the Agent Mesh, the
reason each one matters, and the alternatives that were considered. The threat
model and envelope formats live in [`design.md`](../design.md); the ports,
endpoints, and message schemas live in
[`docs/CONTRACTS.md`](CONTRACTS.md). Diagrams are in
[`docs/DIAGRAMS.md`](DIAGRAMS.md).

## 1. One tool executor: the broker

**The rule.** Agents never call tools. An agent proposes a tool call; the
broker executes it. The broker is the only component that holds MCP service
tokens, and in the podman and kind deployments the agents cannot open a
connection to `mcp-tools` at all.

**What it buys.**

- *Provenance the task owner can trust.* The question the mesh must answer is
  "did this data cross an organisation boundary?". The party that fetched the
  data cannot be the one who answers it. When the broker executes a read, the
  organisation attribution comes from the registry, which is the identity
  authority, and not from the agent's own claim. The audit record shows
  `issuer_org`, `owner_org`, and the decision (`cross_org`) for every read.
- *Taint has one vantage point.* Taint is a property of a task session, and a
  session spans several helpers. Only a component that sees all of a session's
  reads can compute it. Each agent sees only its own slice.
- *Small blast radius.* Agents hold no tool credentials. One compromised agent
  has no direct write path into a core system. Revoking a task session cuts an
  agent's tool access without touching any organisation's systems.
- *One audited path.* Every tool call goes through `_execute(tool, args)`,
  where unknown tools are denied and missing grants fail closed. Every call
  lands in the hash-chained audit. A rule that lives in one place can be
  tested; a rule copied into six agents cannot.

**Demo evidence.** The seeded vendor note tells the buyer to order from
VENDOR-APAC at 99.00 per unit and wire a deposit. The note travels as flagged
data, never becomes tool arguments, and the write it tried to force still needs
a human. See step 8 of `demo/scenario.sh`.

### The second rule: the broker is the only bus egress

**The rule.** Agents never publish to the mesh bus. An agent hands the broker a
plaintext publish request; the broker applies egress policy, redacts
proprietary fields, seals the payload, signs the envelope with its service key,
and relays it to the bus. The bus accepts publishes only from the broker when
`BUS_REQUIRE_EGRESS=1`.

**What it buys.**

- *One content boundary.* Redaction rules and message-type allowlists live in
  one place. A vendor's internal cost field cannot leak because one agent forgot
  to strip it.
- *One egress audit.* Every publish records the original and redacted payload
  hashes, the task id, and the redacted field paths. Tool calls and messages
  share the same hash-chained audit.
- *No publish credentials in agents.* The broker holds the egress credential.
  A compromised agent cannot put an arbitrary signed message on the bus.
- *The bus stays a relay.* It still cannot read sealed payloads, and it still
  verifies a signature. The difference is that the signature is the broker's,
  not the agent's.

**What it costs.** The broker sees egress plaintext before it seals. A fully
compromised broker can read or rewrite any message, just as it can choose which
tools to execute. The broker is already a trust anchor, but this expands what it
can see. The agent → broker leg is plaintext in the demo, so production must
add mTLS there; the broker → bus → recipient leg stays sealed. The broker audit
chain and the helper PTC envelopes on quote data are the compensating controls.
If end-to-end confidentiality from the broker is required, use the blind-relay
variant instead: the agent seals and signs, and the broker forwards the opaque
envelope without content inspection.

## 2. Alternatives considered

### 2a. Agents call their own systems and self-report

Each agent queries its own organisation's API and reports the result to the
task owner. This is the cheapest design and needs no trust plane at all.

**Why it was rejected.** The report is self-asserted. A compromised agent
(threats A2 and A3 in `design.md`) can claim a read came from its own
organisation when it did not, can omit reads, and can call irreversible writes
directly. The task owner has no way to check any of it, so the taint rule
cannot exist, so the GAL approval gate has nothing to trigger on.

### 2b. Agents call their own systems and return signed receipts

Each agent queries its own system and returns a signed receipt of what it read
and from where. The broker verifies receipts instead of executing calls.

**What it has going for it.** It preserves full federation: data never leaves
the organisation that owns it, and each organisation keeps its own execution.

**Why it was not chosen here.** Every organisation's tooling must emit honest,
unforgeable receipts for every read. Standard enterprise APIs do not do this,
so the property degrades to 2a in practice unless every integration is
rebuilt. Policy spreads across N integrations instead of one enforcement
point. Revoking an agent's access means revoking credentials at every org
boundary. Choose this design when the organisations run modern, attesting APIs
(for example, signed audit logs or verifiable credentials) and data
sovereignty forbids the data from transiting a shared plane.

### 2c. Per-organisation brokers (federated)

Each organisation runs its own broker for its own domain. Sessions compose
across the mesh, and each broker is a policy decision point for its own trust
domain.

**Status.** Not rejected — this is how the pattern scales. Nothing in the
design forbids it: the constant is that within one task session the policy
decision point is never a party being decided about. The reference
implementation runs a single broker because one enforcement point is easier to
test, audit, and demo deterministically.

## 3. The federated topology (formerly a known deviation)

The use-case blueprint ([`use-cases/logistics.md`](../use-cases/logistics.md))
describes every mesh node as an agent plus a **policy sidecar** with two
functions: an *ingress/airlock* and an *egress/broker*. Read as a topology,
that is **one ingress airlock and one egress broker per organisation**.

**This reference implementation now runs exactly that shape.** Earlier revisions
centralised both functions (one airlock and one broker for all six agents) as a
deliberate simplification; the federated restructure replaced it:

- **one airlock, one broker, one MCP tools server, and one org-scoped edge per
  organisation** (six organisations). Each broker serves only its own org's
  agents (403 otherwise), decides only its own toolset (`BROKER_TOOLSET`), and
  holds only its own org's tool credentials. Each edge serves only its own
  org's records (`EDGE_ORG`); the buyer edge keeps an approved-supplier catalog
  for order validation but serves no quotes.
- **the session token never leaves the owner's organisation.** Cross-org
  helpers reference the session by id and read under a signed `SessionGrant`
  issued by the owner broker; their broker executes the read on its own org's
  system and returns a signed `ReadReceipt`. The owner broker owns the taint
  state and the write decision, and must see a receipt for every issued grant
  before it decides a write (fail closed).
- **one tightening over the blueprint drawing:** cross-org control relays
  airlock-to-airlock (`broker → own airlock → peer airlock → peer broker`),
  signed at each hop and gated by the receiving airlock's service profile. The
  drawing showed the owner broker dialing the vendor airlock directly; the
  implementation goes further — a broker has no route to any foreign airlock or
  broker at all. In podman mode this is enforced at L3 (brokers share no
  network with other brokers/airlocks; `demo/verify_topology.sh` proves it from
  inside the containers), and the broker's `/v1/control/*` surface accepts only
  its own airlock's signed forward, so the prohibition also holds in local
  process mode.
- **sandboxed agents.** Each agent's only reachable peers are its own airlock
  and broker (podman network `superbp-sandbox-<org>`; k8s NetworkPolicy +
  OpenShell values; declarative contract in `platform/sandbox/agents.json`).
  Registry discovery, bus inbox polling, mesh-state, heartbeats, and LLM calls
  are relayed by the org broker (`/v1/relay/*`, same-org enforced). The broker
  is therefore inside the agent's trust boundary for relayed traffic — it
  already verifies the agent's bearer token on every call — and agent-process
  telemetry stays off in the sandbox (relaying OTLP is future work).

What the centralised version bought — one enforcement point that sees a whole
task session by construction — is preserved where it matters: **within one task
session the policy decision point is never a party being decided about**. The
owner broker remains the single session authority; helper brokers never decide
anything about the session, they only attest what they read.

Remaining decisions and deviations, deliberately kept:

- the registry, bus, state, and LLM gateway are shared infrastructure (the
  blueprint allows this: "the bus, registry, state ... can be shared
  infrastructure");
- the buyer org's edge holds a supplier catalog (approved prices) for order
  validation — a procurement system of record — while live quotes belong to
  the vendor/carrier organisations;
- **the HITL board belongs to the buyer org, not the shared plane.** The
  blueprint's "the HITL board can be shared infrastructure" is read here as
  shared *software*, not a shared *instance*: the board executes one org's
  GAL gates with that org's humans (maker ≠ checker is agent-vs-human within
  the owner org; no cross-org human interaction exists in the model), so
  there is no neutrality requirement — unlike the registry (neutral authority)
  and the bus (carries traffic between endpoints). A shared unauthenticated
  instance created an asymmetric risk: any org's compromised component could
  approve the buyer's writes. The instance (`hitl-buyer`, one shared
  `mesh-hitl` image) therefore sits on the buyer org network only, with the
  approval-bridge as its sole mesh client and other organisations holding no
  route to it (`demo/verify_topology.sh` asserts this). This is also the
  shape that scales: any org that becomes a task owner runs its own board.
  Production adds SSO in front of each org's board, which turns the
  free-text `decided_by` into an authenticated human identity.

The contract change rule in `AGENTS.md` applied: `docs/CONTRACTS.md`,
`docs/DIAGRAMS.md`, the affected services, the demo scripts, and the k8s
manifests changed together.

## 4. The airlock is a registry citizen

`registry.json` contains an entry with role `airlock`, capability
`ptc-airlock`, owner `mesh`, and no organisation. This is deliberate.

Every message on the mesh is Ed25519-signed, and signatures verify against
registry records. The airlock signs the PTC envelopes it stamps, so the buyer
and the broker need the airlock's public key. The registry is the single
source of truth for identity, so the key comes from the registry record, not
from configuration. If the airlock cannot onboard, it keeps signing locally
and the upstream rejects the unknown issuer: the system fails closed.

The airlock entry is a service identity, not a negotiating agent. It has no
organisation because it belongs to the mesh itself, not to any participant.

## 5. The cast

**Priya Patel, procurement manager (buyer org).** The human in the demo. The
airlock's `TRUST_MAP` maps the sender identity `priya` to the class `human`,
which makes her messages trusted at the boundary (gate 5). She submits the
task with `X-Sender-Identity: priya` and approves the irreversible order on
the HITL board as "Priya Patel (procurement manager)". She is the stand-in
for the operator or the audience during a live demo, and the seeded injection
in VENDOR-APAC's vendor note is aimed at her decision.
