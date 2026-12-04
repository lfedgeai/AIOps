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

## 3. Known deviation from the blueprint topology

The use-case blueprint ([`use-cases/logistics.md`](../use-cases/logistics.md))
describes every mesh node as an agent plus a **policy sidecar** with two
functions: an *ingress/airlock* (mTLS, schema validation, injection
classifiers, quotas) and an *egress/broker* (signing, policy decisions). Read
as a topology, that is **one ingress airlock per broker and one egress broker
per agent**: each organisation runs its own enforcement pair around its agent.

**This reference implementation does not do that.** It centralises both
functions:

- there is **one airlock**, at the human seam (Priya → buyer), not one per
  broker;
- there is **one broker** for all six agents. It is both the tool executor and
  the bus egress, not one egress broker per agent.

The egress function itself is implemented: agents publish through the broker,
which applies content policy and signs the envelope. What is still centralised
is the deployment shape, not the function. The target is drawn in
[`DIAGRAMS.md`](DIAGRAMS.md) section 1: one airlock and one broker per
organisation, each with its own MCP tools and core-system credentials, and
signed read receipts between helper brokers and the task owner's broker through
the receiving organisation's airlock. Broker-to-broker calls do not bypass the
airlock.

This deviation predates the documentation and was a deliberate simplification
of the reference implementation, not an accident:

- one enforcement point is easier to test, audit, and demo deterministically;
- the taint rule needs a vantage point that sees a whole task session, and in
  a centralised deployment that vantage point exists by construction;
- the demo fits on one machine as local processes or containers;
- the single mock core-systems service can stand in for every participant's
  system of record, so one broker can exercise every read and write. The central
  broker therefore holds credentials for every participant's systems. A real
  deployment must not do that.

**What conforming would involve.** Each organisation's agent would be fronted
by its own ingress airlock and its own egress broker; task sessions would
compose across broker boundaries; org attribution and taint would be agreed
between brokers rather than computed in one place. Section 2c above describes
this federated shape and when to choose it. The contract change rule in
`AGENTS.md` applies: such a restructure must change `docs/CONTRACTS.md` and
the affected services in the same change.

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
