# Diagrams — architecture and demo flow

Mermaid diagrams for the Agent Mesh. View them on GitHub, in VS Code with a
Mermaid extension, or at <https://mermaid.live>. Ports are the local demo ports
(`demo/run_local.sh`, `demo/run_demo.sh`); in the kind cluster the same services
run in the namespace `superblueprint`.

This document contains two views of the same topology:

- **Section 1 — federated target.** The blueprint shape: one airlock and one
  broker per organisation, each broker with its own MCP tools and core-system
  credentials, and broker-to-broker read receipts.
- **Section 2 — reference implementation (now federated).** What the code in
  this repo runs: exactly that shape — six airlock/broker/mcp-tools/edge
  quadruples, one per organisation, plus the shared registry/bus/state and the
  buyer org's approval plane (hitl-buyer + approval-bridge).
  The one tightening over the drawn target: cross-org control relays
  **airlock-to-airlock** (`broker → own airlock → peer airlock → peer broker`),
  so a broker never dials a foreign airlock either — brokers share no network
  with any other broker or airlock.

The demo flow in section 3 and the animated version in
[`demo-flow.html`](demo-flow.html) follow the reference implementation.

## 1. Federated target — one broker and airlock per organisation

The mesh has six independent organisations. Each organisation runs its own
ingress airlock, egress broker, MCP tools, and core-system connection. The task
owner's broker is the only session authority. A helper broker reads only its own
organisation's systems and sends a signed read receipt to the owner broker. The
owner broker never calls a vendor's or carrier's system.

```mermaid
flowchart TB
    subgraph HUMAN["Human"]
        PRIYA["Priya<br/>procurement manager"]
        ADMIN["Admin<br/>(per-organisation GAL/reset)"]
    end

    subgraph BUYER["Buyer org"]
        BAIR["buyer airlock<br/>9 gates, signs PTC"]
        BAG["buyer-agent<br/>task owner"]
        BBR["buyer broker<br/>session authority<br/>taint + GAL + write"]
        BMCP["buyer MCP tools"]
        BCORE["buyer procurement<br/>system of record"]
        BRIDGE["approval-bridge"]
        HITL["hitl-buyer<br/>human approval board<br/>(buyer org)"]
    end

    subgraph VENDOR["Vendor EU org<br/>(same pattern for APAC and US)"]
        VAIR["vendor-eu airlock"]
        VAG["vendor-eu agent"]
        VBR["vendor-eu broker<br/>own inventory credentials"]
        VMCP["vendor-eu MCP tools"]
        VCORE["vendor-eu inventory<br/>system of record"]
    end

    subgraph CARRIER["Carrier ALT org<br/>(same pattern for SEA)"]
        CAIR["carrier-alt airlock"]
        CAG["carrier-alt agent"]
        CBR["carrier-alt broker<br/>own booking credentials"]
        CMCP["carrier-alt MCP tools"]
        CCORE["carrier-alt booking<br/>system of record"]
    end

    subgraph MESH["Shared mesh plane"]
        REG["mesh-registry<br/>identity + org authority"]
        BUS["mesh-bus<br/>signed + sealed relay"]
        STATE["mesh-state<br/>task state KV"]
    end

    PRIYA --> BAIR
    BUS --> BAIR
    BAIR --> BAG
    BAG --> BBR
    BBR --> BMCP
    BMCP --> BCORE
    BBR --> BUS
    BBR -. "signed session grant" .-> VAIR
    VAIR --> VBR
    BBR -. "signed session grant" .-> CAIR
    CAIR --> CBR
    BUS --> VAIR
    VAIR --> VAG
    VAG --> VBR
    VBR --> VMCP
    VMCP --> VCORE
    VBR --> BUS
    VBR -. "signed read receipt<br/>session, caller org,<br/>data org, hash" .-> BAIR
    BUS --> CAIR
    CAIR --> CAG
    CAG --> CBR
    CBR --> CMCP
    CMCP --> CCORE
    CBR --> BUS
    CBR -. "signed read receipt" .-> BAIR
    BAIR --> BBR
    BAG & VAG & CAG & BBR & VBR & CBR -- "enroll / discover" --> REG
    BAG --> STATE
    BBR --> BRIDGE
    BRIDGE --> HITL
    PRIYA -. "approve / reject" .-> HITL
    ADMIN --> BBR
```

Key invariants for the target:

- One airlock and one broker per organisation, not per agent. An organisation
  with several agents still runs one pair.
- Each broker holds only its own organisation's MCP and core-system credentials.
  The buyer broker cannot read a vendor's inventory or a carrier's booking
  system.
- The task owner's broker owns the task session, the taint state, the grants,
  and the write decision. Helper brokers execute reads for their own
  organisation and send signed receipts to the owner broker.
- Broker-to-broker control calls enter through the receiving organisation's
  airlock. The airlock authenticates the remote broker, applies the service
  profile of the 9 gates, and signs the forwarded body to the local broker. A
  direct broker-to-broker call that bypasses the airlock is not allowed. (The
  reference implementation tightens this further: control relays
  **airlock-to-airlock**, so a broker dials no foreign component at all —
  see section 2.)
- A helper broker that cannot reach the owner broker fails closed for session
  work. The owner broker must see the receipt before it decides a write.
- Each broker signs its own agents' egress. The shared bus verifies the broker
  key. The registry is the identity and organisation authority.
- The bus, registry, and state can be shared infrastructure. **The HITL
  board belongs to the organisation whose broker holds the write gate**: it
  decides that org's irreversible writes with that org's humans, so it sits
  inside the org's boundary (in the reference implementation: `hitl-buyer` on
  the buyer org network only, humans via the published port, the
  approval-bridge as its only mesh client). The board software is shared —
  one image — but the instance is org-owned, and other organisations have no
  route to it. Approvals are always scoped to the broker, intent, argument
  hash, and session.
- **The boundary rule:** traffic that crosses an organisation boundary
  transits an airlock; traffic to the shared mesh plane (registry, bus, state,
  HITL) is direct. The registry is the **trust anchor**: brokers, airlocks,
  and the bus all resolve signing keys and verify tokens against it, so it
  must be directly reachable by every trust-plane component — the verifier of
  gates cannot itself sit behind a gate. It is secured by its own controls
  (enrollment, token verification, fail-closed on unreachability), not by
  network position, and it holds only public material: keys, orgs, roles.
- The reference implementation runs this federated shape; section 2 documents
  its deltas — sandboxed agents (discovery, onboarding, and inbox traffic
  relayed through the org broker), the airlock-to-airlock control relay, and
  the concrete shared-plane reachability rules.

## 2. Reference implementation — federated, one pair per organisation

The code in this repo runs the target topology: one airlock, one broker, one
MCP tools server, and one org-scoped core-systems instance **per organisation**
(six organisations), plus the shared registry/bus/state/LLM gateway and the
buyer org's own approval plane: `hitl-buyer` and the approval-bridge, on the
buyer org network only.
Each broker holds only its own organisation's tool credentials and decides only
its own toolset; each edge serves only its own organisation's records (the
buyer edge keeps an approved-supplier catalog for order validation).

```mermaid
flowchart LR
    PRIYA["Priya"] --> BAIR["buyer airlock :8082<br/>9 gates, signs PTC"]
    BAIR --> BAG["buyer-agent :8090<br/>(sandboxed)"]
    BAG --> BBR["buyer broker :8080<br/>session authority, toolset=buyer"]
    BBR --> BMCP["buyer mcp :8110"]
    BMCP --> BCORE["buyer edge :8111<br/>supplier catalog + orders"]
    BBR --> REG["registry :8100<br/>trust anchor — direct"]
    BBR --> BUS["bus :8101"]
    BBR --> BRIDGE["approval-bridge<br/>(buyer org)"] --> HITL["hitl-buyer :8103<br/>buyer org board"]
    VAGs["vendor/carrier agents<br/>(sandboxed)"] --> VBRs["vendor/carrier brokers<br/>(own toolsets + credentials)"]
    VBRs --> VMCPs["org mcp-tools"] --> VCOREs["org edges<br/>(own records only)"]
    VBRs --> REG
    VBRs --> BUS
    BUS -. "sealed delivery — agents pull<br/>inboxes via their broker relay" .-> VAGs
    BBR -. "session grants: broker -> OWN airlock" .-> BAIR
    BAIR -. "control network (airlocks only)" .-> VAIRs["vendor/carrier airlocks"]
    VAIRs -. "gated forward" .-> VBRs
    VBRs -. "read receipts: broker -> OWN airlock" .-> VAIRs
```

Agent sandbox (podman; the declarative contract is
`platform/sandbox/agents.json`): each agent's only network is
`superbp-sandbox-<org>` — reachable: its own airlock and broker, nothing else.
All registry/bus/state/LLM traffic is relayed by the org broker. The control
network `superbp-control` carries only the six airlocks; brokers share no
network with any other broker or airlock, so broker-to-broker is impossible at
L3 (verified by `demo/verify_topology.sh`). Kubernetes mirrors this with
NetworkPolicies + OpenShell sandbox values.

### Who reaches what (the boundary rule, concretely)

| From | Shared plane (registry / bus / state / llm) | Own org's tools + edge (buyer: + hitl-buyer) | Other orgs' anything |
|---|---|---|---|
| agent (sandboxed) | via broker **relay** only (`/v1/relay/*`) | nothing | nothing |
| broker | **direct**, on the org network | **direct** — executing its org's tools is the broker's job | **nothing** — only its own airlock's control relay |
| airlock | registry **direct** (gate 5 resolves origin keys from it) | — | the control network: other **airlocks** only |

Why brokers reach the registry directly instead of through their airlock: the
registry is the **trust anchor** that makes every gate verifiable — the
airlock's own gate 5 resolves the origin broker's public key from it, so the
anchor cannot sit behind the gate it enables. It is secured as an anchor
(enrollment control, token HMACs, fail-closed semantics — an unreachable
registry makes brokers refuse decisions with `503 RegistryUnavailable` rather
than trust callers blindly) and holds only public material: keys, orgs, roles.
The remaining blast radius of a compromised broker via the registry is bounded:
it can read public records and onboard new identities if it holds the
enrollment secret (see residuals below), but it cannot forge tokens, retire
other identities, or reach any other organisation's components.

The same reasoning, applied to the HITL board, decides its ownership. The
board is not a neutral party in anyone's trust decision: it executes **one
org's** GAL gates with **that org's** humans (maker ≠ checker is agent-vs-human
*within* the owner org; no cross-org human interaction exists in the model).
So unlike the registry (neutral authority) and the bus (carries traffic
between endpoints), the board has no neutrality requirement — and deploying
it as shared plane created an asymmetric risk: an unauthenticated board
reachable from all six org networks meant any org's compromised component
could approve the buyer's writes. `hitl-buyer` therefore sits on the buyer org
network only; its reachable set is the approval-bridge (its only mesh client)
plus the human via the published port. The board software stays shared — one
`mesh-hitl` image — the instance is org-owned. `demo/verify_topology.sh`
asserts all of this: foreign-org components and agents cannot reach
`hitl-buyer`; the bridge can.

What this still leaves open (documented residuals):

- The shared registry/bus/state are common infrastructure. A fully
  partitioned mesh would replicate or federate them too.
- The buyer org's edge holds a supplier **catalog** (approved prices) for order
  validation; live quotes still belong to the vendor/carrier organisations.
- The agent → broker leg is plaintext HTTP in the demo (production must add
  mTLS); the broker relays (and can therefore see) agent traffic to the shared
  plane, including the LLM relay.
- Brokers hold `ENROLLMENT_SECRET` for lazy self-onboarding, so a compromised
  broker can mint new mesh identities. Production should pre-provision broker
  identities (operator-run onboarding) instead of giving runtime components
  enrollment credentials.

## 3. Demo flow

The scenario is deterministic: the seeded data always produces order
`ORD-0001` with `VENDOR-EU + CARRIER-ALT`, 472,100 USD, 21-day ETA.

### End-to-end (the implemented federated flow)

One broker per organisation. The owner broker issues signed session grants
through the airlock control relay; helper brokers read their OWN org systems
under the grants and return signed read receipts to the owner broker.

```mermaid
sequenceDiagram
    autonumber
    actor P as Priya (human)
    participant A as buyer airlock :8082
    participant B as buyer-agent :8090 (sandboxed)
    participant R as mesh-registry :8100
    participant BUS as mesh-bus :8101
    participant V as vendor/carrier agents (sandboxed)
    participant HBR as helper brokers (one per org)
    participant HAIR as helper org airlocks
    participant BR as buyer broker :8080 (session authority)
    participant AB as approval-bridge :8084
    participant H as hitl-buyer :8103
    participant M as buyer mcp-tools :8110
    participant E as buyer edge :8111 (order book)

    P->>A: POST /chat "10,000 x ELEC-1000 to Rotterdam in 21 days"
    A->>A: 9 gates (auth, identity, schema, freshness,<br/>trust map, dedup, injection screen, stamp, emit)
    A->>B: signed body, PTC envelope (trusted, human)
    B->>BR: create task session (broker-owned token, never shared)
    B->>BR: discover + issue session grants for helper orgs
    BR->>A: control relay: signed SessionGrant per helper org
    A->>HAIR: relay hop (airlock-signed)
    HAIR->>HBR: service-profile gates, signed forward, grant stored
    B->>BR: publish rfq.request / route.request (plaintext)
    BR->>BUS: redact + sign + seal (p2p, X-Egress-Broker)
    BUS->>V: sealed messages (inboxes; agents pull via broker relay)
    V->>HBR: get_vendor_quotes / get_carrier_quotes (session_id, no token)
    HBR->>HBR: verify grant: audience, tools, expiry
    HBR->>HBR: execute read on OWN org system (internal, untainted here)
    HBR->>HAIR: control relay: signed ReadReceipt
    HAIR->>A: relay hop (airlock-signed)
    A->>BR: service-profile gates, signed forward, receipt recorded
    BR->>BR: data org ≠ owner org -> session TAINTED
    HBR-->>V: result + broker PTC envelope
    V->>HBR: publish rfq.quote / route.quote
    HBR->>BUS: redact + sign + seal (p2p)
    BUS->>B: replies with helper PTC envelopes
    B->>B: deterministic synthesis (structured fields only)<br/>pick VENDOR-EU + CARRIER-ALT
    B->>BR: place_order (task session + envelopes)
    BR-->>AB: require_approval (GAL gate: tainted cross-org write)
    AB->>H: create HITL intent H-0001
    P->>H: approve H-0001 (name recorded, immutable)
    H-->>AB: decision
    AB-->>BR: approved (maker != checker)
    BR->>M: execute place_order (buyer org service token)
    M->>E: place order (buyer edge token)
    E-->>M: ORD-0001 / PO-0001 / SH-0001
    B->>BR: get_order (verification)
    BR-->>B: order matches proposal, verified
    B->>BR: publish task.completed
    BR->>BUS: sign + group-seal
    BUS-->>V: task.completed broadcast (inbox pull via broker relay)
    Note over BR,HBR: six audit chains (one per broker),<br/>hash-chained; signed checkpoints
```

### Cross-organisation read (detail)

This is the implemented path, tightened over the original blueprint drawing:
the owner broker hands the grant to its OWN airlock, which relays to the helper
org's airlock — a broker never dials a foreign airlock or broker directly.

```mermaid
sequenceDiagram
    autonumber
    participant BAG as buyer-agent
    participant BBR as buyer broker<br/>(session authority)
    participant BAIR as buyer airlock
    participant VAG as vendor-eu agent
    participant VBR as vendor-eu broker
    participant VAIR as vendor-eu airlock
    participant VMCP as vendor-eu MCP tools
    participant VCORE as vendor-eu inventory
    participant BUS as shared bus

    BAG->>BBR: create task session
    BBR->>BAIR: control relay: signed session grant<br/>(task, audience, tools, expiry)
    BAIR->>VAIR: relay hop (origin-airlock-signed)
    VAIR->>VBR: 9 service-profile gates, sign, forward
    VAG->>VBR: get_vendor_quotes (session_id from the RFQ)
    VBR->>VBR: verify grant, audience, caller org, tool allowlist
    VBR->>VMCP: execute the read
    VMCP->>VCORE: read own inventory
    VCORE-->>VMCP: quote
    VMCP-->>VBR: result
    VBR->>VAIR: control relay: signed read receipt<br/>(session, caller org, data org, result hash)
    VAIR->>BAIR: relay hop (origin-airlock-signed)
    BAIR->>BBR: service-profile gates, sign, forward
    BBR->>BBR: taint: data org differs<br/>from the owner org
    VBR-->>VAG: result + signed PTC envelope
    VAG->>VBR: publish rfq.quote
    VBR->>BUS: redact + sign + seal
    BUS-->>BAG: sealed quote (via the buyer's broker egress relay)
```

The owner broker never calls a vendor's MCP tools or inventory system. It
decides the write from its own session state and the receipts it has received,
and must see a receipt for every issued grant before deciding a write.

## 4. The taint rule in one picture

Taint is owned by the task owner's broker. A helper broker's read from its own
organisation is internal and untainted at that broker. The owner broker taints
the task session when data arrives from a different organisation.

```mermaid
flowchart TD
    READ["Helper broker executes a read for its own agent"] --> SAME{"caller org == data org?"}
    SAME -- "yes (internal read)" --> INTERNAL["untainted at the helper broker"]
    SAME -- "no (cross-org read)" --> CROSS["marked external by the helper broker"]
    INTERNAL --> RECEIPT["signed read receipt to the task owner broker"]
    CROSS --> RECEIPT
    RECEIPT --> OWNER{"owner broker:<br/>data org == owner org?"}
    OWNER -- "yes" --> CLEAN["untainted"]
    OWNER -- "no" --> TAINT["task session tainted<br/>(whatever the sender's label says)"]
    TAINT --> GAL["irreversible tool call -><br/>GAL require_approval"]
    GAL --> HITLGATE["human approves exact arguments"]
    HITLGATE --> EXEC["owner broker executes"]
    CLEAN --> AUTO["read-only tools run without approval"]
```

A fresh `session_id`, a caller-set `taint` field, or a forged envelope cannot
clear the taint. Only an admin reset at the owner broker can.
