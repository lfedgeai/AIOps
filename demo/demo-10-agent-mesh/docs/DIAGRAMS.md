# Diagrams — architecture and demo flow

Mermaid diagrams for the Agent Mesh. View them on GitHub, in VS Code with a
Mermaid extension, or at <https://mermaid.live>. Ports are the local demo ports
(`demo/run_local.sh`, `demo/run_demo.sh`); in the kind cluster the same services
run in the namespace `superblueprint`.

This document contains two topologies:

- **Section 1 — federated target.** The blueprint shape: one airlock and one
  broker per organisation, each broker with its own MCP tools and core-system
  credentials, and broker-to-broker read receipts.
- **Section 2 — reference implementation.** What the code in this repo runs
  today: one airlock, one broker, one MCP tools server, and one mock
  core-systems service for all six agents. It is a deliberate central
  simplification, not the target. [`DESIGN-CHOICES.md`](DESIGN-CHOICES.md)
  section 3 explains the deviation and what conforming would involve.

The demo flow in section 3 and the animated version in
[`demo-flow.html`](demo-flow.html) follow the reference implementation. The
federated read path in section 3 shows how the target differs.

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
        BRIDGE["approval-bridge"]
        HITL["mesh-hitl<br/>human approval board"]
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
  direct broker-to-broker call that bypasses the airlock is not allowed.
- A helper broker that cannot reach the owner broker fails closed for session
  work. The owner broker must see the receipt before it decides a write.
- Each broker signs its own agents' egress. The shared bus verifies the broker
  key. The registry is the identity and organisation authority.
- The bus, registry, state, and HITL board can be shared infrastructure. The
  approvals must be scoped to the broker, intent, argument hash, and session.
- The reference implementation collapses these pairs into one central pair, as
  section 2 shows.

## 2. Reference implementation — central simplification

The code in this repo runs one airlock, one broker, one MCP tools server, and one
mock `logistics-participants-core-systems` service for all six agents. One broker
holds credentials for every participant's systems. This is deliberate: one
enforcement point is easier to test, audit, and demo deterministically. It is
not the target multi-party topology.

```mermaid
flowchart LR
    PRIYA["Priya"] --> AIR["one airlock :8082<br/>human ingress only"]
    AIR --> AGENTS["six agents / six orgs"]
    AGENTS --> BROKER["one broker :8080<br/>all orgs, all tool credentials<br/>session authority + egress"]
    BROKER --> MCP["one mcp-tools :8095"]
    MCP --> EDGE["one mock core-systems :8096<br/>all participants"]
    BROKER --> BUS["one bus :8101"]
    BUS --> AGENTS
    AGENTS --> REG["one registry :8100"]
    BROKER --> BRIDGE["approval-bridge"] --> HITL["mesh-hitl"]
    AGENTS --> STATE["mesh-state :8102"]
```

What this topology gives up:

- The central broker can read every participant's data. In the target, each
  broker can read only its own organisation's systems.
- The central broker is a single trust anchor for taint, grants, audit, and
  egress. In the target, these are per organisation and the task owner's broker
  coordinates the session.
- The single mock core-systems service stands in for all participants. In the
  target, each participant has its own system of record and its own MCP tools.

## 3. Demo flow

The scenario is deterministic: the seeded data always produces order
`ORD-0001` with `VENDOR-EU + CARRIER-ALT`, 472,100 USD, 21-day ETA.

### Reference implementation — end-to-end

This is the path the running code and the animated flow use. One broker serves
the buyer, vendors, and carriers. The broker executes every tool call against
the single mock core-systems service.

```mermaid
sequenceDiagram
    autonumber
    actor P as Priya (human)
    participant A as airlock :8082
    participant B as buyer-agent :8090
    participant R as mesh-registry :8100
    participant BUS as mesh-bus :8101
    participant V as vendor/carrier agents
    participant BR as broker :8080
    participant AB as approval-bridge :8084
    participant H as mesh-hitl :8103
    participant M as mcp-tools :8095
    participant E as logistics-participants-core-systems :8096

    P->>A: POST /chat "10,000 x ELEC-1000 to Rotterdam in 21 days"
    A->>A: 9 gates (auth, identity, schema, freshness,<br/>trust map, dedup, injection screen, stamp, emit)
    A->>B: signed body, PTC envelope (trusted, human)
    B->>BR: create task session (broker-owned token)
    B->>R: discover vendors + carriers by capability
    B->>BR: publish rfq.request / route.request (plaintext)
    BR->>BUS: redact + sign + seal (p2p)
    BUS->>V: sealed messages
    V->>BR: get_vendor_quotes / get_carrier_quotes (task token)
    BR->>M: execute the read
    M->>E: fetch the org's data
    E-->>M: quote
    M-->>BR: result + signed PTC envelope
    BR-->>V: result (internal to helper org, untainted)
    V->>BR: publish rfq.quote / route.quote (plaintext)
    BR->>BUS: redact + sign + seal (p2p)
    BUS->>B: replies with helper PTC envelopes
    B->>BR: verify PTC envelopes
    BR-->>B: cross-org reads -> session TAINTED
    B->>B: deterministic synthesis (structured fields only)<br/>pick VENDOR-EU + CARRIER-ALT
    B->>BR: place_order (irreversible write)
    BR-->>AB: require_approval (GAL gate: tainted external write)
    AB->>H: create HITL intent H-0001
    P->>H: approve H-0001 (name recorded, immutable)
    H-->>AB: decision
    AB-->>BR: approved (maker != checker)
    BR->>M: execute place_order (service token)
    M->>E: place order (edge token)
    E-->>M: ORD-0001 / PO-0001 / SH-0001
    B->>BR: get_order (verification)
    BR-->>B: order matches proposal, verified
    B->>BR: publish task.completed
    BR->>BUS: sign + group-seal
    BUS-->>V: task.completed broadcast
    Note over BR: egress audit, tool decisions,<br/>hash-chained; signed checkpoint at head
```

### Federated target — cross-organisation read

This is the target path. The helper agent calls its own broker. That broker
reads its own organisation's system and sends a signed read receipt to the task
owner's broker through the owner's airlock. The owner broker is the only
component that taints the session.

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
    BBR->>VAIR: signed session grant<br/>(task, audience, tools, expiry)
    VAIR->>VBR: authenticate remote broker, sign, forward
    VAG->>VBR: get_vendor_quotes (session grant)
    VBR->>VBR: verify grant, audience, caller org, tool allowlist
    VBR->>VMCP: execute the read
    VMCP->>VCORE: read own inventory
    VCORE-->>VMCP: quote
    VMCP-->>VBR: result
    VBR->>BAIR: signed read receipt<br/>(session, caller org, data org, result hash)
    BAIR->>BBR: authenticate remote broker, sign, forward
    BBR->>BBR: taint if the data org differs<br/>from the owner org
    VBR-->>VAG: result + signed PTC envelope
    VAG->>VBR: publish rfq.quote
    VBR->>BUS: redact + sign + seal
    BUS-->>BAIR: sealed quote
    BAIR-->>BAG: screened quote
```

The owner broker never calls the vendor's MCP tools or inventory system. It
decides the write from its own session state and the receipts it has received.
The buyer broker reaches the vendor broker through the vendor airlock, and the
vendor broker reaches the buyer broker through the buyer airlock. The airlock is
the only ingress, so a broker-to-broker call cannot bypass it.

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
