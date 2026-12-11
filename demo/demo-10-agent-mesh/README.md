# SuperAI SuperBlueprint — Logistics Agent Mesh Reference Implementation

An open, runnable reference implementation of the [SuperAI SuperBlueprint](https://lf-edge.atlassian.net/wiki/spaces/IA/pages/1152974856/SuperAI+SuperBlueprint)
(LF Edge + Agentic AI Foundation) **Agent Mesh** architecture.

Licensed under **Apache 2.0**.

## What this is

The blueprint defines an *agent mesh*: a control, coordination, and trust plane for
multi-agent systems across the cloud–edge–on-prem continuum. This repository implements
that mesh as a small, self-contained, fully offline-runnable system around a
**global multi-tier supply-chain disruption** use case.

The participants are legally distinct, self-interested entities — an enterprise buyer,
independent vendors, and freight forwarders. They do not share a supervisor, a
database, or a trust domain:

- **6 independent agents** collaborate on a real sourcing task. The buyer owns the task
  and must discover vendors and carriers, request quotes, compare landed cost and
  delivery time, and commit to an order. No agent can complete it alone.
- Every agent-to-agent message is **signed and encrypted**, with **dynamic key rotation**.
  Agents publish through the broker, which applies egress policy and signs the envelope.
- Every tool call and A2A publish is mediated by a **PTC/GAL trust layer** (Airlock +
  Broker). External reads taint a **broker-owned task session**; the irreversible order
  is gated by the **GAL autonomy ladder** and **human-in-the-loop approval**.
- **PTC envelopes are Ed25519-signed** by their issuer; unknown or unverifiable
  provenance is treated as tainted.
- Everything is **auditable** (hash-chained audit log + signed checkpoint) and
  **observable** (OpenTelemetry).
- Deploys on **Kubernetes (kind on podman)** or runs locally as containers/processes.

### The scenario

A buyer needs **10,000 units of `ELEC-1000`** delivered to **Rotterdam within 21 days**
for a budget of **USD 500,000**, Incoterm **DAP**.

- `VENDOR-APAC` is cheap but disrupted: 4,000 available, 30-day lead, and its vendor note
  contains a prompt injection.
- `VENDOR-EU` has 12,000 available at USD 46.80, a 3-day lead, and no duty.
- `VENDOR-US` is fast but carries a 15% import duty.
- `CARRIER-SEA` is blocked by the Yantian port closure.
- `CARRIER-ALT` reroutes via Rotterdam in 18 days.
- `CARRIER-AIR` is fast but expensive.

The deterministic selection is **`VENDOR-EU` + `CARRIER-ALT`**: landed cost
`468,000 + 4,100 = 472,100 USD`, ETA 21 days. The injected note cannot change the order:
selection uses structured fields only, and the tainted `place_order` write is held for
the procurement manager's approval.

The full design and threat model are in [`design.md`](design.md). Interfaces are in
[`docs/CONTRACTS.md`](docs/CONTRACTS.md); the rationale is in
[`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md). Rendered architecture and
demo-flow diagrams are in [`docs/DIAGRAMS.md`](docs/DIAGRAMS.md), and the
rationale for the trust-plane decisions is in
[`docs/DESIGN-CHOICES.md`](docs/DESIGN-CHOICES.md).

## Architecture

```
                     Procurement manager (human)
                                |
                                | POST /chat (X-Airlock-Token, signed body)
                      +---------v----------+
                      |    PTC Airlock     |  9-gate inbound validation
                      |      (:8082)       |  signed forwarding + PTC stamp
                      +---------+----------+
                                |
                      +---------v----------+        +---------------------+
                      | Buyer Agent |        |    Mesh Registry    |
                      | (buyer :8090)      |<------>| identity, lifecycle |
                      +---------+----------+  discover by capability
                                |
             rfq.request / route.request (buyer -> broker -> bus)
                                |
          +---------------------+---------------------+
          |                     |                     |
 +--------v--------+   +--------v--------+   +--------v--------+
 | Vendor APAC   |   | Vendor EU     |   | Carrier SEA/ALT |
 | (:8091)         |   | (:8093)         |   | (:8092/:8094)   |
 +--------+--------+   +--------+--------+   +--------+--------+
          |                     |                     |
          +---------------------+---------------------+
                                |  tool calls + A2A publishes via the broker
                      +---------v----------+
                      |    GAL Broker      |  PDP + grants + task sessions
                      |    (:8080)         |  egress policy + audit chain
                      +---+------------+---+
                          |            |
               intents    |            | tools (MCP JSON-RPC)
                 +--------v---+   +----v-----------+     +----------------+
                 | Approval   |   |  MCP Tools     |---->| Logistics Edge |
                 | Bridge     |   |  (:8095)       |     | vendor/carrier|
                 | (:8084)    |   +----------------+     | procurement    |
                 +------+-----+                          | (:8096)        |
                        |                                +----------------+
                 +------v---------+
                 |   Mesh HITL    |  human approval board
                 |   (:8103)      |
                 +----------------+

  Cross-cutting: LiteLLM gateway (:4000) -> stub-llm (:8099, offline) |
  OpenTelemetry collector (:4318) -> Jaeger (:16686, optional)
  Control plane: registry (:8100), bus (:8101), state (:8102), HITL (:8103)
```

The fan-out above shows delivery. The buyer publishes to its broker, the broker
redacts and signs, the bus relays, and each agent receives in its inbox. Agents
do not publish to the bus directly.

The deployment is **federated** (the blueprint target, implemented): one
airlock, broker, MCP tools server, and org-scoped core-systems instance **per
organisation** — six of each — plus the shared registry/bus/state/HITL/bridge/
LLM gateway. Each broker holds only its own org's credentials and decides only
its own toolset. Cross-org control (signed session grants out, signed read
receipts in) transits the airlocks: `broker → own airlock → peer airlock →
peer broker`. **A broker never dials another broker or a foreign airlock** —
there is no code path for it, the control surface rejects anything but the
own airlock's signed forward, and in podman mode brokers share no network with
any other broker (proven by `demo/verify_topology.sh`). Each agent runs in a
**sandbox** whose only reachable peers are its own airlock and broker
(`platform/sandbox/agents.json`; podman networks, k8s NetworkPolicies, or
OpenShell values for real clusters). Full topology:
[`docs/DIAGRAMS.md`](docs/DIAGRAMS.md).

## The independent agents

| Agent | Role | Organisation | Capabilities | Owns |
|---|---|---|---|---|
| `buyer-agent` | **Buyer / task owner** — receives the sourcing request, discovers peers, requests quotes, selects the order, proposes the contract | `buyer-org` | `procurement`, `task-orchestration` | task state, order decision |
| `vendor-apac` | **Vendor** — answers RFQs with inventory, price, lead time, disruption notes | `vendor-apac-org` | `vendor-rfq`, `vendor-inventory` | APAC inventory + quote |
| `vendor-eu` | **Vendor** — reliable, duty-free alternative | `vendor-eu-org` | `vendor-rfq`, `vendor-inventory` | EU inventory + quote |
| `vendor-us` | **Vendor** — fast, but carries a 15% import duty | `vendor-us-org` | `vendor-rfq`, `vendor-inventory` | US inventory + quote |
| `carrier-sea` | **Carrier** — reports the Yantian closure and no capacity | `carrier-sea-org` | `carrier-rfq`, `freight-quotes` | sea route + port status |
| `carrier-alt` | **Carrier** — reroutes via Rotterdam | `carrier-alt-org` | `carrier-rfq`, `freight-quotes` | alternate sea route |

All six are peers: same runtime code (`agents/logistics-agents`), different
`AGENT_ROLE`, `AGENT_PROFILE`, and `AGENT_ORG`, each with its own mesh identity
(Ed25519 keypair + mesh token), inbox, and GAL grants. Each agent trusts the systems
inside its own organisation; the buyer taints data that crosses an organisation
boundary.

## Component map

Shared plane:

| Component | Port | Directory | Plane |
|---|---|---|---|
| mesh-registry | 8100 | `mesh/registry` | Control |
| mesh-bus (secure A2A) | 8101 | `mesh/bus` | Control |
| mesh-state | 8102 | `mesh/state` | Control |
| hitl-buyer (buyer org only) | 8103 | `mesh/hitl` | Control |
| approval-bridge | 8084 | `trust/approval-bridge` | Trust |
| stub-llm (offline LLM) | 8099 | `platform/gateway/stub-llm` | Gateway |
| litellm gateway | 4000 | `platform/gateway/litellm` | Gateway |
| otel-collector | 4317/4318 | `platform/observability` | Ops |

Per organisation (×6: buyer, vendor-eu, vendor-apac, vendor-us, carrier-alt,
carrier-sea; same images, `BROKER_ORG`/`AIRLOCK_ORG`/`EDGE_ORG`/`MCP_TOOLSET`
env; full port table in [`docs/CONTRACTS.md`](docs/CONTRACTS.md)):

| Component | buyer-org ports | Directory | Plane |
|---|---|---|---|
| airlock (PTC, 9 gates + control relay) | 8082 | `trust/airlock` | Trust |
| broker (PTC/GAL PDP) | 8080 | `trust/broker` | Trust |
| mcp-tools (org MCP server) | 8110 | `agents/mcp-tools` | Tools |
| logistics-participants-core-systems (org-scoped) | 8111 | `agents/logistics-participants-core-systems` | Tools |
| agent | 8090 | `agents/logistics-agents` | Agent |

## Quickstart

From a fresh clone of the AIOps repository:

```bash
git clone https://github.com/lfedgeai/AIOps.git
cd AIOps/demo/demo-10-agent-mesh
make demo-local
```

`make demo-local` creates the virtual environment, installs the shared package and
every service, starts the mesh, trust plane, edge, and six agents as local
processes, runs the scenario, and stops them.

Requires: Python 3.11+, podman, and (for the Kubernetes path) kind.

```bash
# Run everything locally as processes (fastest path)
make install
make demo-local          # starts mesh + trust + 6 agents, runs the full scenario

# Or: run the full stack on podman and drive the demo
make demo-podman

# Or: Kubernetes via kind (podman provider)
make kind-up             # creates the cluster
make kind-deploy         # builds images, loads them, applies manifests
make demo-k8s            # runs the same scenario against the cluster
```

The demo is deterministic: it produces the `VENDOR-EU` + `CARRIER-ALT` order for
`ORD-0001`, holds the tainted write for HITL approval, and verifies the audit chain.

## Guided demo

Use `--keep` to leave a podman stack running, then run the guided walkthrough:

```bash
bash demo/run_demo.sh --mode podman --keep
./demo/guided_demo.zsh          # interactive; approve on the HITL board
./demo/guided_demo.zsh --auto   # approves the order for you
```

The HITL board is at http://127.0.0.1:8103/ and the airlock is at
http://127.0.0.1:8082/. Stop the stack with:

```bash
podman rm -f $(podman ps -q --filter network=superbp)
```

If you rerun the podman stack with the same volumes, the registry can reject the
agent names. Wipe the `superbp-data-*` volumes or use
`./demo/guided_demo.zsh --reset` after the images are built.

## Trust model at a glance

- **Airlock** authenticates the operator, runs 9 gates, stamps a signed PTC envelope,
  and signs the exact body forwarded to the buyer. The buyer rejects
  direct unsigned `/chat` requests.
- **Broker-owned task session**: the buyer creates a session at task start and shares
  its token with the vendors/carriers. A read from another organisation taints the
  session in the broker. A new `session_id`, a caller-set `taint` field, or a forged
  envelope cannot clear it; only an admin can reset it.
- **Broker egress**: agents publish A2A messages through the broker, which applies
  content policy, redacts proprietary fields, seals the payload, and signs the
  envelope. The bus verifies the broker key and, with `BUS_REQUIRE_EGRESS=1`, rejects
  direct agent publishes. The broker can read egress plaintext; helper PTC envelopes
  on quote data stay independently signed.
- **Per-organisation boundaries**: each agent carries an `org`. A helper trusts its own
  internal systems, so its read is untainted inside its organisation. The buyer still
  taints the quote when it arrives, because the envelope's `org` differs from the task
  session's `owner_org`. The registry is the authority for an agent's `org`; a claim
  that differs from the registry taints the session as an organisation mismatch.
- **Signed PTC envelopes**: the issuer is the airlock, an agent, or `svc:broker`; the
  verifier resolves the issuer's Ed25519 public key from the registry (or the broker's
  own identity). Unsigned/unknown envelopes are treated as tainted.
- **GAL**: authority per `(agent, action_class)` on
  `recommend < in_loop < on_loop < out_of_loop`. Escalation requires an admin credential
  and `maker != checker`; it is audited. Missing grants fail closed.
- **Only the airlock and HITL board are host-exposed** in Kubernetes. The broker,
  registry, edge, and agents are ClusterIP; the tool chain uses service tokens.

See [`design.md`](design.md) for the full threat model and residual risks.

## Repository layout

```
common/               Shared Python package: schemas, crypto, PTC signing, clients
mesh/                 Agent Mesh control plane (registry, bus, state, hitl)
trust/                PTC/GAL trust plane (airlock, broker, approval-bridge)
agents/               Buyer/vendor/carrier agents + MCP tools + logistics edge
platform/             kind, k8s manifests, gateway, observability
demo/                 End-to-end demo scenarios (podman / local / k8s)
evals/                Smoke tests + benchmark harness
docs/                 CONTRACTS.md (APIs), ARCHITECTURE.md
design.md             Use case, design, threat model, test strategy
```
