# platform/manifests — k8s deployment (GENERATED)

**All manifest files except this README, `00-namespace.yaml`, `50-stub-llm.yaml`,
`51-litellm.yaml`, and `60-observability.yaml` are generated.** Regenerate after
changing the sandbox profiles:

```bash
python3 platform/manifests/gen_manifests.py   # reads platform/sandbox/agents.json
```

The generator emits:

| File | Contents |
|---|---|
| `10-shared-plane.yaml` | registry, bus, state, hitl (NodePort 30103), approval-bridge |
| `20-org-<short>.yaml` (×6) | the organisation's edge, mcp-tools (org toolset), broker (org + toolset + own credentials), airlock (org + control peers), agent (sandboxed: own broker only) |
| `62-network-policies.yaml` | the podman sandbox topology as NetworkPolicy: agent egress = own airlock + own broker + DNS; broker ingress = own org only (no broker-to-broker) |

Static files: `00-namespace.yaml`, `50-stub-llm.yaml`, `51-litellm.yaml`,
`60-observability.yaml`, `optional/61-jaeger.yaml`.

## Topology

Federated: **one airlock + broker + mcp-tools + edge + agent per organisation**
(six organisations: buyer, three vendors, two carriers), plus the shared plane
(registry, bus, state, hitl, approval-bridge, gateway). The approval-bridge
fronts the buyer broker (writes happen at the owner broker in this use case).

Only the buyer org's `airlock` (operator ingress, NodePort 30082) and
`mesh-hitl` (human board, NodePort 30103) are exposed; everything else is
ClusterIP. kind's `extraPortMappings` (see `../kind/kind.yaml`) publish 8082
and 8103 on the host; everything else is reached with `kubectl port-forward`.

## Isolation

The podman deployment enforces the sandbox and no-broker-to-broker rules at L3
(see `demo/verify_topology.sh`). On k8s the same contract is expressed by the
generated NetworkPolicies — enforced by any policy-capable CNI (kind's default
kindnetd does **not** enforce NetworkPolicy; install Calico or similar if you
need it) — and by the OpenShell sandbox values in `../openshell/`.

## State

Every stateful workload uses an `emptyDir: {}` volume named `data` at `/data`
(wiped on pod restart — fine for the demo). For persistence, replace with a
PVC per service.

## Demo tokens

All tokens in the generated manifests are demo values (`demo-enroll`,
`demo-mcp-<short>`, `demo-edge-`, `demo-control-`, `admin-`, `demo-bridge`,
`bus-egress-demo-token`, `sk-superbp-demo`). Production must use a secret
manager and per-org secret material — the per-org scoping is already in place
(each org's broker/mcp/edge share only their org's tokens).
