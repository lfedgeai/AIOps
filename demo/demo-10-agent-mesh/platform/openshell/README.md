# OpenShell sandbox integration (agents)

The six logistics agents run **sandboxed**: an agent's only reachable peers are
its own organisation's **airlock** and **broker**. Everything else — registry
discovery, bus inbox polling, mesh-state, heartbeats, LLM calls — is relayed by
the org broker (`/v1/relay/*`), and the airlock is the inbound `/chat` ingress
for the buyer.

This directory maps that contract onto [OpenShell](https://github.com/nvidia/openshell)
(NVIDIA's sandbox runtime for agentic workloads, deployed via its Helm chart —
see the sibling demo `demo-4-openshift-network-observability` for a pinned,
supply-chain-checked install path) for Kubernetes clusters.

## The sandbox contract

Declarative source of truth: [`../sandbox/agents.json`](../sandbox/agents.json).

| Property | Value |
|---|---|
| egress allow | own org airlock, own org broker |
| egress deny | bus, registry, state, hitl, bridge, mcp-tools, edges, LLM gateway, foreign orgs |
| enforcement (podman) | network `superbp-sandbox-<org>` — L3, verified by `demo/verify_topology.sh` |
| enforcement (k8s) | NetworkPolicy `agent-sandbox-<org>` (see `../manifests/62-network-policies.yaml`) **and** the OpenShell sandbox policy below |

## Running the agents inside OpenShell

1. Deploy the mesh (without the plain agent Deployments):

   ```bash
   python3 platform/manifests/gen_manifests.py   # regenerate if agents.json changed
   kubectl apply -f platform/manifests/00-namespace.yaml
   kubectl apply -f platform/manifests/10-shared-plane.yaml
   for f in platform/manifests/20-org-*.yaml; do kubectl apply -f "$f"; done
   # skip the agent Deployments if OpenShell hosts them instead:
   # (delete the agent Deployment+Service from each 20-org-*.yaml, or scale them down)
   kubectl -n superblueprint scale deploy/buyer-agent vendor-eu ... --replicas=0
   ```

2. Install OpenShell per its chart docs and point it at the sandbox values:

   ```bash
   helm upgrade --install openshell oci://ghcr.io/nvidia/openshell/helm-chart \
     --namespace openshell --create-namespace \
     --values platform/openshell/values.example.yaml
   ```

   `values.example.yaml` declares one sandbox workload per agent with the
   egress allowlist (airlock + broker only) and the same image, env, and
   command as the plain Deployment. The env per agent is generated from
   `../sandbox/agents.json` — keep the two in sync (the values file carries
   the full table inline for helm's benefit).

3. Verify the sandbox from inside a running agent pod — the same probes
   `demo/verify_topology.sh` uses in podman mode:

   ```bash
   kubectl -n superblueprint exec deploy/buyer-agent -- \
     python3 -c "import urllib.request; urllib.request.urlopen('http://broker-buyer:8080/healthz', timeout=3)"
   # must succeed; http://mesh-bus:8101/healthz must fail
   ```

## Notes

- The NetworkPolicies in `../manifests/62-network-policies.yaml` are the
  portable k8s expression of the same isolation; they are enforced by any
  policy-capable CNI and are defense-in-depth under OpenShell.
- Agent telemetry (`SUPERBP_OTEL`) stays off in the sandbox: the collector is
  not on the allowlist. Relaying OTLP through the broker is future work.
- OpenShell chart versions and image digests must be pinned and
  supply-chain-checked before any real deployment (see the demo-4 kit's
  `supply-chain-pins.env` approach); this repo deliberately ships only an
  example values file, not a pin.
