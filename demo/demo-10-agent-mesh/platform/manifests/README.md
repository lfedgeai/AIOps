# platform/manifests — Kubernetes manifests (namespace `superblueprint`)

Plain YAML, no Helm. Each per-service file is a single-document `kind: List`
holding the Deployment + Service (+ ConfigMap for the collector). Apply in file
name order (`deploy.sh` does this):

```bash
kubectl apply -f platform/manifests/            # core stack (incl. otel-collector)
kubectl apply -f platform/manifests/optional/61-jaeger.yaml   # optional Jaeger UI
```

Every resource is labeled `app.kubernetes.io/part-of: superblueprint` (plus
`app.kubernetes.io/name: <service>` as the selector). All containers run
`localhost/superbp/<name>:0.2.0` with `imagePullPolicy: IfNotPresent`, expose
`GET /healthz`, and use readiness/liveness probes. One replica each. Pods run
non-root (`runAsUser: 10001`, `runAsNonRoot: true`); stateful pods set
`fsGroup: 10001` so `/data` is writable.

## Files

| File | Component | Service type |
|---|---|---|
| `00-namespace.yaml` | Namespace `superblueprint` | — |
| `10-mesh-registry.yaml` | mesh-registry (8100) | ClusterIP |
| `11-mesh-bus.yaml` | mesh-bus (8101) | ClusterIP |
| `12-mesh-state.yaml` | mesh-state (8102) | ClusterIP |
| `13-mesh-hitl.yaml` | mesh-hitl (8103) | **NodePort 30103** (human board) |
| `20-broker.yaml` | broker (8080) | ClusterIP |
| `21-airlock.yaml` | airlock (8082) | **NodePort 30082** (operator entry) |
| `22-approval-bridge.yaml` | approval-bridge (8084) | ClusterIP |
| `30-mcp-tools.yaml` | mcp-tools (8095) | ClusterIP |
| `31-logistics-participants-core-systems.yaml` | logistics-participants-core-systems (8096) | ClusterIP |
| `40-buyer-agent.yaml` | buyer-agent (8090, `AGENT_ROLE=buyer`, `BUYER-1`) | ClusterIP |
| `41-vendor-apac.yaml` | vendor-apac (8091, `AGENT_ROLE=vendor`, `VENDOR-APAC`) | ClusterIP |
| `42-vendor-eu.yaml` | vendor-eu (8093, `AGENT_ROLE=vendor`, `VENDOR-EU`) | ClusterIP |
| `45-vendor-us.yaml` | vendor-us (8097, `AGENT_ROLE=vendor`, `VENDOR-US`) | ClusterIP |
| `43-carrier-sea.yaml` | carrier-sea (8092, `AGENT_ROLE=carrier`, `CARRIER-SEA`) | ClusterIP |
| `44-carrier-alt.yaml` | carrier-alt (8094, `AGENT_ROLE=carrier`, `CARRIER-ALT`) | ClusterIP |
| `50-stub-llm.yaml` | stub-llm (8099) | ClusterIP |
| `51-litellm.yaml` | litellm (4000) | ClusterIP |
| `60-observability.yaml` | otel-collector (4317/4318, ConfigMap config) | ClusterIP |
| `optional/61-jaeger.yaml` | Jaeger all-in-one (16686 UI, 4317 OTLP) | ClusterIP |

The six agent Deployments share one image (`logistics-agent`) and differ only in
`AGENT_ROLE`, `AGENT_PROFILE`, `AGENT_ORG`, `AGENT_NAME`, and `PORT`. `AGENT_ORG`
sets the organisation for per-organisation trust boundaries: `buyer-org`,
`vendor-apac-org`, `vendor-eu-org`, `vendor-us-org`, `carrier-sea-org`, and
`carrier-alt-org`.

## Exposure

Only the **airlock** (operator) and **mesh-hitl** (human approval board) are
NodePorts. Registry, broker, logistics-participants-core-systems, MCP tools, and agents are ClusterIP.
The kind config maps only 30082 and 30103; the demo uses `kubectl port-forward`
for internal checks and evals. This makes the airlock the only application
ingress; the broker and buyer are not directly reachable from the host.

## Service tokens and enrollment

The demo manifests set fixed demo values:

- `ENROLLMENT_SECRET=demo-enroll` (registry, airlock, agents)
- `ADMIN_TOKEN=mesh-admin` (bus, broker)
- `BUS_EGRESS_TOKEN=bus-egress-demo-token` (bus, broker; broker publish credential)
- `BRIDGE_TOKEN=demo-bridge` (broker, approval-bridge)
- `MCP_TOOLS_TOKEN=demo-mcp` (broker, mcp-tools)
- `CORE_SYSTEMS_TOKEN=demo-edge` (mcp-tools, logistics-participants-core-systems)
- `INTERNAL_API_TOKEN=demo-internal` (buyer `/task`)
- `AIRLOCK_TOKEN=airlock-demo-token` (airlock)

**These are demo values.** A real deployment must use Kubernetes Secrets or an
external secret manager. The broker → MCP tools → edge chain then has a
deployable boundary; production should add mTLS/SPIFFE.

The bus manifest sets `BUS_REQUIRE_EGRESS=1`, so agents can only publish through
the broker. The broker gets `MESH_BUS_URL=http://mesh-bus:8101`; the bus gets
`BROKER_IDENTITY_URL=http://broker:8080` to verify broker-signed egress.

## Volumes — emptyDir today, PVC tomorrow

Stateful services (mesh-registry, mesh-state, broker, mesh-hitl, logistics-participants-core-systems,
and the agents) mount an `emptyDir` at `/data` (`SUPERBP_DATA_DIR`). `emptyDir`
survives container restarts but not pod rescheduling — fine for the demo.
**Upgrade path:** replace each `emptyDir: {}` with a `persistentVolumeClaim`
using a `ReadWriteOnce` PVC from the default storage class.

## In-cluster env wiring

Peer URLs use service DNS: `MESH_REGISTRY_URL=http://mesh-registry:8100`,
`MESH_BUS_URL=http://mesh-bus:8101`, `MESH_STATE_URL=http://mesh-state:8102`,
`MESH_HITL_URL=http://mesh-hitl:8103`, `BROKER_URL=http://broker:8080`,
`MCP_TOOLS_URL=http://mcp-tools:8095`, `CORE_SYSTEMS_URL=http://logistics-participants-core-systems:8096`,
`AIRLOCK_UPSTREAM_URL=http://buyer-agent:8090`,
`SUPERBP_LLM_URL=http://litellm:4000`. Every container gets `SUPERBP_OTEL=1`
and `OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318` (except stub-llm,
which is not instrumented).

## Fully offline clusters

All service images are built locally and loaded into kind (`deploy.sh`). The only
third-party image in the default apply set is the collector
(`docker.io/otel/opentelemetry-collector-contrib:0.111.0`); `deploy.sh` pulls and
loads it and offers `--skip-observability` for air-gapped clusters.
