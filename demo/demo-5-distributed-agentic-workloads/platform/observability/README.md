# observability — OpenTelemetry collector (+ optional Jaeger)

Blueprint §6 names OTel as the core observability framework. Every service calls
`superbp_common.telemetry.setup_telemetry(<service_name>)` at startup; it is a
no-op unless **`SUPERBP_OTEL=1`**. When enabled, services export OTLP/HTTP spans
and metrics to `OTEL_EXPORTER_OTLP_ENDPOINT` (default
`http://127.0.0.1:4318`), which this collector receives.

| File | Purpose |
|---|---|
| `otelcol-config.yaml` | Collector config: OTLP receivers (gRPC 4317 / HTTP 4318), `batch` processor, `debug` exporter + optional `otlp/jaeger` exporter (endpoint `jaeger:4317`). Valid for otelcol-contrib ≥ 0.100 (the `logging` exporter was renamed `debug` in newer releases; `debug` is used here). |
| `jaeger-compose.yaml` | Optional compose snippet for Jaeger all-in-one (UI 16686, OTLP 4317). |
| `Containerfile` | Local build of the collector image (only needed for a fully offline kind cluster). |

## SUPERBP_OTEL wiring

- **k8s (default on):** `platform/manifests/` sets `SUPERBP_OTEL=1` and
  `OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318` on every service; the
  collector Deployment ships in `60-observability.yaml`. Inspect telemetry with
  `kubectl -n superblueprint logs deploy/otel-collector`.
- **local processes (default off):** `demo/run_local.sh` exports `SUPERBP_OTEL=0`
  (deterministic, zero-dependency demo). To try it with telemetry, start a
  collector first and re-export before running the stack, e.g.:

  ```bash
  podman run -d --name otel-collector -p 4318:4318 -p 4317:4317 \
    docker.io/otel/opentelemetry-collector-contrib:0.111.0 \
    --config=/etc/otelcol-contrib/config.yaml
  # ...or build the local image (see Containerfile) and mount the config:
  podman build -f platform/observability/Containerfile -t localhost/superbp/otel-collector:0.1.0 .
  podman run -d --name otel-collector -p 4318:4318 -p 4317:4317 \
    localhost/superbp/otel-collector:0.1.0

  SUPERBP_OTEL=1 bash demo/run_local.sh
  ```

- **podman demo (default off):** `demo/run_demo.sh --mode podman` does not start
  the collector. To get spans, run the collector + Jaeger on the `superbp`
  network and point the demo at the COLLECTER (not at Jaeger directly — Jaeger
  accepts OTLP traces only, so metrics exports 404):

  ```bash
  podman run -d --name jaeger --network superbp -p 16686:16686 \
    -e COLLECTOR_OTLP_ENABLED=true docker.io/jaegertracing/all-in-one:1.62.0
  podman run -d --name otel-collector --network superbp -p 4317:4317 -p 4318:4318 \
    -v "$PWD/platform/observability/otelcol-config.yaml:/etc/otelcol-contrib/config.yaml:ro,Z" \
    docker.io/otel/opentelemetry-collector-contrib:0.111.0
  SUPERBP_OTEL=1 OTEL_EXPORTER_OTLP_ENDPOINT=http://otel-collector:4318 \
    bash demo/run_demo.sh --mode podman --keep
  ```

  The script forwards both variables to every container. UI at
  <http://127.0.0.1:16686> (the collector forwards traces to `jaeger:4317`).

Minimum spans emitted by the services: bus send / inbox poll, broker `/v1/call`
decision, airlock gates, agent task lifecycle.

## Optional Jaeger

The collector always tries the `otlp/jaeger` exporter at `jaeger:4317`. Without
Jaeger it retries in the background (harmless — the `debug` exporter keeps
working). To view traces in a UI:

```bash
podman-compose -f platform/observability/jaeger-compose.yaml up -d
# UI at http://127.0.0.1:16686
```

On kind, apply the optional manifest instead:

```bash
kubectl apply -f platform/manifests/optional/61-jaeger.yaml
kubectl -n superblueprint port-forward svc/jaeger 16686:16686
```

## Notes

- The pinned collector version is `0.111.0` (contrib). For a fully offline kind
  cluster, pre-pull and load it: `podman pull docker.io/otel/opentelemetry-collector-contrib:0.111.0`
  then `KIND_EXPERIMENTAL_PROVIDER=podman kind load docker-image ... --name superbp`.
- The k8s Deployment uses `imagePullPolicy: IfNotPresent` like every other
  component, so a pre-loaded image is honored.
