# litellm — model routing / aggregation layer (port 4000)

Implements the SuperAI SuperBlueprint Tech Stack §10.1 **Routing & Aggregation**
layer: a [LiteLLM](https://github.com/BerriAI/litellm) proxy in front of the
offline stub model (`platform/gateway/stub-llm`, port 8099). Agents always talk
to `SUPERBP_LLM_URL` (the gateway); pointing the gateway at a real vLLM /
OpenAI-compatible endpoint is a **config change only**.

The model routed here is `stub-1` → `openai/stub-1` with `api_base` pointing at
stub-llm's `/v1`. Everything runs offline.

## Files

| File | Purpose |
|---|---|
| `litellm-config.yaml` | Templated config: `api_base: os.environ/STUB_BASE`. Containers/k8s set `STUB_BASE=http://stub-llm:8099/v1`; `run.sh` defaults it to `http://127.0.0.1:8099/v1`. |
| `litellm-config.local.yaml` | Host variant with `http://127.0.0.1:8099/v1` baked in — use it when you want a single config with zero env plumbing. |
| `run.sh` | Host runner: installs `litellm[proxy]==1.*` if missing, then runs the proxy on port 4000. |
| `Containerfile` | Image `localhost/superbp/litellm:0.1.0` (build context = repo root). Bakes the templated config and `STUB_BASE=http://stub-llm:8099/v1`. |

LiteLLM supports `os.environ/<VAR>` templating inside `litellm_params`, which is
why one config file serves both container and host runs. If you prefer no env
plumbing at all, use the `.local` variant.

## Run

```bash
# host (local-process demo); repo .venv is used if present
bash platform/gateway/litellm/run.sh
#   optional flags: --port 4000 --host 0.0.0.0 --config <path>
#   env: STUB_BASE=http://127.0.0.1:8099/v1  LITELLM_CONFIG=...  LITELLM_PORT=...

# container (build context = repo root)
podman build -f platform/gateway/litellm/Containerfile -t localhost/superbp/litellm:0.1.0 .
podman run -d --name litellm --network superbp -p 4000:4000 localhost/superbp/litellm:0.1.0
```

Verify (with stub-llm running):

```bash
curl -s http://127.0.0.1:4000/v1/chat/completions -H 'Content-Type: application/json' \
  -H 'Authorization: Bearer sk-superbp-demo' \
  -d '{"model":"stub-1","messages":[{"role":"user","content":"ping"}]}'
```

## Offline reproducibility & pinning

The pip path is preferred over `podman run ghcr.io/berriai/litellm` so the demo
does not depend on a remote image registry. `run.sh` and the Containerfile pin
the `1.*` line (`litellm[proxy]==1.*`); for a bit-exact environment, pin a
specific version in both places, e.g. `litellm[proxy]==1.74.9`, after verifying
it against your Python version.

**If the gateway is absent, nothing breaks**: `superbp_common.llm.LLMClient`
falls back to the deterministic narration template, so `run_local.sh` treats
litellm as optional and skips it when the package is not installed.

## Gateway authentication (master key)

LiteLLM ≥ 1.10x **refuses to start without a master key**, so both config files
template it: `general_settings.master_key: os.environ/LITELLM_MASTER_KEY`. The
runners default it to the demo key `sk-superbp-demo`:

- `run.sh` exports `LITELLM_MASTER_KEY` (default `sk-superbp-demo`)
- the `Containerfile` bakes `ENV LITELLM_MASTER_KEY=sk-superbp-demo`
- the k8s manifests set `LITELLM_MASTER_KEY` on the litellm Deployment and
  `SUPERBP_LLM_API_KEY=sk-superbp-demo` on the three agent Deployments
  (`superbp_common.llm.LLMClient` already reads `SUPERBP_LLM_API_KEY` and sends
  it as the bearer token)

`/health/liveliness` stays open for health probes; `/v1/chat/completions`
requires the bearer key. If a caller lacks the key, `LLMClient` gets an error
and falls back to the deterministic narration — the demo keeps working. Rotate
the key by changing `LITELLM_MASTER_KEY` / `SUPERBP_LLM_API_KEY` together.
