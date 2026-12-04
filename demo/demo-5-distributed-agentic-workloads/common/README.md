# superbp-common

Shared library for the Agent Mesh reference implementation: the pydantic schemas,
crypto primitives, HTTP clients, audit chain, LLM client, and telemetry helpers used by
every service. The models in `superbp_common/schemas.py` are the executable form of
[`docs/CONTRACTS.md`](../docs/CONTRACTS.md).

```bash
pip install -e 'common[otel,dev]'   # from the repository root
pytest common -q
```

- `schemas` — all cross-service models (AgentRecord, MeshMessage, PTCEnvelope, GALGrant, …),
  including the per-organisation `org` field used for trust boundaries
- `crypto` — Ed25519 signing, X25519 p2p sealing, epoch group keys, mesh tokens,
  and signed PTC envelopes (`sign_ptc` / `verify_ptc`)
- `mesh_client` — MeshRegistryClient / BusClient / StateClient / HitlClient /
  BrokerClient (including broker-owned task sessions)
- `mcp_client` — minimal MCP JSON-RPC client
- `audit` — hash-chained append-only audit log (corrupt-tail recovery)
- `storage` — atomic, private (0600) JSON/text writes with unique temp files
- `llm` — OpenAI-compatible client with deterministic fallback (offline-safe)
- `telemetry` — optional OpenTelemetry (active when `SUPERBP_OTEL=1`)
- `config` — env-based settings
