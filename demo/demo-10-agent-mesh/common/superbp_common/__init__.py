"""Shared library for the SuperAI SuperBlueprint Agent Mesh reference implementation.

Modules:
    schemas     - pydantic v2 models for every cross-service contract (see docs/CONTRACTS.md)
    crypto      - Ed25519 signing, X25519 sealing, epoch group keys, mesh tokens
    config      - env-based service settings
    audit       - hash-chained append-only audit log
    llm         - OpenAI-compatible LLM client with deterministic fallback
    telemetry   - optional OpenTelemetry setup (no-op unless SUPERBP_OTEL=1)
    mesh_client - HTTP clients for mesh-registry / bus / state / hitl / broker
    mcp_client  - minimal MCP JSON-RPC client
    storage     - atomic, private (0600) file writes
"""

__version__ = "0.2.0"
