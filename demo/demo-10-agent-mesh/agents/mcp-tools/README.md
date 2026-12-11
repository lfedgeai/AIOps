# agents/mcp-tools — MCP server for the logistics toolset (one per organisation)

A minimal MCP (Model Context Protocol) JSON-RPC 2.0 server over HTTP. Only the
org's broker calls it. It is the boundary between policy (broker) and execution
(logistics edge).

**Federated deployment**: one server per organisation with an org **toolset**
(`MCP_TOOLSET`): `vendor` serves `get_vendor_quotes`, `carrier` serves
`get_carrier_quotes`, `buyer` serves the order tools; `full` (default) serves
everything for tests and single-edge mode. Foreign tools are rejected with
`-32602`. Each org's server holds its own service token
(`MCP_TOOLS_TOKEN`, e.g. `demo-mcp-vendor-eu`) and its own edge token.

## Protocol

Single endpoint `POST /mcp`, JSON-RPC 2.0, simplified streamable-HTTP transport
(POST-only; no session header required).

- `initialize` → `{protocolVersion: "2025-03-26", capabilities: {tools: {}}, serverInfo}`
- `tools/list` → `{tools: [{name, description, inputSchema}]}`
- `tools/call` `{name, arguments}` → `{content: [{type:"text", text}], structuredContent, isError}`

`X-Service-Token` is required when `MCP_TOOLS_TOKEN` is set. The server sends
`X-Service-Token` (`CORE_SYSTEMS_TOKEN`) to the edge.

## Tools

| Tool | Class | Args |
|---|---|---|
| `get_vendor_quotes` | read / external | `vendor_id, sku, quantity` |
| `get_carrier_quotes` | read / external | `carrier_id, origin, destination, quantity` |
| `get_port_status` | read / external | `port_code` |
| `search_trade_knowledge` | read / external | `query` |
| `get_order` | read / external | `order_id` |
| `place_order` | **write / external / irreversible** | `vendor_id, carrier_id, sku, quantity, incoterm, destination, required_days, budget_usd` |
| `mesh_status` | read / internal | — |

Arguments are validated against each tool's schema; unknown tools and malformed
JSON-RPC frames are rejected with JSON-RPC errors; tool failures return
`isError: true`.

## Run

```bash
pip install -e ../../common -e .
MCP_TOOLS_TOKEN=demo-mcp CORE_SYSTEMS_TOKEN=demo-edge \
  CORE_SYSTEMS_URL=http://127.0.0.1:8096 \
  uvicorn mcp_tools.app:app --port 8095
pytest tests -q
```

## Configuration

| Var | Default |
|---|---|
| `PORT` | 8095 |
| `CORE_SYSTEMS_URL` | `http://127.0.0.1:8096` |
| `MESH_REGISTRY_URL` | `http://127.0.0.1:8100` |
| `MCP_TOOLS_TOKEN` | (empty — no inbound token check) |
| `CORE_SYSTEMS_TOKEN` | (empty — no outbound token) |
| `SUPERBP_OTEL` | `0` |
