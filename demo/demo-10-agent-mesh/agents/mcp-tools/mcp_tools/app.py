"""MCP Tools — JSON-RPC 2.0 server exposing the logistics toolset (port 8095).

Simplified MCP streamable-HTTP transport: a single POST /mcp endpoint, no
session header. Methods: ``initialize``, ``tools/list``, ``tools/call``. Tool
execution is delegated to logistics-participants-core-systems or the mesh registry
(``mesh_status``); only the broker ever calls this server.

Two service tokens protect the chain:
- ``MCP_TOOLS_TOKEN``: the broker sends ``X-Service-Token`` to this server.
- ``CORE_SYSTEMS_TOKEN``: this server sends ``X-Service-Token`` to the edge.

Tool arguments are validated against each tool's inputSchema; unknown tools and
malformed JSON-RPC frames are rejected with JSON-RPC errors, tool-level
failures return ``isError: true`` results.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from superbp_common.config import default_urls, env_str, load_service_settings
from superbp_common.crypto import constant_time_equals
from superbp_common.telemetry import setup_telemetry

logger = __import__("logging").getLogger("mcp_tools")

SERVICE_NAME = "mcp-tools"
PROTOCOL_VERSION = "2025-03-26"
SERVER_INFO = {"name": "superbp-mcp-tools", "version": "0.2.0"}
tracer, meter = setup_telemetry(SERVICE_NAME)
settings = load_service_settings(SERVICE_NAME, 8095)


class ToolError(Exception):
    """Tool-level failure (returned as an isError result)."""


@dataclass
class McpConfig:
    """Explicit configuration so tests can construct isolated instances."""

    logistics_participants_core_systems_url: str = "http://127.0.0.1:8096"
    registry_url: str = "http://127.0.0.1:8100"
    timeout: float = 15.0
    client: httpx.Client | None = field(default=None, repr=False, compare=False)
    service_token: str = ""
    edge_service_token: str = ""
    toolset: str = "full"

    @classmethod
    def from_env(cls) -> McpConfig:
        urls = default_urls()
        return cls(
            logistics_participants_core_systems_url=env_str(
                "LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL",
                env_str("CORE_SYSTEMS_URL", urls["logistics_participants_core_systems"]),
            ),
            registry_url=env_str("MESH_REGISTRY_URL", urls["registry"]),
            service_token=env_str("MCP_TOOLS_TOKEN", ""),
            edge_service_token=env_str("CORE_SYSTEMS_TOKEN", ""),
            toolset=env_str("MCP_TOOLSET", "full"),
        )


# ---------------------------------------------------------------- tool defs


def _schema(properties: dict, required: list[str]) -> dict:
    return {
        "type": "object",
        "properties": properties,
        "required": required,
    }


TOOLS: list[dict[str, Any]] = [
    {
        "name": "get_vendor_quotes",
        "description": "Read a vendor's inventory and structured quote.",
        "inputSchema": _schema(
            {
                "vendor_id": {"type": "string", "description": "Vendor id, e.g. VENDOR-EU"},
                "sku": {"type": "string", "description": "SKU, e.g. ELEC-1000"},
                "quantity": {"type": "integer", "description": "Requested units"},
            },
            ["vendor_id", "sku", "quantity"],
        ),
    },
    {
        "name": "get_carrier_quotes",
        "description": "Read a carrier's route, capacity, and freight quote.",
        "inputSchema": _schema(
            {
                "carrier_id": {"type": "string", "description": "Carrier id, e.g. CARRIER-ALT"},
                "origin": {"type": "string", "description": "Origin region or port"},
                "destination": {"type": "string", "description": "Destination port/city"},
                "quantity": {"type": "integer", "description": "Units to ship"},
            },
            ["carrier_id", "origin", "destination", "quantity"],
        ),
    },
    {
        "name": "get_port_status",
        "description": "Read port / corridor status.",
        "inputSchema": _schema(
            {"port_code": {"type": "string", "description": "Port code, e.g. YANTIAN"}},
            ["port_code"],
        ),
    },
    {
        "name": "search_trade_knowledge",
        "description": "Search customs, Incoterms, and trade bulletins.",
        "inputSchema": _schema(
            {"query": {"type": "string", "description": "Search terms"}},
            ["query"],
        ),
    },
    {
        "name": "get_order",
        "description": "Read a procurement order by id.",
        "inputSchema": _schema(
            {"order_id": {"type": "string", "description": "Order id (ORD-####)"}},
            ["order_id"],
        ),
    },
    {
        "name": "place_order",
        "description": "Create a purchase order + shipment booking (IRREVERSIBLE).",
        "inputSchema": _schema(
            {
                "vendor_id": {"type": "string", "description": "Selected vendor"},
                "carrier_id": {"type": "string", "description": "Selected carrier"},
                "sku": {"type": "string", "description": "SKU"},
                "quantity": {"type": "integer", "description": "Units"},
                "incoterm": {"type": "string", "description": "Incoterm (default DAP)"},
                "destination": {"type": "string", "description": "Destination"},
                "required_days": {"type": "integer", "description": "Delivery SLA in days"},
                "budget_usd": {"type": "number", "description": "Budget in USD"},
            },
            [
                "vendor_id",
                "carrier_id",
                "sku",
                "quantity",
                "destination",
                "required_days",
                "budget_usd",
            ],
        ),
    },
    {
        "name": "mesh_status",
        "description": "Read mesh registry stats (internal).",
        "inputSchema": _schema({}, []),
    },
]

TOOL_NAMES = {t["name"] for t in TOOLS}

# Per-organisation toolsets (federated deployment: one mcp-tools per org).
# "full" is the original combined set (tests, single-edge mode). An org's MCP
# server only advertises and executes the tools its organisation is the system
# of record for — the buyer's server cannot read vendor quotes, a vendor's
# server cannot place orders.
TOOLSETS: dict[str, frozenset[str]] = {
    "full": frozenset(TOOL_NAMES),
    "buyer": frozenset(
        {"place_order", "get_order", "get_port_status", "search_trade_knowledge", "mesh_status"}
    ),
    "vendor": frozenset({"get_vendor_quotes", "mesh_status"}),
    "carrier": frozenset({"get_carrier_quotes", "mesh_status"}),
}


def toolset_names(toolset: str) -> frozenset[str]:
    """Resolve a toolset name to its tool names; unknown names fail closed."""
    try:
        return TOOLSETS[toolset]
    except KeyError as exc:
        raise ValueError(
            f"unknown MCP_TOOLSET {toolset!r}; expected one of {sorted(TOOLSETS)}"
        ) from exc

REQUIRED_ARGS: dict[str, list[tuple[str, type | tuple[type, ...]]]] = {
    "get_vendor_quotes": [("vendor_id", str), ("sku", str), ("quantity", int)],
    "get_carrier_quotes": [
        ("carrier_id", str),
        ("origin", str),
        ("destination", str),
        ("quantity", int),
    ],
    "get_port_status": [("port_code", str)],
    "search_trade_knowledge": [("query", str)],
    "get_order": [("order_id", str)],
    "place_order": [
        ("vendor_id", str),
        ("carrier_id", str),
        ("sku", str),
        ("quantity", int),
        ("destination", str),
        ("required_days", int),
        ("budget_usd", (int, float)),
    ],
    "mesh_status": [],
}


def validate_arguments(tool: str, arguments: dict) -> None:
    """Raise ToolError when required arguments are missing or mistyped."""
    for name, expected in REQUIRED_ARGS[tool]:
        if name not in arguments or arguments[name] is None:
            raise ToolError(f"missing required argument: {name}")
        value = arguments[name]
        numeric = (
            expected in (int, float)
            if isinstance(expected, type)
            else bool(set(expected) & {int, float})
        )
        # bool is an int subclass; reject it where a number is expected
        ok = isinstance(value, expected) and not (numeric and isinstance(value, bool))
        if not ok:
            raise ToolError(f"argument {name} must be of type {expected}")


# ---------------------------------------------------------------- executors


def _get(client: httpx.Client, url: str, headers: dict[str, str] | None = None) -> dict:
    resp = client.get(url, headers=headers or {})
    if resp.status_code == 404:
        raise ToolError(f"not found: {url.rsplit('/', 1)[-1]}")
    if resp.status_code >= 400:
        raise ToolError(f"upstream {resp.status_code}: {resp.text[:200]}")
    return resp.json()


def make_executors(config: McpConfig, client: httpx.Client) -> dict[str, Callable]:
    edge = config.logistics_participants_core_systems_url.rstrip("/")
    registry = config.registry_url.rstrip("/")
    edge_headers = (
        {"X-Service-Token": config.edge_service_token}
        if config.edge_service_token
        else {}
    )

    def get_vendor_quotes(args: dict) -> dict:
        return _get_with_params(
            client,
            f"{edge}/vendors/{args['vendor_id']}/quotes",
            {"sku": args["sku"], "quantity": args["quantity"]},
            edge_headers,
        )

    def get_carrier_quotes(args: dict) -> dict:
        return _get_with_params(
            client,
            f"{edge}/carriers/{args['carrier_id']}/quotes",
            {
                "origin": args["origin"],
                "destination": args["destination"],
                "quantity": args["quantity"],
            },
            edge_headers,
        )

    def get_port_status(args: dict) -> dict:
        return _get(client, f"{edge}/ports/{args['port_code'].upper()}", edge_headers)

    def search_trade_knowledge(args: dict) -> dict:
        return _get_with_params(
            client, f"{edge}/kb/search", {"q": args["query"]}, edge_headers
        )

    def get_order(args: dict) -> dict:
        return _get(
            client, f"{edge}/procurement/orders/{args['order_id']}", edge_headers
        )

    def place_order(args: dict) -> dict:
        resp = client.post(
            f"{edge}/procurement/orders", json=args, headers=edge_headers
        )
        if resp.status_code >= 400:
            raise ToolError(f"order rejected: {resp.text[:300]}")
        return resp.json()

    def mesh_status(_args: dict) -> dict:
        return _get(client, f"{registry}/v1/stats")

    return {
        "get_vendor_quotes": get_vendor_quotes,
        "get_carrier_quotes": get_carrier_quotes,
        "get_port_status": get_port_status,
        "search_trade_knowledge": search_trade_knowledge,
        "get_order": get_order,
        "place_order": place_order,
        "mesh_status": mesh_status,
    }


def _get_with_params(
    client: httpx.Client,
    url: str,
    params: dict,
    headers: dict[str, str] | None = None,
) -> dict:
    resp = client.get(url, params=params, headers=headers or {})
    if resp.status_code == 404:
        raise ToolError(f"not found: {url.rsplit('/', 1)[-1]}")
    if resp.status_code >= 400:
        raise ToolError(f"upstream {resp.status_code}: {resp.text[:200]}")
    return resp.json()


# ---------------------------------------------------------------- app


def create_app(config: McpConfig | None = None) -> FastAPI:
    """Build the MCP server app (module-level `app` uses environment config)."""
    cfg = config or McpConfig.from_env()
    allowed_tools = toolset_names(cfg.toolset)
    advertised = [t for t in TOOLS if t["name"] in allowed_tools]

    owns_client = cfg.client is None
    client = cfg.client or httpx.Client(timeout=cfg.timeout)
    executors = make_executors(cfg, client)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if owns_client:
            client.close()

    app = FastAPI(
        title="SuperBlueprint MCP Tools", version="0.2.0", lifespan=lifespan
    )

    def rpc_result(req_id: Any, result: dict) -> JSONResponse:
        return JSONResponse({"jsonrpc": "2.0", "id": req_id, "result": result})

    def rpc_error(req_id: Any, code: int, message: str) -> JSONResponse:
        return JSONResponse(
            {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}
        )

    def tool_result(req_id: Any, payload: Any, is_error: bool) -> JSONResponse:
        result: dict[str, Any] = {
            "content": [{"type": "text", "text": json.dumps(payload)}],
            "isError": is_error,
        }
        if is_error:
            result["structuredContent"] = {"error": str(payload)}
        else:
            result["structuredContent"] = payload
        return rpc_result(req_id, result)

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": SERVICE_NAME, "toolset": cfg.toolset}

    @app.post("/mcp")
    async def mcp(
        request: Request, x_service_token: str | None = Header(default=None)
    ) -> JSONResponse:
        if cfg.service_token and (
            x_service_token is None
            or not constant_time_equals(x_service_token, cfg.service_token)
        ):
            raise HTTPException(status_code=403, detail="invalid service token")
        try:
            body = await request.json()
        except ValueError:
            return rpc_error(None, -32600, "request body is not valid JSON")

        if (
            not isinstance(body, dict)
            or body.get("jsonrpc") != "2.0"
            or not isinstance(body.get("method"), str)
            or "id" not in body
        ):
            req_id = body.get("id") if isinstance(body, dict) else None
            return rpc_error(req_id, -32600, "malformed JSON-RPC 2.0 request")

        method = body["method"]
        req_id = body["id"]
        params = body.get("params") or {}

        if method == "initialize":
            return rpc_result(
                req_id,
                {
                    "protocolVersion": PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            )
        if method == "tools/list":
            return rpc_result(req_id, {"tools": advertised})
        if method == "tools/call":
            name = params.get("name")
            arguments = params.get("arguments") or {}
            if name not in allowed_tools:
                return rpc_error(
                    req_id,
                    -32602,
                    f"unknown tool for toolset {cfg.toolset!r}: {name}",
                )
            try:
                validate_arguments(name, arguments)
                payload = executors[name](arguments)
            except ToolError as exc:
                return tool_result(req_id, str(exc), is_error=True)
            except httpx.HTTPError as exc:
                return tool_result(req_id, f"tool upstream unreachable: {exc}", is_error=True)
            return tool_result(req_id, payload, is_error=False)
        return rpc_error(req_id, -32601, f"method not found: {method}")

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    uvicorn.run(app, host=settings.host, port=settings.port)
