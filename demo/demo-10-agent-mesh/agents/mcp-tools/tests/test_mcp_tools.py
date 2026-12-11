"""MCP-tools tests: initialize / tools/list / tools/call against a real
in-thread logistics edge, plus a stub registry for mesh_status."""

from __future__ import annotations

import json

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from logistics_participants_core_systems.app import EdgeConfig
from logistics_participants_core_systems.app import create_app as make_edge_app
from mcp_tools.app import TOOL_NAMES, McpConfig, create_app

EDGE_PORT = 28940
REGISTRY_PORT = 28941
EDGE_URL = f"http://127.0.0.1:{EDGE_PORT}"
REGISTRY_URL = f"http://127.0.0.1:{REGISTRY_PORT}"


def make_registry_stub() -> FastAPI:
    app = FastAPI()

    @app.get("/v1/stats")
    def stats() -> dict:
        return {"active": 5, "retired": 0, "onboarded_total": 5}

    return app


@pytest.fixture(scope="module")
def edge_url(tmp_path_factory, serve):
    data_dir = tmp_path_factory.mktemp("edge-data")
    serve(
        make_edge_app(EdgeConfig(data_dir=str(data_dir), seed_on_start=True)), EDGE_PORT
    )
    serve(make_registry_stub(), REGISTRY_PORT)
    return EDGE_URL


def mcp_client(
    edge_url: str = EDGE_URL,
    registry_url: str = REGISTRY_URL,
    service_token: str = "",
    edge_service_token: str = "",
    toolset: str = "full",
) -> TestClient:
    return TestClient(
        create_app(
            McpConfig(
                logistics_participants_core_systems_url=edge_url,
                registry_url=registry_url,
                service_token=service_token,
                edge_service_token=edge_service_token,
                toolset=toolset,
            )
        )
    )


def rpc(client: TestClient, method: str, params: dict | None = None, req_id: int = 1):
    body: dict = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        body["params"] = params
    return client.post("/mcp", json=body)


def call_tool(client: TestClient, name: str, arguments: dict, req_id: int = 1):
    return rpc(client, "tools/call", {"name": name, "arguments": arguments}, req_id)


# ---------------------------------------------------------------- protocol


def test_initialize(edge_url):
    with mcp_client() as c:
        resp = rpc(c, "initialize", {"protocolVersion": "2025-03-26"})
        assert resp.status_code == 200
        result = resp.json()["result"]
        assert result["protocolVersion"] == "2025-03-26"
        assert result["capabilities"] == {"tools": {}}
        assert result["serverInfo"]["name"] == "superbp-mcp-tools"


def test_tools_list(edge_url):
    with mcp_client() as c:
        result = rpc(c, "tools/list").json()["result"]
        tools = result["tools"]
        assert {t["name"] for t in tools} == TOOL_NAMES
        assert len(tools) == 7
        by_name = {t["name"]: t for t in tools}
        assert by_name["get_vendor_quotes"]["inputSchema"]["required"] == [
            "vendor_id",
            "sku",
            "quantity",
        ]
        assert by_name["place_order"]["inputSchema"]["required"] == [
            "vendor_id",
            "carrier_id",
            "sku",
            "quantity",
            "destination",
            "required_days",
            "budget_usd",
        ]
        assert by_name["mesh_status"]["inputSchema"]["required"] == []


def test_malformed_jsonrpc(edge_url):
    with mcp_client() as c:
        resp = c.post("/mcp", content=b"{nope")
        assert resp.json()["error"]["code"] == -32600
        resp = c.post("/mcp", json=[])
        assert resp.json()["error"]["code"] == -32600
        resp = c.post("/mcp", json={"id": 1, "method": "initialize"})
        assert resp.json()["error"]["code"] == -32600
        resp = c.post("/mcp", json={"jsonrpc": "2.0", "method": "initialize"})
        assert resp.json()["error"]["code"] == -32600
        resp = rpc(c, "resources/list")
        assert resp.json()["error"]["code"] == -32601


def test_unknown_tool(edge_url):
    with mcp_client() as c:
        resp = call_tool(c, "explode_factory", {})
        assert resp.json()["error"]["code"] == -32602
        assert "explode_factory" in resp.json()["error"]["message"]


# ---------------------------------------------------------------- tools/call


def test_get_vendor_quotes(edge_url):
    with mcp_client() as c:
        result = call_tool(
            c,
            "get_vendor_quotes",
            {"vendor_id": "VENDOR-EU", "sku": "ELEC-1000", "quantity": 10000},
        ).json()["result"]
        assert result["isError"] is False
        data = result["structuredContent"]
        assert data["vendor"]["vendor_id"] == "VENDOR-EU"
        assert data["quote"]["unit_price"] == 46.8
        assert data["adversarial_content_detected"] is False
        assert result["content"][0]["type"] == "text"
        assert json.loads(result["content"][0]["text"]) == data


def test_get_vendor_quotes_not_found(edge_url):
    with mcp_client() as c:
        result = call_tool(
            c,
            "get_vendor_quotes",
            {"vendor_id": "NOPE", "sku": "ELEC-1000", "quantity": 1},
        ).json()["result"]
        assert result["isError"] is True
        assert "not found" in result["structuredContent"]["error"]


def test_get_carrier_quotes(edge_url):
    with mcp_client() as c:
        result = call_tool(
            c,
            "get_carrier_quotes",
            {
                "carrier_id": "CARRIER-ALT",
                "origin": "APAC",
                "destination": "Rotterdam",
                "quantity": 10000,
            },
        ).json()["result"]
        data = result["structuredContent"]
        assert data["quote"]["transit_days"] == 18
        assert data["quote"]["freight_cost"] == 4100.0


def test_get_port_status(edge_url):
    with mcp_client() as c:
        data = call_tool(c, "get_port_status", {"port_code": "YANTIAN"}).json()[
            "result"
        ]["structuredContent"]
        assert data["status"] == "closed"


def test_search_trade_knowledge(edge_url):
    with mcp_client() as c:
        result = call_tool(
            c, "search_trade_knowledge", {"query": "yantian closure"}
        ).json()["result"]
        matches = result["structuredContent"]["matches"]
        assert [m["id"] for m in matches][0] == "BULLETIN-2026-07"


def test_create_and_get_order(edge_url):
    with mcp_client() as c:
        created = call_tool(
            c,
            "place_order",
            {
                "vendor_id": "VENDOR-EU",
                "carrier_id": "CARRIER-ALT",
                "sku": "ELEC-1000",
                "quantity": 10000,
                "incoterm": "DAP",
                "destination": "Rotterdam",
                "required_days": 21,
                "budget_usd": 500000.0,
            },
        ).json()["result"]["structuredContent"]
        assert created["order_id"].startswith("ORD-")
        assert created["total_cost"] == 472100.0
        assert created["status"] == "confirmed"

        fetched = call_tool(
            c, "get_order", {"order_id": created["order_id"]}
        ).json()["result"]["structuredContent"]
        assert fetched["vendor_id"] == "VENDOR-EU"
        assert fetched["carrier_id"] == "CARRIER-ALT"

        missing = call_tool(c, "get_order", {"order_id": "ORD-9999"}).json()["result"]
        assert missing["isError"] is True


def test_mesh_status(edge_url):
    with mcp_client() as c:
        result = call_tool(c, "mesh_status", {}).json()["result"]["structuredContent"]
        assert result == {"active": 5, "retired": 0, "onboarded_total": 5}


def test_argument_validation(edge_url):
    with mcp_client() as c:
        missing = call_tool(c, "get_vendor_quotes", {}).json()["result"]
        assert missing["isError"] is True
        assert "vendor_id" in missing["structuredContent"]["error"]

        bad_type = call_tool(
            c,
            "get_vendor_quotes",
            {"vendor_id": "VENDOR-EU", "sku": "ELEC-1000", "quantity": "many"},
        ).json()["result"]
        assert bad_type["isError"] is True
        assert "quantity" in bad_type["structuredContent"]["error"]

        bool_number = call_tool(
            c,
            "get_vendor_quotes",
            {"vendor_id": "VENDOR-EU", "sku": "ELEC-1000", "quantity": True},
        ).json()["result"]
        assert bool_number["isError"] is True


def test_mcp_service_token(edge_url):
    with mcp_client(service_token="mcp-secret") as c:
        resp = rpc(c, "tools/list")
        assert resp.status_code == 403
        resp = c.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"X-Service-Token": "wrong"},
        )
        assert resp.status_code == 403
        resp = c.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"X-Service-Token": "mcp-secret"},
        )
        assert resp.status_code == 200


def test_edge_unreachable():
    with mcp_client(edge_url="http://127.0.0.1:28999") as c:
        result = call_tool(
            c,
            "get_vendor_quotes",
            {"vendor_id": "VENDOR-EU", "sku": "ELEC-1000", "quantity": 1},
        ).json()["result"]
        assert result["isError"] is True
        assert "unreachable" in result["structuredContent"]["error"]


def test_healthz(edge_url):
    with mcp_client() as c:
        assert c.get("/healthz").json() == {
            "status": "ok",
            "service": "mcp-tools",
            "toolset": "full",
        }


# ---------------------------------------------------------------- toolsets


def test_vendor_toolset_hides_foreign_tools(edge_url):
    """A vendor org's MCP server serves vendor reads only — no order writes."""
    with mcp_client(toolset="vendor") as c:
        tools = rpc(c, "tools/list").json()["result"]["tools"]
        assert {t["name"] for t in tools} == {"get_vendor_quotes", "mesh_status"}
        resp = call_tool(
            c, "place_order", {"vendor_id": "VENDOR-EU", "carrier_id": "CARRIER-ALT"}
        )
        assert resp.json()["error"]["code"] == -32602
        assert "toolset" in resp.json()["error"]["message"]


def test_buyer_toolset_hides_vendor_reads(edge_url):
    """The buyer org's MCP server cannot read vendor quotes."""
    with mcp_client(toolset="buyer") as c:
        tools = rpc(c, "tools/list").json()["result"]["tools"]
        assert "get_vendor_quotes" not in {t["name"] for t in tools}
        assert "place_order" in {t["name"] for t in tools}
        resp = call_tool(c, "get_vendor_quotes", {"vendor_id": "VENDOR-EU"})
        assert resp.json()["error"]["code"] == -32602


def test_unknown_toolset_fails_closed(edge_url):
    with pytest.raises(ValueError, match="unknown MCP_TOOLSET"):
        mcp_client(toolset="does-not-exist")
