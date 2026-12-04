"""Minimal MCP client (JSON-RPC 2.0 over HTTP POST /mcp).

Implements the simplified streamable-HTTP transport used by agents/mcp-tools:
initialize, tools/list, tools/call. See docs/CONTRACTS.md.
"""

from __future__ import annotations

import json
from typing import Any

import httpx


class MCPError(Exception):
    """Tool server returned an error or was unreachable."""


class MCPClient:
    def __init__(self, base_url: str, timeout: float = 15.0, service_token: str = ""):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.service_token = service_token
        self._id = 0

    def _headers(self) -> dict[str, str]:
        return {"X-Service-Token": self.service_token} if self.service_token else {}

    def _rpc(self, method: str, params: dict | None = None) -> Any:
        self._id += 1
        body: dict[str, Any] = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            body["params"] = params
        try:
            resp = httpx.post(
                f"{self.base_url}/mcp",
                json=body,
                headers=self._headers(),
                timeout=self.timeout,
            )
            resp.raise_for_status()
            data = resp.json()
        except httpx.HTTPError as exc:
            raise MCPError(f"MCP transport error: {exc}") from exc
        if "error" in data:
            raise MCPError(f"MCP error: {data['error'].get('message')}")
        return data.get("result")

    def initialize(self) -> dict:
        return self._rpc(
            "initialize",
            {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": {"name": "superbp-client", "version": "0.1.0"},
            },
        )

    def list_tools(self) -> list[dict]:
        return self._rpc("tools/list").get("tools", [])

    def call_tool(self, name: str, arguments: dict | None = None) -> dict:
        result = self._rpc("tools/call", {"name": name, "arguments": arguments or {}})
        if result.get("isError"):
            text = ""
            for content in result.get("content", []):
                if content.get("type") == "text":
                    text += content.get("text", "")
            raise MCPError(f"tool {name} failed: {text}")
        if "structuredContent" in result:
            return result["structuredContent"]
        for content in result.get("content", []):
            if content.get("type") == "text":
                try:
                    return json.loads(content["text"])
                except (ValueError, TypeError):
                    return {"text": content["text"]}
        return {}
