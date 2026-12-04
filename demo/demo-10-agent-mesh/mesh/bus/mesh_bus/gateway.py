"""HTTP access to the mesh registry: token verification (cached) + agent lookups.

The registry base URL is read from MESH_REGISTRY_URL at request time, so
deployments and tests can repoint the bus without a restart. This module is a
deliberate local duplicate (mesh-state has its own): mesh services stay
independent and common/ is not extended for mesh-internal concerns.
"""

from __future__ import annotations

import threading
import time
from typing import Any

import httpx
from superbp_common.config import env_str
from superbp_common.schemas import AgentRecord

DEFAULT_REGISTRY_URL = "http://127.0.0.1:8100"
VERIFY_CACHE_TTL_SECONDS = 30.0


class RegistryGateway:
    """Calls mesh-registry over HTTP.

    ``verify_token`` caches results (positive and negative) for 30 s per
    docs/CONTRACTS.md; agent lookups are uncached so retirements take effect on
    the next message. Registry errors fail closed (tokens are treated invalid).
    """

    def __init__(
        self, verify_cache_ttl: float = VERIFY_CACHE_TTL_SECONDS, timeout: float = 5.0
    ) -> None:
        self.verify_cache_ttl = verify_cache_ttl
        self.timeout = timeout
        self._verify_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._cache_lock = threading.Lock()

    def _base_url(self) -> str:
        return env_str("MESH_REGISTRY_URL", DEFAULT_REGISTRY_URL).rstrip("/")

    def verify_token(self, token: str) -> dict[str, Any]:
        """Verify a mesh token against the registry (30 s cache)."""
        now = time.monotonic()
        with self._cache_lock:
            cached = self._verify_cache.get(token)
        if cached is not None and cached[0] > now:
            return cached[1]
        result: dict[str, Any] = {"valid": False}
        try:
            resp = httpx.post(
                f"{self._base_url()}/v1/tokens/verify",
                json={"token": token},
                timeout=self.timeout,
            )
            if resp.status_code == 200:
                try:
                    result = resp.json()
                except ValueError:
                    result = {"valid": False}
        except httpx.HTTPError:
            result = {"valid": False, "reason": "registry_unreachable"}
        expires = time.monotonic() + self.verify_cache_ttl
        with self._cache_lock:
            self._verify_cache[token] = (expires, result)
        return result

    def get_agent(self, agent_id: str) -> AgentRecord | None:
        """Fetch an agent record; None when unknown or unreachable."""
        try:
            resp = httpx.get(f"{self._base_url()}/v1/agents/{agent_id}", timeout=self.timeout)
        except httpx.HTTPError:
            return None
        if resp.status_code != 200:
            return None
        try:
            return AgentRecord.model_validate(resp.json())
        except ValueError:
            return None

    def list_active_agents(self) -> list[AgentRecord]:
        """List all active agents (used for broadcast fan-out)."""
        try:
            resp = httpx.get(
                f"{self._base_url()}/v1/agents",
                params={"status": "active"},
                timeout=self.timeout,
            )
        except httpx.HTTPError:
            return []
        if resp.status_code != 200:
            return []
        try:
            return [AgentRecord.model_validate(a) for a in resp.json().get("agents", [])]
        except ValueError:
            return []
