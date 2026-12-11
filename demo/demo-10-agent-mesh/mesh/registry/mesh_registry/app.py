"""mesh-registry — agent identity, lifecycle, and discovery for the Agent Mesh.

Implements the mesh-registry contract from docs/CONTRACTS.md:

* onboarding: Ed25519 public key -> AgentRecord (status active) + one-time mesh
  token (HMAC over agent_id with a persisted registry secret)
* heartbeats (liveness) and capability/status/zone discovery
* retirement (self Bearer token or X-Admin-Token) with token invalidation
* fast in-process token verification — every authenticated mesh call resolves
  through POST /v1/tokens/verify here

Run: ``python -m mesh_registry.app`` (env: PORT, SUPERBP_DATA_DIR,
ENROLLMENT_SECRET, TOKEN_TTL_SECONDS, ADMIN_TOKEN — see README.md).
"""

from __future__ import annotations

from uuid import uuid4

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel
from superbp_common.config import env_str, load_service_settings
from superbp_common.crypto import constant_time_equals
from superbp_common.schemas import (
    AgentRecord,
    AgentStatus,
    HeartbeatRequest,
    OnboardRequest,
    OnboardResponse,
    TokenVerifyResponse,
    utcnow,
)
from superbp_common.telemetry import setup_telemetry

from .store import RegistryStore

TRACER, METER = setup_telemetry("mesh-registry")
SETTINGS = load_service_settings("mesh-registry", 8100)

STORE = RegistryStore(SETTINGS.data_dir)

app = FastAPI(
    title="mesh-registry",
    version="0.1.0",
    description="Agent identity, lifecycle, and discovery for the Agent Mesh control plane.",
)


class TokenVerifyRequest(BaseModel):
    """Body of POST /v1/tokens/verify."""

    token: str


def _bearer_token(request: Request) -> str | None:
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        return None
    token = auth.removeprefix("Bearer ").strip()
    return token or None


def require_token(request: Request) -> AgentRecord:
    """Authenticate via Bearer mesh token (verified in-process, not over HTTP).

    Raises 401 when the token is missing, malformed, expired, or belongs to an
    unknown or retired agent.
    """
    token = _bearer_token(request)
    if token is None:
        raise HTTPException(status_code=401, detail="missing bearer token")
    result = STORE.verify(token)
    if not result.get("valid"):
        raise HTTPException(status_code=401, detail="invalid token")
    record = STORE.get(result["agent_id"])
    if record is None:  # defensive: verify() already guarantees existence
        raise HTTPException(status_code=401, detail="invalid token")
    return record


def _admin_authorized(request: Request) -> bool:
    admin = request.headers.get("x-admin-token")
    return admin is not None and constant_time_equals(admin, env_str("ADMIN_TOKEN", "mesh-admin"))


@app.post("/v1/agents/onboard", status_code=201, response_model=OnboardResponse)
def onboard(req: OnboardRequest) -> OnboardResponse:
    """Onboard an agent: validates the optional enrollment secret, rejects
    duplicate active names (409), stores the AgentRecord, mints the mesh token."""
    enrollment_secret = env_str("ENROLLMENT_SECRET", "")
    if enrollment_secret:
        provided = req.enrollment_secret or ""
        if not constant_time_equals(provided, enrollment_secret):
            raise HTTPException(status_code=403, detail="enrollment secret mismatch")
    with STORE.lock:
        if STORE.find_active_by_name(req.name) is not None:
            raise HTTPException(
                status_code=409, detail=f"agent name {req.name!r} is already active"
            )
        agent_id = str(uuid4())
        record = AgentRecord(
            agent_id=agent_id,
            name=req.name,
            role=req.role,
            capabilities=req.capabilities,
            public_key=req.public_key,
            owner=req.owner,
            org=req.org,
            zone=req.zone,
            status=AgentStatus.active,
        )
        mesh_token, expires_at = STORE.mint_and_store_token(agent_id)
        STORE.add_agent(record, mesh_token, expires_at)
    return OnboardResponse(agent_id=agent_id, mesh_token=mesh_token, token_expires_at=expires_at)


@app.post("/v1/agents/{agent_id}/heartbeat")
def heartbeat(agent_id: str, req: HeartbeatRequest, request: Request) -> dict:
    """Update last_heartbeat for the authenticated agent."""
    record = require_token(request)
    with STORE.lock:
        target = STORE.get(agent_id)
        if target is None:
            raise HTTPException(status_code=404, detail="unknown agent")
        if record.agent_id != agent_id:
            raise HTTPException(status_code=403, detail="token belongs to a different agent")
        target.last_heartbeat = utcnow()
        STORE.persist()
    return {"ok": True, "last_heartbeat": target.last_heartbeat}


@app.get("/v1/agents")
def list_agents(
    status: str = "active",
    capability: str | None = None,
    zone: str | None = None,
    role: str | None = None,
    org: str | None = None,
) -> dict:
    """List agents filtered by status (default active; 'all' disables the filter),
    capability (record.capabilities contains the value), zone, role, and org.

    ``role`` and ``org`` support the federated topology: brokers resolve the
    broker of a partner organisation (role=broker&org=...) and agents resolve
    their own organisation's airlock (role=airlock&org=...)."""
    with STORE.lock:
        agents = list(STORE.agents.values())
    effective_status = status or "active"
    if effective_status != "all":
        agents = [a for a in agents if a.status == effective_status]
    if capability:
        agents = [a for a in agents if capability in a.capabilities]
    if zone:
        agents = [a for a in agents if a.zone == zone]
    if role:
        agents = [a for a in agents if a.role == role]
    if org:
        agents = [a for a in agents if a.org == org]
    return {"agents": [a.model_dump() for a in agents]}


@app.get("/v1/agents/{agent_id}", response_model=AgentRecord)
def get_agent(agent_id: str) -> AgentRecord:
    record = STORE.get(agent_id)
    if record is None:
        raise HTTPException(status_code=404, detail="unknown agent")
    return record


@app.post("/v1/agents/{agent_id}/retire")
def retire(agent_id: str, request: Request) -> dict:
    """Retire an agent: Bearer token of that agent, or X-Admin-Token.

    Retirement sets status=retired and invalidates the agent's tokens.
    """
    if request.headers.get("x-admin-token") is not None:
        if not _admin_authorized(request):
            raise HTTPException(status_code=401, detail="invalid admin token")
    else:
        record = require_token(request)
        if record.agent_id != agent_id:
            raise HTTPException(status_code=403, detail="token belongs to a different agent")
    with STORE.lock:
        if STORE.get(agent_id) is None:
            raise HTTPException(status_code=404, detail="unknown agent")
        STORE.retire(agent_id)
    return {"ok": True, "status": "retired"}


@app.post("/v1/tokens/verify", response_model=TokenVerifyResponse)
def verify_token_endpoint(req: TokenVerifyRequest) -> TokenVerifyResponse:
    """Verify a mesh token: signature, existence, active status, expiry."""
    return TokenVerifyResponse(**STORE.verify(req.token))


@app.get("/v1/stats")
def stats() -> dict:
    with STORE.lock:
        agents = list(STORE.agents.values())
    active = sum(1 for a in agents if a.status == AgentStatus.active)
    return {"active": active, "retired": len(agents) - active, "onboarded_total": len(agents)}


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "mesh-registry"}


if __name__ == "__main__":
    uvicorn.run(app, host=SETTINGS.host, port=SETTINGS.port)
