"""GAL Broker — FastAPI service (PDP + tool execution + audit).

One broker per organisation in the federated deployment (BROKER_ORG). It
serves only its own organisation's agents, decides and executes only its
organisation's toolset (BROKER_TOOLSET), and holds only its own organisation's
MCP credentials. Cross-organisation control (session grants out, read receipts
in) transits the org airlock — a broker never dials another broker.

Endpoints (see docs/CONTRACTS.md, trust/broker):
    POST /v1/call                        Bearer mesh token; ToolCall -> ToolResult
    POST /v1/bus/send                    Bearer mesh token; egress publish
    POST /v1/tasks/{task_id}/session     Bearer mesh token; create a task session
    POST /v1/tasks/{task_id}/grants      Bearer mesh token; issue session grants
    POST /v1/control/grant               airlock-forwarded; store an inbound grant
    POST /v1/control/receipt             airlock-forwarded; record a read receipt
    GET  /v1/intents[?status=]           list intents
    GET  /v1/intents/{id}                one intent
    POST /v1/intents/{id}/decision       X-Bridge-Token; {approve, decided_by, note?}
    POST /v1/sessions/{session_id}/reset X-Admin-Token; clears taint
    GET  /v1/grants/{agent_id}           GAL grants for an agent
    POST /v1/grants/{agent_id}/escalate  X-Admin-Token; maker != checker
    POST /v1/grants/{agent_id}/demote    X-Admin-Token
    GET  /v1/audit[?limit=]              audit records
    GET  /v1/audit/verify                hash-chain verification
    GET  /v1/audit/checkpoint            signed head hash (external anchoring)
    GET  /v1/identity                    broker PTC public key
    GET  /v1/manifest                    tool classification manifest

Sandbox relays (agents that may only reach their org airlock + broker):
    POST /v1/relay/onboard               forward onboarding to the registry
    POST /v1/relay/tokens/verify         forward token verification
    POST /v1/relay/heartbeat             forward heartbeat (Bearer passthrough)
    GET  /v1/relay/agents[?capability=]  forward discovery
    GET  /v1/relay/agents/{agent_id}     forward record lookup
    GET  /v1/relay/inbox                 forward bus inbox poll (Bearer)
    GET  /v1/relay/bus/keys/current      forward bus group-key fetch (Bearer)
    POST /v1/relay/state/{key}/save      forward mesh-state save (Bearer)
    GET  /v1/relay/state/{key}/load      forward mesh-state load (Bearer)
    POST /v1/relay/llm/{path}            forward LLM gateway calls
    GET  /healthz
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from superbp_common.config import load_service_settings
from superbp_common.crypto import constant_time_equals, verify_bytes
from superbp_common.mesh_client import MeshError
from superbp_common.schemas import (
    BusPublishRequest,
    BusPublishResponse,
    GrantDemoteRequest,
    GrantEscalateRequest,
    OnboardRequest,
    ReadReceipt,
    SessionGrant,
    SessionGrantRequest,
    TaskSessionRequest,
    TaskSessionResponse,
    ToolCall,
    ToolResult,
)
from superbp_common.telemetry import setup_telemetry

from .core import (
    WRITE_THRESHOLDS,
    Broker,
    BrokerConfig,
    BrokerError,
    RegistryUnavailable,
)

logger = logging.getLogger("trust_broker")

SERVICE_NAME = "trust-broker"
tracer, meter = setup_telemetry(SERVICE_NAME)
settings = load_service_settings(SERVICE_NAME, 8080)

AIRLOCK_CONTROL_WINDOW_SECONDS = 300.0


class IntentDecisionRequest(BaseModel):
    approve: bool
    decided_by: str
    note: str | None = None


class TokenVerifyRelayRequest(BaseModel):
    token: str


def _bearer_agent_id(broker: Broker, request: Request) -> str:
    auth = request.headers.get("Authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer mesh token")
    token = auth.removeprefix("Bearer ").strip()
    try:
        agent_id = broker.verify_token(token)
    except RegistryUnavailable as exc:
        raise HTTPException(
            status_code=503, detail=f"registry unavailable for token verification: {exc}"
        ) from exc
    if not agent_id:
        raise HTTPException(status_code=401, detail="invalid mesh token")
    return agent_id


def _bearer_own_org_agent_id(broker: Broker, request: Request) -> str:
    """Authenticate an agent AND require it to belong to this broker's org."""
    agent_id = _bearer_agent_id(broker, request)
    if broker.config.org:
        org = broker.agent_org(agent_id)
        if org != broker.config.org:
            raise HTTPException(
                status_code=403,
                detail=(
                    f"this broker serves organisation {broker.config.org} only "
                    f"(caller org: {org or 'unknown'})"
                ),
            )
    return agent_id


def _parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def _verify_own_airlock(broker: Broker, request: Request, raw: bytes) -> None:
    """Control forwards arrive only from THIS org's airlock, signature-verified.

    This is what makes broker-to-broker calls impossible: the broker's control
    surface accepts exclusively its own airlock's signed forward (registry
    role=airlock, org=own org, ±300 s freshness) over the org-internal control
    token. A broker presenting its own credentials here is rejected.
    """
    token = request.headers.get("X-Control-Token")
    if not token or not constant_time_equals(token, broker.config.control_token):
        raise HTTPException(status_code=403, detail="invalid control token")
    signature = request.headers.get("X-Airlock-Signature")
    ts_raw = request.headers.get("X-Airlock-Ts")
    issuer = request.headers.get("X-Airlock-Issuer")
    if not signature or not ts_raw:
        raise HTTPException(status_code=401, detail="missing airlock control signature")
    ts = _parse_ts(ts_raw)
    if ts is None or abs((datetime.now(UTC) - ts).total_seconds()) > (
        AIRLOCK_CONTROL_WINDOW_SECONDS
    ):
        raise HTTPException(status_code=401, detail="stale airlock control signature")
    key = broker.airlock_public_key(issuer)
    if key is None or not verify_bytes(key, signature, raw):
        raise HTTPException(status_code=401, detail="invalid airlock control signature")


def _require_admin(cfg: BrokerConfig, token: str | None) -> None:
    if token is None or not constant_time_equals(token, cfg.admin_token):
        raise HTTPException(status_code=403, detail="invalid admin token")


def _require_bridge(cfg: BrokerConfig, token: str | None) -> None:
    if token is None or not constant_time_equals(token, cfg.bridge_token):
        raise HTTPException(status_code=403, detail="invalid bridge token")


def create_app(config: BrokerConfig | None = None) -> FastAPI:
    """Build the broker app (module-level `app` uses environment config)."""
    cfg = config or BrokerConfig.from_env()
    broker = Broker(cfg)

    app = FastAPI(title="SuperBlueprint GAL Broker", version="0.2.0")
    app.state.broker = broker
    app.state.config = cfg

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": SERVICE_NAME}

    @app.get("/v1/identity")
    def identity() -> dict:
        return broker.identity()

    @app.get("/v1/manifest")
    def manifest() -> dict:
        return {
            "tools": [
                {"name": name, **info} for name, info in broker.tools.items()
            ],
            "toolset": cfg.toolset,
            "org": cfg.org,
            "write_thresholds": {
                f"{scope}:{'reversible' if rev else 'irreversible'}": rung
                for (scope, rev), rung in WRITE_THRESHOLDS.items()
            },
        }

    # ------------------------------------------------------------ relays

    def _passthrough(
        method: str,
        url: str,
        *,
        headers: dict | None = None,
        json_body: dict | None = None,
        params: dict | None = None,
    ) -> JSONResponse:
        try:
            resp = broker.http.request(
                method, url, headers=headers, json=json_body, params=params
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"upstream unreachable: {exc}"
            ) from exc
        try:
            content = resp.json()
        except ValueError:
            content = {"detail": resp.text}
        return JSONResponse(status_code=resp.status_code, content=content)

    def _auth_headers(request: Request) -> dict[str, str]:
        auth = request.headers.get("Authorization", "")
        return {"Authorization": auth} if auth else {}

    @app.post("/v1/relay/onboard", status_code=201)
    def relay_onboard(req: OnboardRequest) -> JSONResponse:
        """Forward agent onboarding to the registry (org-checked)."""
        if cfg.org and req.org != cfg.org:
            raise HTTPException(
                status_code=403,
                detail=f"this broker onboards agents of organisation {cfg.org} only",
            )
        return _passthrough(
            "POST",
            f"{cfg.registry_url}/v1/agents/onboard",
            json_body=req.model_dump(),
        )

    @app.post("/v1/relay/tokens/verify")
    def relay_verify_token(req: TokenVerifyRelayRequest) -> JSONResponse:
        return _passthrough(
            "POST",
            f"{cfg.registry_url}/v1/tokens/verify",
            json_body={"token": req.token},
        )

    @app.post("/v1/relay/heartbeat")
    def relay_heartbeat(request: Request, body: dict) -> JSONResponse:
        agent_id = _bearer_own_org_agent_id(broker, request)
        return _passthrough(
            "POST",
            f"{cfg.registry_url}/v1/agents/{agent_id}/heartbeat",
            headers=_auth_headers(request),
            json_body=body,
        )

    @app.get("/v1/relay/agents")
    def relay_list_agents(
        request: Request,
        capability: str | None = None,
        status: str | None = "active",
        role: str | None = None,
        org: str | None = None,
    ) -> JSONResponse:
        _bearer_own_org_agent_id(broker, request)
        params = {"status": status or "active"}
        if capability:
            params["capability"] = capability
        if role:
            params["role"] = role
        if org:
            params["org"] = org
        return _passthrough(
            "GET", f"{cfg.registry_url}/v1/agents", params=params
        )

    @app.get("/v1/relay/agents/{agent_id}")
    def relay_get_agent(request: Request, agent_id: str) -> JSONResponse:
        _bearer_own_org_agent_id(broker, request)
        return _passthrough("GET", f"{cfg.registry_url}/v1/agents/{agent_id}")

    @app.get("/v1/relay/inbox")
    def relay_inbox(request: Request, peek: int = 0) -> JSONResponse:
        """Forward the calling agent's bus inbox poll (Bearer passthrough)."""
        agent_id = _bearer_own_org_agent_id(broker, request)
        return _passthrough(
            "GET",
            f"{cfg.bus_url}/v1/inbox/{agent_id}",
            headers=_auth_headers(request),
            params={"peek": "1"} if peek else None,
        )

    @app.get("/v1/relay/bus/keys/current")
    def relay_group_key(request: Request) -> JSONResponse:
        _bearer_own_org_agent_id(broker, request)
        return _passthrough(
            "GET",
            f"{cfg.bus_url}/v1/keys/current",
            headers=_auth_headers(request),
        )

    @app.post("/v1/relay/state/{key}/save")
    def relay_state_save(request: Request, key: str, body: dict) -> JSONResponse:
        _bearer_own_org_agent_id(broker, request)
        return _passthrough(
            "POST",
            f"{cfg.state_url}/v1/state/{key}/save",
            headers=_auth_headers(request),
            json_body=body,
        )

    @app.get("/v1/relay/state/{key}/load")
    def relay_state_load(request: Request, key: str) -> JSONResponse:
        _bearer_own_org_agent_id(broker, request)
        return _passthrough(
            "GET",
            f"{cfg.state_url}/v1/state/{key}/load",
            headers=_auth_headers(request),
        )

    @app.post("/v1/relay/llm/{path:path}")
    async def relay_llm(request: Request, path: str) -> JSONResponse:
        """Forward LLM gateway calls for sandboxed agents (org key checked)."""
        if not cfg.llm_url:
            raise HTTPException(status_code=503, detail="no LLM gateway configured")
        if cfg.llm_api_key:
            auth = request.headers.get("Authorization", "")
            if not auth.startswith("Bearer ") or not constant_time_equals(
                auth.removeprefix("Bearer ").strip(), cfg.llm_api_key
            ):
                raise HTTPException(status_code=401, detail="invalid LLM relay key")
        try:
            body = await request.body()
        except Exception as exc:  # noqa: BLE001 — transport-level failure
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        try:
            resp = broker.http.post(
                f"{cfg.llm_url.rstrip('/')}/{path}",
                content=body,
                headers={
                    "Content-Type": "application/json",
                    **({"Authorization": f"Bearer {cfg.llm_api_key}"} if cfg.llm_api_key else {}),
                },
            )
        except httpx.HTTPError as exc:
            raise HTTPException(
                status_code=502, detail=f"LLM gateway unreachable: {exc}"
            ) from exc
        try:
            content = resp.json()
        except ValueError:
            content = {"detail": resp.text}
        return JSONResponse(status_code=resp.status_code, content=content)

    # ------------------------------------------------------------ control plane

    @app.post("/v1/control/grant")
    async def control_grant(request: Request) -> dict:
        """Store an inbound session grant forwarded by the own-org airlock."""
        raw = await request.body()
        _verify_own_airlock(broker, request, raw)
        try:
            body = json.loads(raw)
            grant = SessionGrant.model_validate(body.get("message"))
        except (ValueError, AttributeError) as exc:
            raise HTTPException(status_code=400, detail=f"malformed grant: {exc}") from exc
        try:
            return broker.receive_control_grant(grant)
        except BrokerError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/control/receipt")
    async def control_receipt(request: Request) -> dict:
        """Record a helper broker's read receipt forwarded by the own-org airlock."""
        raw = await request.body()
        _verify_own_airlock(broker, request, raw)
        try:
            body = json.loads(raw)
            receipt = ReadReceipt.model_validate(body.get("message"))
        except (ValueError, AttributeError) as exc:
            raise HTTPException(status_code=400, detail=f"malformed receipt: {exc}") from exc
        try:
            return broker.receive_control_receipt(receipt)
        except BrokerError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ------------------------------------------------------------ agent surface

    @app.post("/v1/call")
    def call_tool(request: Request, call: ToolCall) -> ToolResult:
        agent_id = _bearer_own_org_agent_id(broker, request)
        with tracer.start_as_current_span("broker.call") as span:
            span.set_attribute("broker.tool", call.tool)
            span.set_attribute("broker.session", call.session_id or "")
            span.set_attribute("broker.task_session", bool(call.session_token))
            try:
                result = broker.decide(agent_id, call)
            except BrokerError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            span.set_attribute("broker.decision", result.status)
            return result

    @app.post("/v1/bus/send", response_model=BusPublishResponse)
    def bus_send(request: Request, publish: BusPublishRequest) -> BusPublishResponse:
        """Publish one A2A message through the broker egress.

        The caller authenticates with its mesh token. The broker applies the
        egress policy, redacts proprietary fields, seals the payload, and signs
        the envelope with the broker key before relaying it to the bus.
        """
        agent_id = _bearer_own_org_agent_id(broker, request)
        with tracer.start_as_current_span("broker.bus_publish") as span:
            span.set_attribute("broker.msg_type", publish.msg_type)
            span.set_attribute("broker.to_agent", publish.to_agent)
            try:
                result = broker.publish_bus_message(agent_id, publish)
            except BrokerError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except MeshError as exc:
                raise HTTPException(status_code=502, detail=str(exc)) from exc
            span.set_attribute("broker.message_id", result.message_id)
            span.set_attribute("broker.redactions", len(result.redactions))
            return result

    @app.post("/v1/tasks/{task_id}/session", response_model=TaskSessionResponse)
    def create_task_session(
        task_id: str, request: Request, body: TaskSessionRequest
    ) -> TaskSessionResponse:
        agent_id = _bearer_own_org_agent_id(broker, request)
        if body.task_id != task_id:
            raise HTTPException(status_code=400, detail="task_id does not match path")
        return broker.create_task_session(agent_id, body)

    @app.post("/v1/tasks/{task_id}/grants")
    def issue_grants(
        task_id: str, request: Request, body: SessionGrantRequest
    ) -> dict:
        """Owner-only: authorise helper organisations to read under a session."""
        agent_id = _bearer_own_org_agent_id(broker, request)
        try:
            grants = broker.issue_grants(agent_id, task_id, body)
        except BrokerError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"grants": grants}

    @app.get("/v1/intents")
    def list_intents(status: str | None = None) -> dict:
        return {"intents": [i.model_dump() for i in broker.list_intents(status)]}

    @app.get("/v1/intents/{intent_id}")
    def get_intent(intent_id: str) -> dict:
        intent = broker.get_intent(intent_id)
        if intent is None:
            raise HTTPException(status_code=404, detail=f"unknown intent: {intent_id}")
        return intent.model_dump()

    @app.post("/v1/intents/{intent_id}/decision")
    def decide_intent(
        intent_id: str,
        body: IntentDecisionRequest,
        x_bridge_token: str | None = Header(default=None),
    ) -> ToolResult:
        _require_bridge(cfg, x_bridge_token)
        try:
            return broker.decide_intent(
                intent_id, body.approve, body.decided_by, body.note
            )
        except BrokerError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/sessions/{session_id}/reset")
    def reset_session(
        session_id: str,
        x_admin_token: str | None = Header(default=None),
    ) -> dict:
        _require_admin(cfg, x_admin_token)
        return broker.reset_session(session_id, actor="admin")

    @app.get("/v1/grants/{agent_id}")
    def list_grants(agent_id: str) -> dict:
        return {"grants": [g.model_dump() for g in broker.get_grants(agent_id)]}

    @app.post("/v1/grants/{agent_id}/escalate", status_code=201)
    def escalate(
        agent_id: str,
        body: GrantEscalateRequest,
        x_admin_token: str | None = Header(default=None),
    ) -> dict:
        _require_admin(cfg, x_admin_token)
        if not body.maker.strip() or not body.checker.strip():
            raise HTTPException(status_code=400, detail="maker and checker are required")
        try:
            return broker.escalate(agent_id, body).model_dump()
        except BrokerError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/grants/{agent_id}/demote")
    def demote(
        agent_id: str,
        body: GrantDemoteRequest,
        x_admin_token: str | None = Header(default=None),
    ) -> dict:
        _require_admin(cfg, x_admin_token)
        try:
            return broker.demote(
                agent_id,
                body.action_class,
                body.to_rung.value if body.to_rung else None,
                body.reason,
            ).model_dump()
        except BrokerError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/v1/audit")
    def audit(limit: int = 100) -> dict:
        return {"records": [r.model_dump() for r in broker.audit.records(limit)]}

    @app.get("/v1/audit/verify")
    def audit_verify() -> dict:
        return broker.audit.verify()

    @app.get("/v1/audit/checkpoint")
    def audit_checkpoint() -> dict:
        return broker.checkpoint()

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    uvicorn.run(app, host=settings.host, port=settings.port)
