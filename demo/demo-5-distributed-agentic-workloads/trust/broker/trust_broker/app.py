"""GAL Broker — FastAPI service (PDP + tool execution + audit, port 8080).

Endpoints (see docs/CONTRACTS.md, trust/broker):
    POST /v1/call                        Bearer mesh token; ToolCall -> ToolResult
    POST /v1/bus/send                    Bearer mesh token; egress publish
    POST /v1/tasks/{task_id}/session     Bearer mesh token; create a task session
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
    GET  /healthz
"""

from __future__ import annotations

import logging

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel
from superbp_common.config import load_service_settings
from superbp_common.crypto import constant_time_equals
from superbp_common.mesh_client import MeshError
from superbp_common.schemas import (
    BusPublishRequest,
    BusPublishResponse,
    GrantDemoteRequest,
    GrantEscalateRequest,
    TaskSessionRequest,
    TaskSessionResponse,
    ToolCall,
    ToolResult,
)
from superbp_common.telemetry import setup_telemetry

from .core import (
    TOOL_MANIFEST,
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


class IntentDecisionRequest(BaseModel):
    approve: bool
    decided_by: str
    note: str | None = None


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
                {"name": name, **info} for name, info in TOOL_MANIFEST.items()
            ],
            "write_thresholds": {
                f"{scope}:{'reversible' if rev else 'irreversible'}": rung
                for (scope, rev), rung in WRITE_THRESHOLDS.items()
            },
        }

    @app.post("/v1/call")
    def call_tool(request: Request, call: ToolCall) -> ToolResult:
        agent_id = _bearer_agent_id(broker, request)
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
        agent_id = _bearer_agent_id(broker, request)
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
        agent_id = _bearer_agent_id(broker, request)
        if body.task_id != task_id:
            raise HTTPException(status_code=400, detail="task_id does not match path")
        return broker.create_task_session(agent_id, body)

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
