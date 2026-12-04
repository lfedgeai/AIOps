"""Logistics Agents — independent buyer, vendor, and carrier peers.

One codebase, three roles selected by ``AGENT_ROLE``:

- ``buyer`` (task owner): ``POST /chat`` (airlock entry), ``POST /task``
  (internal structured entry), ``GET /task/{task_id}`` — runs the sourcing
  protocol.
- ``vendor`` / ``carrier`` (helpers): no public task API; they answer
  ``rfq.request`` / ``route.request`` messages from their mesh inbox.

All roles expose ``GET /healthz`` and ``GET /status`` and keep answering them
even when the mesh is unreachable.

The buyer only accepts ``/chat`` from the airlock: the forwarded body is
signed with the airlock's Ed25519 identity and checked against the public key
the airlock registered with the registry. The structured ``/task`` route is for
internal tooling and requires ``X-Internal-Token`` when configured.
"""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from datetime import UTC, datetime

import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel
from superbp_common.config import load_service_settings
from superbp_common.crypto import constant_time_equals, verify_bytes, verify_ptc
from superbp_common.schemas import LogisticsTaskRequest, PTCEnvelope
from superbp_common.telemetry import setup_telemetry

from .behavior import process_task
from .runtime import AgentConfig, AgentRuntime
from .synthesis import parse_chat_message

logger = logging.getLogger("logistics_agents")

SERVICE_NAME = "logistics-agents"
tracer, meter = setup_telemetry(SERVICE_NAME)
settings = load_service_settings(SERVICE_NAME, 8090)

AIRLOCK_WINDOW_SECONDS = 300.0


class ChatRequest(BaseModel):
    message: str
    meta: dict = {}


def _parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def create_app(config: AgentConfig | None = None) -> FastAPI:
    """Build one agent app (module-level `app` uses environment config)."""
    cfg = config or AgentConfig.from_env()
    runtime = AgentRuntime(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        runtime.start()
        try:
            yield
        finally:
            runtime.stop()

    app = FastAPI(
        title=f"SuperBlueprint Logistics Agent ({cfg.role})",
        version="0.2.0",
        lifespan=lifespan,
    )
    app.state.runtime = runtime
    app.state.config = cfg

    def _require_internal(token: str | None) -> None:
        if cfg.internal_token and (
            token is None or not constant_time_equals(token, cfg.internal_token)
        ):
            raise HTTPException(status_code=403, detail="invalid internal token")

    def _verify_airlock(request: Request, raw: bytes) -> None:
        if not cfg.require_airlock_signature:
            return
        signature = request.headers.get("X-Airlock-Signature")
        ts = _parse_ts(request.headers.get("X-Airlock-Ts"))
        issuer = request.headers.get("X-Airlock-Issuer")
        if not signature or ts is None:
            raise HTTPException(status_code=401, detail="missing airlock signature")
        if abs((datetime.now(UTC) - ts).total_seconds()) > AIRLOCK_WINDOW_SECONDS:
            raise HTTPException(status_code=401, detail="stale airlock signature")
        key = runtime.airlock_public_key(issuer)
        if key is None or not verify_bytes(key, signature, raw):
            raise HTTPException(status_code=401, detail="invalid airlock signature")

    def _parse_ptc(raw_ptc: object) -> dict | None:
        if not isinstance(raw_ptc, dict):
            return None
        try:
            envelope = PTCEnvelope.model_validate(raw_ptc)
        except ValueError:
            logger.warning("ignoring malformed meta.ptc envelope")
            return None
        if cfg.require_airlock_signature:
            key = runtime.airlock_public_key(envelope.issuer)
            if key is None or not verify_ptc(key, envelope):
                raise HTTPException(status_code=401, detail="invalid PTC envelope")
        return envelope.model_dump()

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": f"logistics-agent-{cfg.role}"}

    @app.get("/status")
    def status() -> dict:
        return runtime.status()

    def _start_task(
        sku: str,
        quantity: int,
        destination: str,
        required_days: int,
        budget_usd: float,
        incoterm: str,
        notes: str,
        ptc: dict | None,
    ) -> dict:
        task = runtime.tasks.create(
            sku,
            quantity,
            destination,
            required_days,
            budget_usd,
            incoterm,
            notes,
            ptc_envelope=ptc,
        )
        threading.Thread(
            target=process_task,
            args=(runtime, dict(task)),
            daemon=True,
            name=f"{cfg.name}-task-{task['task_id']}",
        ).start()
        return task

    if cfg.role == "buyer":

        @app.post("/chat", status_code=202)
        async def chat(request: Request) -> dict:
            raw = await request.body()
            _verify_airlock(request, raw)
            try:
                body = ChatRequest.model_validate_json(raw)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail="invalid chat body") from exc
            parsed = parse_chat_message(body.message)
            ptc = _parse_ptc(body.meta.get("ptc"))
            task = _start_task(
                parsed["sku"],
                parsed["quantity"],
                parsed["destination"],
                parsed["required_days"],
                parsed["budget_usd"],
                parsed["incoterm"],
                parsed["notes"],
                ptc,
            )
            return {"task_id": task["task_id"], "status": "accepted"}

        @app.post("/task", status_code=202)
        def create_task(
            body: LogisticsTaskRequest,
            x_internal_token: str | None = Header(default=None),
        ) -> dict:
            _require_internal(x_internal_token)
            task = _start_task(
                body.sku,
                body.quantity,
                body.destination,
                body.required_days,
                body.budget_usd,
                body.incoterm,
                body.notes or "",
                None,
            )
            return {"task_id": task["task_id"], "status": "accepted"}

        @app.get("/task/{task_id}")
        def get_task(
            task_id: str, x_internal_token: str | None = Header(default=None)
        ) -> dict:
            _require_internal(x_internal_token)
            task = runtime.tasks.get(task_id)
            if task is None:
                raise HTTPException(
                    status_code=404, detail=f"unknown task: {task_id}"
                )
            response = {"task_id": task["task_id"], "status": task["status"]}
            if task.get("result") is not None:
                response["result"] = task["result"]
            if task.get("intent_id"):
                response["intent_id"] = task["intent_id"]
            return response

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    uvicorn.run(app, host=settings.host, port=settings.port)
