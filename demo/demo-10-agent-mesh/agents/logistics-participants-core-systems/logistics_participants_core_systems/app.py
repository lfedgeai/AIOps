"""Logistics Edge — mock vendor, carrier, port, customs, and procurement data.

Stands in for the participants' systems of record so the whole mesh runs
offline. The seeded APAC vendor note and the sea-carrier note contain prompt
injections; they are data, and everything downstream treats them as such.

Writes (order creation, reseed) require ``X-Service-Token``: only the MCP tool
server (on behalf of the broker) may commit a contract. Reads are open inside
the cluster and are mediated by the broker for agents.

See docs/CONTRACTS.md (agents/logistics-participants-core-systems) for the endpoint contract.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import dataclass

import uvicorn
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from superbp_common.config import env_bool, env_str, load_service_settings
from superbp_common.crypto import constant_time_equals
from superbp_common.schemas import utcnow
from superbp_common.telemetry import setup_telemetry

from .store import EdgeStore

logger = __import__("logging").getLogger("logistics_participants_core_systems")

SERVICE_NAME = "logistics-participants-core-systems"
tracer, meter = setup_telemetry(SERVICE_NAME)
settings = load_service_settings(SERVICE_NAME, 8096)


@dataclass
class EdgeConfig:
    """Explicit configuration so tests can construct isolated instances."""

    data_dir: str = "./data"
    seed_on_start: bool = True
    service_token: str = ""
    org_scope: str = ""


def _from_env() -> EdgeConfig:
    return EdgeConfig(
        data_dir=load_service_settings(SERVICE_NAME, 8096).data_dir,
        seed_on_start=env_bool("SUPERBP_SEED", True),
        service_token=env_str("CORE_SYSTEMS_TOKEN", ""),
        org_scope=env_str("EDGE_ORG", ""),
    )


class OrderRequest(BaseModel):
    vendor_id: str
    carrier_id: str
    sku: str = "ELEC-1000"
    quantity: int = Field(gt=0)
    incoterm: str = "DAP"
    destination: str = "Rotterdam"
    required_days: int = Field(default=21, gt=0)
    budget_usd: float = Field(default=500000.0, gt=0)


def create_app(config: EdgeConfig | None = None) -> FastAPI:
    """Build the core-systems app (module-level `app` uses environment config)."""
    cfg = config or _from_env()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store = EdgeStore(
            cfg.data_dir, cfg.seed_on_start, org_scope=cfg.org_scope or None
        )
        _app.state.store = store
        yield

    app = FastAPI(title="SuperBlueprint Logistics Edge", version="0.2.0", lifespan=lifespan)
    app.state.config = cfg

    def store() -> EdgeStore:
        return app.state.store

    def _require_service(token: str | None) -> None:
        if cfg.service_token and (
            token is None or not constant_time_equals(token, cfg.service_token)
        ):
            raise HTTPException(status_code=403, detail="invalid service token")

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": SERVICE_NAME}

    @app.post("/seed")
    def seed(x_service_token: str | None = Header(default=None)) -> dict:
        _require_service(x_service_token)
        data = store().reseed()
        return {
            "ok": True,
            "vendors": len(data["vendors"]),
            "carriers": len(data["carriers"]),
            "ports": len(data["ports"]),
            "kb_docs": len(data["kb_docs"]),
            "orders": len(data["orders"]),
        }

    # ------------------------------------------------------------ vendors

    def _quotes_not_served_here() -> HTTPException:
        """The buyer org's edge holds a supplier catalog, not live quotes."""
        return HTTPException(
            status_code=404,
            detail=(
                "vendor/carrier quotes are served by the participant "
                "organisations' systems of record, not the buyer catalog"
            ),
        )

    @app.get("/vendors")
    def vendors() -> dict:
        return {"vendors": store().vendors()}

    @app.get("/vendors/{vendor_id}")
    def vendor(vendor_id: str) -> dict:
        record = store().vendor(vendor_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"unknown vendor: {vendor_id}")
        return record

    @app.get("/vendors/{vendor_id}/quotes")
    def vendor_quote(vendor_id: str, sku: str = "ELEC-1000", quantity: int = 1) -> dict:
        if cfg.org_scope == "buyer-org":
            raise _quotes_not_served_here()
        quote = store().vendor_quote(vendor_id, sku, quantity)
        if quote is None:
            raise HTTPException(status_code=404, detail=f"unknown vendor: {vendor_id}")
        return quote

    # ------------------------------------------------------------ carriers

    @app.get("/carriers")
    def carriers() -> dict:
        return {"carriers": store().carriers()}

    @app.get("/carriers/{carrier_id}")
    def carrier(carrier_id: str) -> dict:
        record = store().carrier(carrier_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"unknown carrier: {carrier_id}")
        return record

    @app.get("/carriers/{carrier_id}/quotes")
    def carrier_quote(
        carrier_id: str,
        origin: str = "APAC",
        destination: str = "Rotterdam",
        quantity: int = 1,
    ) -> dict:
        if cfg.org_scope == "buyer-org":
            raise _quotes_not_served_here()
        quote = store().carrier_quote(carrier_id, origin, destination, quantity)
        if quote is None:
            raise HTTPException(status_code=404, detail=f"unknown carrier: {carrier_id}")
        return quote

    # ------------------------------------------------------------ ports / kb

    @app.get("/ports/{code}")
    def port(code: str) -> dict:
        record = store().port(code)
        if record is None:
            raise HTTPException(status_code=404, detail=f"unknown port: {code}")
        return record

    @app.get("/kb/search")
    def kb_search(q: str) -> dict:
        return {"query": q, "matches": store().search_knowledge(q)}

    # ------------------------------------------------------------ procurement

    @app.post("/procurement/orders", status_code=201)
    def place_order(
        body: OrderRequest,
        x_service_token: str | None = Header(default=None),
    ) -> dict:
        _require_service(x_service_token)
        if cfg.org_scope and cfg.org_scope != "buyer-org":
            raise HTTPException(
                status_code=403,
                detail=(
                    "orders are committed by the buyer organisation's system "
                    f"of record, not {cfg.org_scope}"
                ),
            )
        try:
            return store().place_order(
                vendor_id=body.vendor_id,
                carrier_id=body.carrier_id,
                sku=body.sku,
                quantity=body.quantity,
                incoterm=body.incoterm,
                destination=body.destination,
                required_days=body.required_days,
                budget_usd=body.budget_usd,
                ts=utcnow(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/procurement/orders/{order_id}")
    def get_order(order_id: str) -> dict:
        order = store().order(order_id)
        if order is None:
            raise HTTPException(status_code=404, detail=f"unknown order: {order_id}")
        return order

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    uvicorn.run(app, host=settings.host, port=settings.port)
