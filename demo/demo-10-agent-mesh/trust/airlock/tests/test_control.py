"""Airlock control-plane tests: the 9-gate service profile for cross-org
control messages (session grants / read receipts relayed by peer airlocks),
plus the local-broker relay ingress.

Every gate has a drop test; the happy path is covered end-to-end by
trust/broker/tests/test_control.py and agents e2e.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from superbp_common.crypto import canonical_json, generate_keypair, sign_bytes, sign_control
from superbp_common.schemas import OnboardRequest, SessionGrant
from trust_airlock.app import (
    GATE_AUTH,
    GATE_DEDUP,
    GATE_FRESHNESS,
    GATE_IDENTITY,
    GATE_SCHEMA,
    GATE_TRUST_MAP,
    AirlockConfig,
    create_app,
)

REGISTRY_PORT = 28990
BROKER_PORT = 28991
PEER_AIRLOCK_PORT = 28992
# NOTE: 28990-28992 is this suite's fixed block. Other suites claim:
# airlock 28910-11, broker 28920-22, broker/control 28930-33, mcp 28940-41,
# agents/helpers 28950+ (dynamic), bridge 28970+ (dynamic). Keep clear.
REGISTRY_URL = f"http://127.0.0.1:{REGISTRY_PORT}"
BROKER_URL = f"http://127.0.0.1:{BROKER_PORT}"
PEER_AIRLOCK_URL = f"http://127.0.0.1:{PEER_AIRLOCK_PORT}"

OWN_ORG = "org-b"
PEER_ORG = "org-a"
CONTROL_TOKEN = "test-control-token"

PRIV_PEER_AIRLOCK, PUB_PEER_AIRLOCK = generate_keypair()
PRIV_PEER_BROKER, PUB_PEER_BROKER = generate_keypair()
PRIV_ROGUE, PUB_ROGUE = generate_keypair()


def make_registry_stub() -> FastAPI:
    app = FastAPI()

    def _record(agent_id: str, role: str, org: str, public_key: str) -> dict:
        return {
            "agent_id": agent_id,
            "name": agent_id,
            "role": role,
            "capabilities": [],
            "public_key": public_key,
            "owner": org,
            "org": org,
            "status": "active",
            "created_at": "2026-01-01T00:00:00Z",
            "last_heartbeat": "2026-01-01T00:00:00Z",
        }

    RECORDS = {
        "airlock-a": _record("airlock-a", "airlock", PEER_ORG, PUB_PEER_AIRLOCK),
        "broker-a": _record("broker-a", "broker", PEER_ORG, PUB_PEER_BROKER),
        "rogue": _record("rogue", "agent", PEER_ORG, PUB_ROGUE),
    }

    @app.get("/v1/agents/{agent_id}")
    def get_agent(agent_id: str) -> dict:
        if agent_id in RECORDS:
            return RECORDS[agent_id]
        raise HTTPException(status_code=404, detail="unknown")

    @app.post("/v1/agents/onboard")
    def onboard(req: OnboardRequest) -> dict:
        raise HTTPException(status_code=409, detail="name exists")

    @app.post("/v1/tokens/verify")
    def verify(body: dict) -> dict:
        return {"valid": False}

    return app


def make_relay_broker_stub(forwarded: list[dict]) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/control/grant")
    async def grant(request=None) -> dict:
        forwarded.append({"path": "/v1/control/grant"})
        return {"ok": True}

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": "stub-broker"}

    return app


@pytest.fixture(scope="module")
def env(serve, tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("airlock-control")
    serve(make_registry_stub(), REGISTRY_PORT)
    forwarded: list[dict] = []
    serve(make_relay_broker_stub(forwarded), BROKER_PORT)
    cfg = AirlockConfig(
        org=OWN_ORG,
        name="airlock-b",
        broker_url=BROKER_URL,
        control_token=CONTROL_TOKEN,
        control_peers={PEER_ORG: PEER_AIRLOCK_URL},
        data_dir=str(data_dir),
        registry_url=REGISTRY_URL,
        upstream_url="",
    )
    client = TestClient(create_app(cfg))
    # pin a known identity so registry lookups resolve our signatures
    core = client.app.state.core
    core.agent_id = "airlock-b"
    return {"client": client, "forwarded": forwarded, "data_dir": str(data_dir)}


def make_grant(
    *,
    audience_org: str = OWN_ORG,
    issued_at: datetime | None = None,
    sign_with: str = PRIV_PEER_BROKER,
    owner_broker_id: str = "broker-a",
    grant_id: str = "G-test",
) -> SessionGrant:
    grant = SessionGrant(
        grant_id=grant_id,
        session_id="S-test",
        task_id="T-test",
        owner_org=PEER_ORG,
        owner_broker_id=owner_broker_id,
        audience_org=audience_org,
        audience_broker_id="airlock-b-broker",
        allowed_tools=["get_vendor_quotes"],
        issued_at=(issued_at or datetime.now(UTC)).isoformat(),
        expires_at="2099-01-01T00:00:00Z",
    )
    if sign_with:
        sign_control(sign_with, grant)
    return grant


def post_control(client: TestClient, grant: SessionGrant, kind: str = "grant", **header_overrides):
    body = {
        "destination_org": grant.audience_org,
        "kind": kind,
        "message": grant.model_dump(),
    }
    raw = canonical_json(body)
    headers = {
        "Content-Type": "application/json",
        "X-Relay-Signature": sign_bytes(PRIV_PEER_AIRLOCK, raw),
        "X-Relay-Ts": datetime.now(UTC).isoformat(),
        "X-Relay-Issuer": "airlock-a",
    }
    headers.update(header_overrides)
    return client.post(f"/v1/control/{kind}", content=raw, headers=headers)


def drop(resp):
    detail = resp.json()["detail"]
    return detail["gate"], detail["reason"]


# ---------------------------------------------------------------- relay ingress


def test_relay_requires_control_token(env):
    resp = env["client"].post(
        "/v1/control/relay",
        json={"destination_org": PEER_ORG, "kind": "grant", "message": {}},
    )
    assert resp.status_code == 403
    assert "control token" in resp.json()["detail"]


def test_relay_unknown_peer_org(env):
    resp = env["client"].post(
        "/v1/control/relay",
        json={"destination_org": "org-z", "kind": "grant", "message": {}},
        headers={"X-Control-Token": CONTROL_TOKEN},
    )
    assert resp.status_code == 404
    assert "no control peer" in resp.json()["detail"]


# ---------------------------------------------------------------- gates


def test_gate_1_rejects_bad_relay_signature(env):
    resp = post_control(
        env["client"],
        make_grant(),
        **{"X-Relay-Signature": "bogus"},
    )
    assert resp.status_code == 403
    assert drop(resp) == (GATE_AUTH, "authenticity_failed")


def test_gate_1_rejects_unknown_relay_issuer(env):
    resp = post_control(env["client"], make_grant(), **{"X-Relay-Issuer": "rogue"})
    assert resp.status_code == 403
    assert drop(resp) == (GATE_AUTH, "authenticity_failed")


def test_gate_2_rejects_wrong_audience(env):
    resp = post_control(env["client"], make_grant(audience_org="org-c"))
    assert resp.status_code == 403
    assert drop(resp) == (GATE_IDENTITY, "not_addressed_here")


def test_gate_3_rejects_malformed_message(env):
    # addressed to this org but not a valid SessionGrant (missing fields)
    body = {
        "destination_org": OWN_ORG,
        "kind": "grant",
        "message": {"audience_org": OWN_ORG, "junk": True},
    }
    raw = canonical_json(body)
    resp = env["client"].post(
        "/v1/control/grant",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-Relay-Signature": sign_bytes(PRIV_PEER_AIRLOCK, raw),
            "X-Relay-Ts": datetime.now(UTC).isoformat(),
            "X-Relay-Issuer": "airlock-a",
        },
    )
    assert resp.status_code == 403
    assert drop(resp) == (GATE_SCHEMA, "malformed")


def test_gate_4_rejects_stale_grant(env):
    resp = post_control(
        env["client"],
        make_grant(issued_at=datetime.now(UTC) - timedelta(minutes=30)),
    )
    assert resp.status_code == 403
    assert drop(resp) == (GATE_FRESHNESS, "expired")


def test_gate_5_rejects_unverified_origin_broker(env):
    # signed by a key that is not the registered broker-a key
    resp = post_control(env["client"], make_grant(sign_with=PRIV_ROGUE))
    assert resp.status_code == 403
    assert drop(resp) == (GATE_TRUST_MAP, "unverified_origin_broker")


def test_gate_5_rejects_non_broker_origin(env):
    # owner_broker_id resolves to a non-broker record in the registry
    resp = post_control(
        env["client"], make_grant(owner_broker_id="rogue", sign_with=PRIV_ROGUE)
    )
    assert resp.status_code == 403
    assert drop(resp) == (GATE_TRUST_MAP, "unverified_origin_broker")


def test_gate_6_dedups_grant_ids(env):
    grant = make_grant(grant_id="G-dedup")
    resp = post_control(env["client"], grant)
    assert resp.status_code == 200, resp.text
    resp = post_control(env["client"], grant)
    assert resp.status_code == 403
    assert drop(resp) == (GATE_DEDUP, "silent")


def test_happy_path_forwards_signed_to_local_broker(env):
    before = len(env["forwarded"])
    resp = post_control(env["client"], make_grant(grant_id="G-happy"))
    assert resp.status_code == 200, resp.text
    assert resp.json() == {"ok": True}
    assert len(env["forwarded"]) == before + 1
    assert env["forwarded"][-1]["path"] == "/v1/control/grant"
