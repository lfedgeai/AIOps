"""Broker control-plane tests: session grants, read receipts, taint, org gates.

Federated cross-org flow, exercised with in-thread stubs (registry with
role/org records, MCP server, airlock relay). The owner broker issues signed
SessionGrants through its airlock; a helper broker executes reads under the
grant and returns a signed ReadReceipt; the owner broker taints the session
from the receipt and holds writes.
"""

from __future__ import annotations

from datetime import UTC, datetime

import httpx
import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from superbp_common.crypto import (
    generate_keypair,
    sign_control,
    verify_control,
)
from superbp_common.schemas import OnboardRequest, ReadReceipt, SessionGrant
from trust_airlock.app import AirlockConfig
from trust_airlock.app import create_app as airlock_app
from trust_broker.app import create_app
from trust_broker.core import BrokerConfig

REGISTRY_PORT = 28930
MCP_PORT = 28931
AIRLOCK_A_PORT = 28932
AIRLOCK_B_PORT = 28933

REGISTRY_URL = f"http://127.0.0.1:{REGISTRY_PORT}"
MCP_URL = f"http://127.0.0.1:{MCP_PORT}"
AIRLOCK_A_URL = f"http://127.0.0.1:{AIRLOCK_A_PORT}"
AIRLOCK_B_URL = f"http://127.0.0.1:{AIRLOCK_B_PORT}"

OWNER_ORG = "org-a"
HELPER_ORG = "org-b"
CONTROL_TOKEN = "test-control-token"
ADMIN_TOKEN = "test-admin"

TOKEN_OWNER = "tok-owner"  # ag-owner, org-a (task owner)
TOKEN_OWNER2 = "tok-owner2"  # ag-owner2, org-a (same org, NOT the owner)
TOKEN_HELPER = "tok-helper"  # ag-helper, org-b (vendor agent)

PRIV_OWNER_BROKER, PUB_OWNER_BROKER = generate_keypair()
PRIV_HELPER_BROKER, PUB_HELPER_BROKER = generate_keypair()
PRIV_AIRLOCK_A, PUB_AIRLOCK_A = generate_keypair()
PRIV_AIRLOCK_B, PUB_AIRLOCK_B = generate_keypair()
PRIV_ROGUE, PUB_ROGUE = generate_keypair()


def make_registry_stub(state: dict) -> FastAPI:
    """Registry stub with role/org authority: brokers, airlocks, agents."""
    app = FastAPI()

    @app.post("/v1/tokens/verify")
    def verify(body: dict) -> dict:
        token = body.get("token")
        if token == TOKEN_OWNER:
            return {"valid": True, "agent_id": "ag-owner", "status": "active"}
        if token == TOKEN_OWNER2:
            return {"valid": True, "agent_id": "ag-owner2", "status": "active"}
        if token == TOKEN_HELPER:
            return {"valid": True, "agent_id": "ag-helper", "status": "active"}
        return {"valid": False}

    def _record(agent_id: str, name: str, role: str, org: str, public_key: str) -> dict:
        return {
            "agent_id": agent_id,
            "name": name,
            "role": role,
            "capabilities": [],
            "public_key": public_key,
            "owner": org or "mesh",
            "org": org,
            "status": "active",
            "created_at": "2026-01-01T00:00:00Z",
            "last_heartbeat": "2026-01-01T00:00:00Z",
        }

    RECORDS = {
        "ag-owner": _record("ag-owner", "owner-agent", "buyer", OWNER_ORG, PUB_ROGUE),
        "ag-owner2": _record("ag-owner2", "owner-agent-2", "buyer", OWNER_ORG, PUB_ROGUE),
        "ag-helper": _record("ag-helper", "helper-agent", "vendor", HELPER_ORG, PUB_ROGUE),
        "broker-a": _record("broker-a", "broker-a", "broker", OWNER_ORG, PUB_OWNER_BROKER),
        "broker-b": _record("broker-b", "broker-b", "broker", HELPER_ORG, PUB_HELPER_BROKER),
        "airlock-a": _record(
            "airlock-a", "airlock-a", "airlock", OWNER_ORG, PUB_AIRLOCK_A
        ),
        "airlock-b": _record(
            "airlock-b", "airlock-b", "airlock", HELPER_ORG, PUB_AIRLOCK_B
        ),
    }

    @app.get("/v1/agents/{agent_id}")
    def get_agent(agent_id: str) -> dict:
        if agent_id in RECORDS:
            return RECORDS[agent_id]
        raise HTTPException(status_code=404, detail="unknown")

    @app.get("/v1/agents")
    def list_agents(
        role: str | None = None, org: str | None = None, status: str = "active"
    ) -> dict:
        agents = list(RECORDS.values())
        if role:
            agents = [a for a in agents if a["role"] == role]
        if org:
            agents = [a for a in agents if a["org"] == org]
        return {"agents": agents}

    @app.post("/v1/agents/onboard")
    def onboard(req: OnboardRequest) -> dict:
        # not used by these tests; brokers fall back to local issuer on failure
        raise HTTPException(status_code=409, detail="name exists")

    return app


def make_mcp_stub(state: dict) -> FastAPI:
    app = FastAPI()

    @app.post("/mcp")
    def mcp(body: dict) -> dict:
        state["mcp_calls"] += 1
        return {
            "jsonrpc": "2.0",
            "id": body.get("id"),
            "result": {
                "content": [{"type": "text", "text": "{}"}],
                "isError": False,
                "structuredContent": {
                    "org": HELPER_ORG,
                    "vendor": {"vendor_id": "VENDOR-EU"},
                    "quote": {"unit_price": 46.8},
                },
            },
        }

    return app


def make_airlock(
    org: str,
    broker_url: str,
    peers: dict[str, str],
    data_dir,
    private_key: str,
) -> FastAPI:
    """A real airlock app for org with a preset identity and control peers."""
    cfg = AirlockConfig(
        org=org,
        name=f"airlock-{org}",
        broker_url=broker_url,
        control_token=CONTROL_TOKEN,
        control_peers=peers,
        data_dir=str(data_dir),
        registry_url=REGISTRY_URL,
        upstream_url="",
    )
    app = airlock_app(cfg)
    core = app.state.core
    # pin a known identity so the stub registry records match the signatures
    core.private_key = private_key
    core.public_key = (
        PUB_AIRLOCK_A if org == OWNER_ORG else PUB_AIRLOCK_B
    )
    core.agent_id = "airlock-a" if org == OWNER_ORG else "airlock-b"
    return app


def make_broker(
    data_dir,
    org: str,
    toolset: str = "full",
    airlock_url: str = AIRLOCK_A_URL,
    captured: list[dict] | None = None,
    identity: tuple[str, str] | None = None,
) -> TestClient:
    cfg = BrokerConfig(
        registry_url=REGISTRY_URL,
        mcp_url=MCP_URL,
        data_dir=str(data_dir),
        admin_token=ADMIN_TOKEN,
        org=org,
        name=f"broker-{org}",
        airlock_url=airlock_url,
        control_token=CONTROL_TOKEN,
        toolset=toolset,
    )
    client = TestClient(create_app(cfg))
    if identity is not None:
        broker = client.app.state.broker
        broker.broker_agent_id = identity[0]
        broker.private_key = identity[1]
        broker.public_key = (
            PUB_OWNER_BROKER if identity[0] == "broker-a" else PUB_HELPER_BROKER
        )
    return client


class _ForwardResponse:
    def __init__(self, resp):
        self.status_code = resp.status_code
        self._resp = resp

    def json(self):
        return self._resp.json()

    @property
    def text(self):
        return self._resp.text


class _Forwarder:
    """Route an airlock's outbound HTTP in-process.

    Relay hops to the peer airlock go over real HTTP (both airlocks are
    served in-thread); the local-broker emit hop (whose URL is a placeholder)
    is routed to the broker's TestClient.
    """

    def __init__(self, client: TestClient, real_prefixes: tuple[str, ...]):
        self.client = client
        self.real_prefixes = real_prefixes

    def post(self, url: str, **kwargs):
        if any(url.startswith(prefix) for prefix in self.real_prefixes):
            return httpx.post(url, **kwargs)
        path = url.split("/v1/control")[-1]
        return _ForwardResponse(
            self.client.post(
                f"/v1/control{path}",
                content=kwargs.get("content") or b"",
                headers=kwargs.get("headers") or {},
            )
        )

    def close(self):
        pass


@pytest.fixture(scope="module")
def stubs(serve, tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("control-data")
    state = {"mcp_calls": 0}
    serve(make_registry_stub(state), REGISTRY_PORT)
    serve(make_mcp_stub(state), MCP_PORT)

    # airlock A (owner org): relays grants OUT to airlock B over real HTTP
    airlock_a = make_airlock(
        OWNER_ORG,
        broker_url="http://owner-broker.invalid",
        peers={HELPER_ORG: AIRLOCK_B_URL},
        data_dir=data_dir / "airlock-a",
        private_key=PRIV_AIRLOCK_A,
    )
    # airlock B (helper org): relays receipts back to airlock A over real HTTP
    airlock_b = make_airlock(
        HELPER_ORG,
        broker_url="http://helper-broker.invalid",
        peers={OWNER_ORG: AIRLOCK_A_URL},
        data_dir=data_dir / "airlock-b",
        private_key=PRIV_AIRLOCK_B,
    )
    serve(airlock_a, AIRLOCK_A_PORT)

    owner = make_broker(
        data_dir / "broker-a",
        OWNER_ORG,
        toolset="buyer",
        airlock_url=AIRLOCK_A_URL,
        identity=("broker-a", PRIV_OWNER_BROKER),
    )
    helper = make_broker(
        data_dir / "broker-b",
        HELPER_ORG,
        toolset="vendor",
        airlock_url=AIRLOCK_B_URL,
        identity=("broker-b", PRIV_HELPER_BROKER),
    )
    # airlock A emits receipts to the owner broker (in-process TestClient) but
    # relays grants to airlock B over real HTTP; airlock B mirrors that.
    airlock_a.state.core._client = _Forwarder(owner, real_prefixes=(AIRLOCK_B_URL,))
    airlock_b.state.core._client = _Forwarder(helper, real_prefixes=(AIRLOCK_A_URL,))

    serve(airlock_b, AIRLOCK_B_PORT)

    return {
        "data_dir": str(data_dir),
        "owner": owner,
        "helper": helper,
        "airlock_a": airlock_a,
        "airlock_b": airlock_b,
        "state": state,
    }


def new_session(client: TestClient, task_id: str, token: str = TOKEN_OWNER) -> dict:
    resp = client.post(
        f"/v1/tasks/{task_id}/session",
        json={"task_id": task_id},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


def issue(stubs, task_id: str, tools: list[str] | None = None) -> list[dict]:
    resp = stubs["owner"].post(
        f"/v1/tasks/{task_id}/grants",
        json={"orgs": [HELPER_ORG], "tools": tools or ["get_vendor_quotes"]},
        headers={"Authorization": f"Bearer {TOKEN_OWNER}"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["grants"]


def helper_read(stubs, session_id: str, tool: str = "get_vendor_quotes") -> dict:
    resp = stubs["helper"].post(
        "/v1/call",
        json={"session_id": session_id, "tool": tool, "args": {"vendor_id": "VENDOR-EU"}},
        headers={"Authorization": f"Bearer {TOKEN_HELPER}"},
    )
    assert resp.status_code == 200, resp.text
    return resp.json()


# ---------------------------------------------------------------- issuance


def test_issue_grants_owner_only(stubs):
    new_session(stubs["owner"], "T-C1")
    # a foreign-org agent cannot use this broker at all (org gate)
    resp = stubs["owner"].post(
        "/v1/tasks/T-C1/grants",
        json={"orgs": [HELPER_ORG], "tools": ["get_vendor_quotes"]},
        headers={"Authorization": f"Bearer {TOKEN_HELPER}"},
    )
    assert resp.status_code == 403
    assert OWNER_ORG in resp.json()["detail"]
    # a same-org agent that is not the session owner is refused by the PDP
    resp = stubs["owner"].post(
        "/v1/tasks/T-C1/grants",
        json={"orgs": [HELPER_ORG], "tools": ["get_vendor_quotes"]},
        headers={"Authorization": f"Bearer {TOKEN_OWNER2}"},
    )
    assert resp.status_code == 400
    assert "owner" in resp.json()["detail"]


def test_issue_grants_signs_and_delivers(stubs):
    new_session(stubs["owner"], "T-C2")
    grants = issue(stubs, "T-C2")
    assert grants[0]["delivered"] is True
    assert grants[0]["org"] == HELPER_ORG
    assert grants[0]["grant_id"].startswith("G-")
    # the grant was handed to the owner's airlock relay and reached the helper
    # org's airlock, which forwarded it to the helper broker (signed forward)
    helper_core = stubs["helper"].app.state.broker
    stored = helper_core.control_grants.get(grants[0]["session_id"], {}).get(OWNER_ORG)
    assert stored is not None, "grant not stored at the helper broker"
    grant = SessionGrant.model_validate(stored)
    assert grant.allowed_tools == ["get_vendor_quotes"]
    assert verify_control(PUB_OWNER_BROKER, grant), "grant signature must verify"


def test_issue_grants_requires_session(stubs):
    resp = stubs["owner"].post(
        "/v1/tasks/T-NOPE/grants",
        json={"orgs": [HELPER_ORG], "tools": ["get_vendor_quotes"]},
        headers={"Authorization": f"Bearer {TOKEN_OWNER}"},
    )
    assert resp.status_code == 400
    assert "no task session" in resp.json()["detail"]


# ---------------------------------------------------------------- federated reads


def test_federated_read_executes_and_sends_receipt(stubs):
    session = new_session(stubs["owner"], "T-C3")
    issue(stubs, "T-C3")
    before = stubs["state"]["mcp_calls"]
    result = helper_read(stubs, session["session_id"])
    assert result["status"] == "ok", result
    assert stubs["state"]["mcp_calls"] == before + 1
    # the read is internal to the helper org: untainted PTC envelope, own issuer
    assert result["ptc"]["taint"] is False
    assert result["ptc"]["issuer"] == "broker-b"
    assert result["ptc"]["org"] == HELPER_ORG

    # the receipt reached the owner broker through the airlock relay and
    # tainted the session (data org != owner org)
    owner_core = stubs["owner"].app.state.broker
    stored = owner_core.task_sessions
    raw = next(
        s for s in stored.values() if s.get("session_id") == session["session_id"]
    )
    assert raw["tainted"] is True
    assert raw["grants"][HELPER_ORG]["receipt"] is not None
    receipts = [r for r in raw["receipts"] if r.get("caller_org") == HELPER_ORG]
    assert receipts and receipts[0]["data_org"] == HELPER_ORG

    records = stubs["owner"].get("/v1/audit", params={"limit": 200}).json()["records"]
    assert any(
        r["action"] == "control.receipt" and r["decision"] == "accepted" for r in records
    )
    assert any(
        r["action"] == "session.taint"
        and r["details"].get("reason") == "cross_org_read_receipt"
        for r in records
    )


def test_federated_read_rejects_tool_outside_grant(stubs):
    session = new_session(stubs["owner"], "T-C4")
    issue(stubs, "T-C4", tools=["get_carrier_quotes"])
    result = helper_read(stubs, session["session_id"], tool="get_vendor_quotes")
    assert result["status"] == "denied"
    assert "not allowed by the session grant" in result["reason"]


def test_grants_never_authorise_writes(stubs):
    session = new_session(stubs["owner"], "T-C5")
    issue(stubs, "T-C5")
    resp = stubs["helper"].post(
        "/v1/call",
        json={
            "session_id": session["session_id"],
            "tool": "place_order",
            "args": {"vendor_id": "VENDOR-EU"},
        },
        headers={"Authorization": f"Bearer {TOKEN_HELPER}"},
    )
    assert resp.status_code == 200
    result = resp.json()
    # the helper broker is a vendor broker: place_order is not in its toolset
    assert result["status"] == "denied"


def test_write_with_outstanding_grants_requires_approval(stubs):
    """Untainted + escalated rung, but a grant has no receipt yet: fail closed."""
    session = new_session(stubs["owner"], "T-C6")
    issue(stubs, "T-C6")
    # escalate the owner to out_of_loop for order-write
    resp = stubs["owner"].post(
        "/v1/grants/ag-owner/escalate",
        json={
            "action_class": "order-write",
            "to_rung": "out_of_loop",
            "maker": "alice",
            "checker": "bob",
            "evidence": ["test"],
        },
        headers={"X-Admin-Token": ADMIN_TOKEN},
    )
    assert resp.status_code == 201, resp.text
    resp = stubs["owner"].post(
        "/v1/call",
        json={
            "session_id": "T-C6",
            "session_token": session["session_token"],
            "tool": "place_order",
            "args": {"vendor_id": "VENDOR-EU"},
        },
        headers={"Authorization": f"Bearer {TOKEN_OWNER}"},
    )
    assert resp.status_code == 200, resp.text
    assert resp.json()["status"] == "require_approval"
    assert "outstanding" in resp.json()["reason"]


def test_tainted_write_requires_approval_after_receipts(stubs):
    session = new_session(stubs["owner"], "T-C7")
    issue(stubs, "T-C7")
    result = helper_read(stubs, session["session_id"])
    assert result["status"] == "ok"
    resp = stubs["owner"].post(
        "/v1/grants/ag-owner/escalate",
        json={
            "action_class": "order-write",
            "to_rung": "out_of_loop",
            "maker": "alice",
            "checker": "bob",
            "evidence": ["test"],
        },
        headers={"X-Admin-Token": ADMIN_TOKEN},
    )
    assert resp.status_code == 201
    resp = stubs["owner"].post(
        "/v1/call",
        json={
            "session_id": "T-C7",
            "session_token": session["session_token"],
            "tool": "place_order",
            "args": {"vendor_id": "VENDOR-EU"},
        },
        headers={"Authorization": f"Bearer {TOKEN_OWNER}"},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "require_approval"
    assert "tainted" in resp.json()["reason"]


# ---------------------------------------------------------------- org + transport gates


def test_control_endpoints_reject_non_airlock_callers(stubs):
    """Direct broker-to-broker control calls are impossible: only the own
    airlock's signed forward is accepted."""
    grant = {
        "grant_id": "G-rogue",
        "session_id": "S-rogue",
        "task_id": "T-rogue",
        "owner_org": OWNER_ORG,
        "owner_broker_id": "broker-a",
        "audience_org": HELPER_ORG,
        "audience_broker_id": "broker-b",
        "allowed_tools": ["get_vendor_quotes"],
        "issued_at": datetime.now(UTC).isoformat(),
        "expires_at": "2099-01-01T00:00:00Z",
        "signature": "rogue",
    }
    resp = stubs["helper"].post(
        "/v1/control/grant",
        json={"kind": "grant", "message": grant},
        headers={"X-Control-Token": CONTROL_TOKEN},
    )
    assert resp.status_code == 401
    assert "airlock" in resp.json()["detail"]

    # a foreign broker's signature (no airlock forward) is equally rejected
    signed = SessionGrant.model_validate(grant)
    sign_control(PRIV_ROGUE, signed)
    resp = stubs["helper"].post(
        "/v1/control/grant",
        json={"kind": "grant", "message": signed.model_dump()},
        headers={
            "X-Control-Token": CONTROL_TOKEN,
            "X-Airlock-Signature": "forged",
            "X-Airlock-Ts": datetime.now(UTC).isoformat(),
            "X-Airlock-Issuer": "airlock-b",
        },
    )
    assert resp.status_code == 401


def test_receive_grant_rejects_wrong_audience(stubs):
    grant = SessionGrant(
        grant_id="G-aud",
        session_id="S-aud",
        task_id="T-aud",
        owner_org=OWNER_ORG,
        owner_broker_id="broker-a",
        audience_org="some-other-org",
        audience_broker_id="broker-b",
        allowed_tools=["get_vendor_quotes"],
        issued_at=datetime.now(UTC).isoformat(),
        expires_at="2099-01-01T00:00:00Z",
    )
    sign_control(PRIV_OWNER_BROKER, grant)
    broker = stubs["helper"].app.state.broker
    with pytest.raises(Exception, match="audience"):
        broker.receive_control_grant(grant)


def test_receive_grant_rejects_unverified_issuer(stubs):
    grant = SessionGrant(
        grant_id="G-bad",
        session_id="S-bad",
        task_id="T-bad",
        owner_org=OWNER_ORG,
        owner_broker_id="broker-a",
        audience_org=HELPER_ORG,
        audience_broker_id="broker-b",
        allowed_tools=["get_vendor_quotes"],
        issued_at=datetime.now(UTC).isoformat(),
        expires_at="2099-01-01T00:00:00Z",
    )
    sign_control(PRIV_ROGUE, grant)  # not the registered broker-a key
    broker = stubs["helper"].app.state.broker
    with pytest.raises(Exception, match="unverified session grant"):
        broker.receive_control_grant(grant)


def test_receive_receipt_rejects_unknown_session(stubs):
    receipt = ReadReceipt(
        receipt_id="R-unk",
        grant_id="G-unk",
        session_id="S-unknown",
        task_id="T-unk",
        owner_org=OWNER_ORG,
        owner_broker_id="broker-a",
        caller_org=HELPER_ORG,
        caller_broker_id="broker-b",
        data_org=HELPER_ORG,
        tool="get_vendor_quotes",
        result_hash="0" * 64,
        issued_at=datetime.now(UTC).isoformat(),
    )
    sign_control(PRIV_HELPER_BROKER, receipt)
    broker = stubs["owner"].app.state.broker
    with pytest.raises(Exception, match="unknown task session"):
        broker.receive_control_receipt(receipt)
