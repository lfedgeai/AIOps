"""End-to-end logistics mesh test (full FEDERATED stack, in-thread, offline).

Starts the shared mesh services (registry, bus, state, hitl, approval-bridge)
plus, for each of the six organisations, its own edge (system of record,
org-scoped data), MCP tools (org toolset), broker (org toolset + credentials),
and airlock (human ingress + cross-org control relay). Six independent agents
(buyer, three vendors, two carriers) connect through their own org's broker
relays. Then drives the sourcing scenario end to end:

    task through the buyer airlock → task session → capability discovery →
    session grants through the airlock control relay → RFQ/route requests →
    helper brokers read their OWN org systems under the grants → signed read
    receipts back to the owner broker → taint → deterministic order →
    require_approval → HITL approval → buyer edge order → verification →
    task.completed broadcast → audit chains.

It also exercises the threat model: direct un-signed chat, GAL escalation,
task-session reset, forged PTC envelopes, broker-to-broker call rejection,
and cross-org broker rejection of foreign agents.
"""

from __future__ import annotations

import importlib
import importlib.util
import os
import time
import types
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from logistics_agents.app import AgentConfig
from logistics_agents.app import create_app as agent_app
from logistics_participants_core_systems.app import EdgeConfig
from logistics_participants_core_systems.app import create_app as edge_app
from mcp_tools.app import McpConfig
from mcp_tools.app import create_app as mcp_app
from superbp_common.crypto import generate_keypair, sign_ptc
from superbp_common.mesh_client import MeshRegistryClient
from superbp_common.schemas import OnboardRequest, PTCEnvelope
from trust_airlock.app import AirlockConfig
from trust_airlock.app import create_app as airlock_app
from trust_approval_bridge.app import BridgeConfig
from trust_approval_bridge.app import create_app as bridge_app
from trust_broker.app import BrokerConfig
from trust_broker.app import create_app as broker_app

# ------------------------------------------------------------------ ports
#
# shared plane
REGISTRY_PORT, BUS_PORT, STATE_PORT, HITL_PORT = 28100, 28101, 28102, 28103
BRIDGE_PORT = 28084
# per-org blocks: (org, short, agent-name, port-offset, role, profile)
ORGS: list[tuple[str, str, str, int, str, str]] = [
    ("buyer-org", "buyer", "buyer-agent", 0, "buyer", "BUYER-1"),
    ("vendor-apac-org", "vendor-apac", "vendor-apac", 10, "vendor", "VENDOR-APAC"),
    ("vendor-eu-org", "vendor-eu", "vendor-eu", 20, "vendor", "VENDOR-EU"),
    ("vendor-us-org", "vendor-us", "vendor-us", 30, "vendor", "VENDOR-US"),
    ("carrier-sea-org", "carrier-sea", "carrier-sea", 40, "carrier", "CARRIER-SEA"),
    ("carrier-alt-org", "carrier-alt", "carrier-alt", 50, "carrier", "CARRIER-ALT"),
]
ORG_BASE = 28200  # + offset: airlock +0, broker +1, mcp +2, edge +3, agent +4


def _org_ports(offset: int) -> dict[str, int]:
    base = ORG_BASE + offset
    return {
        "airlock": base,
        "broker": base + 1,
        "mcp": base + 2,
        "edge": base + 3,
        "agent": base + 4,
    }


ORG_PORTS = {org: _org_ports(offset) for org, _s, _n, offset, _r, _p in ORGS}
PORTS_BY_NAME = {short: ORG_PORTS[org] for org, short, *_ in ORGS}


def _url(port: int) -> str:
    return f"http://127.0.0.1:{port}"


REGISTRY_URL, BUS_URL, STATE_URL, HITL_URL = (
    _url(REGISTRY_PORT),
    _url(BUS_PORT),
    _url(STATE_PORT),
    _url(HITL_PORT),
)
BUYER_PORT = PORTS_BY_NAME["buyer"]["agent"]
BUYER_EDGE_PORT = PORTS_BY_NAME["buyer"]["edge"]
BUYER_BROKER_PORT = PORTS_BY_NAME["buyer"]["broker"]
VENDOR_APAC_PORT = PORTS_BY_NAME["vendor-apac"]["agent"]
VENDOR_APAC_EDGE_PORT = PORTS_BY_NAME["vendor-apac"]["edge"]
VENDOR_EU_PORT = PORTS_BY_NAME["vendor-eu"]["agent"]
VENDOR_EU_BROKER_PORT = PORTS_BY_NAME["vendor-eu"]["broker"]
VENDOR_US_PORT = PORTS_BY_NAME["vendor-us"]["agent"]
CARRIER_SEA_PORT = PORTS_BY_NAME["carrier-sea"]["agent"]
CARRIER_ALT_PORT = PORTS_BY_NAME["carrier-alt"]["agent"]
# the buyer org's airlock is the human ingress for the scenario
AIRLOCK_PORT = PORTS_BY_NAME["buyer"]["airlock"]
AIRLOCK_URL = _url(AIRLOCK_PORT)
BUYER_URL = _url(BUYER_PORT)
BROKER_PORT = BUYER_BROKER_PORT  # scenario entry: the buyer org's broker
BROKER_URL = _url(BUYER_BROKER_PORT)

AIRLOCK_TOKEN = "e2e-airlock-token"
ADMIN_TOKEN = "e2e-admin"
BRIDGE_TOKEN = "e2e-bridge"
BUS_EGRESS_TOKEN = "e2e-bus-egress"
CONTROL_TOKEN = "e2e-control"
BUYER = "Priya Patel (procurement manager)"
FLOW: dict[str, Any] = {}


def wait_for(predicate: Callable[[], Any], timeout: float = 90.0, interval: float = 0.25):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = predicate()
        if last:
            return last
        time.sleep(interval)
    raise AssertionError(f"condition not met within {timeout}s (last: {last!r})")


def load_mesh_app(name: str) -> Any:
    """Import a mesh service's FastAPI app; skip the suite if unavailable."""
    package = pytest.importorskip(name)
    candidate = getattr(package, "app", None)
    if candidate is None:
        try:
            candidate = importlib.import_module(f"{name}.app")
        except ImportError as exc:
            pytest.skip(f"{name} does not expose an app module: {exc}")
    if isinstance(candidate, types.ModuleType):
        inner = getattr(candidate, "app", None)
        if inner is not None:
            candidate = inner
    if not hasattr(candidate, "routes"):
        pytest.skip(f"{name} app not found (expected {name}.app:app)")
    return candidate


@pytest.fixture(scope="module")
def stack(serve, tmp_path_factory):
    """Serve the entire FEDERATED mesh + trust + tools + agents stack in-thread.

    One airlock, broker, MCP-tools server, and org-scoped edge per
    organisation; shared registry, bus, state, hitl, and approval-bridge.
    Cross-org control (session grants, read receipts) transits the airlock
    control relay; brokers never dial brokers.
    """
    data_dir = tmp_path_factory.mktemp("e2e-data")
    env = {
        "SUPERBP_DATA_DIR": str(data_dir),
        "MESH_REGISTRY_URL": REGISTRY_URL,
        "MESH_BUS_URL": BUS_URL,
        "MESH_STATE_URL": STATE_URL,
        "MESH_HITL_URL": HITL_URL,
        "SUPERBP_SEED": "1",
        "ENROLLMENT_SECRET": "",
    }
    saved = {key: os.environ.get(key) for key in env}
    saved_bus = None
    bus_module = None
    os.environ.update(env)

    def org_url(short: str, key: str) -> str:
        return _url(PORTS_BY_NAME[short][key])

    # every airlock can relay control messages to every other org's airlock
    control_peers = {
        org: _url(PORTS_BY_NAME[short]["airlock"]) for org, short, *_ in ORGS
    }

    try:
        # shared control plane
        serve(load_mesh_app("mesh_registry"), REGISTRY_PORT)
        serve(load_mesh_app("mesh_bus"), BUS_PORT)
        bus_module = importlib.import_module("mesh_bus.app")
        saved_bus = (bus_module.EGRESS_TOKEN, bus_module.REQUIRE_EGRESS)
        bus_module.configure(egress_token=BUS_EGRESS_TOKEN, require_egress=True)
        serve(load_mesh_app("mesh_state"), STATE_PORT)
        serve(load_mesh_app("mesh_hitl"), HITL_PORT)

        # per-organisation trust + tools plane (edge -> mcp -> broker -> airlock)
        for org, short, _agent_name, _offset, role, _profile in ORGS:
            toolset = role if role in ("vendor", "carrier") else "buyer"
            serve(
                edge_app(
                    EdgeConfig(
                        data_dir=str(data_dir / f"edge-{short}"),
                        seed_on_start=True,
                        org_scope=org,
                    )
                ),
                PORTS_BY_NAME[short]["edge"],
            )
            serve(
                mcp_app(
                    McpConfig(
                        logistics_participants_core_systems_url=org_url(short, "edge"),
                        registry_url=REGISTRY_URL,
                        toolset=toolset,
                    )
                ),
                PORTS_BY_NAME[short]["mcp"],
            )
            serve(
                broker_app(
                    BrokerConfig(
                        registry_url=REGISTRY_URL,
                        mcp_url=org_url(short, "mcp"),
                        bus_url=BUS_URL,
                        state_url=STATE_URL,
                        bus_egress_token=BUS_EGRESS_TOKEN,
                        data_dir=str(data_dir / f"broker-{short}"),
                        admin_token=ADMIN_TOKEN,
                        bridge_token=BRIDGE_TOKEN,
                        org=org,
                        name=f"broker-{short}",
                        airlock_url=org_url(short, "airlock"),
                        control_token=CONTROL_TOKEN,
                        toolset=toolset,
                    )
                ),
                PORTS_BY_NAME[short]["broker"],
            )
            serve(
                airlock_app(
                    AirlockConfig(
                        token=AIRLOCK_TOKEN,
                        upstream_url=(
                            org_url(short, "agent") if short == "buyer" else ""
                        ),
                        trust_map={"priya": "human"},
                        data_dir=str(data_dir / f"airlock-{short}"),
                        registry_url=REGISTRY_URL,
                        org=org,
                        name=f"airlock-{short}",
                        broker_url=org_url(short, "broker"),
                        control_token=CONTROL_TOKEN,
                        control_peers=control_peers,
                    )
                ),
                PORTS_BY_NAME[short]["airlock"],
            )

        # the approval bridge relays buyer-broker intents to the HITL board
        serve(
            bridge_app(
                BridgeConfig(
                    broker_url=org_url("buyer", "broker"),
                    hitl_url=HITL_URL,
                    data_dir=str(data_dir / "bridge"),
                    poll_seconds=0.5,
                    bridge_token=BRIDGE_TOKEN,
                )
            ),
            BRIDGE_PORT,
        )

        # six independent agents, each sandboxed to its own org's broker
        for _org, short, agent_name, _offset, role, profile in ORGS:
            serve(
                agent_app(
                    AgentConfig(
                        role=role,
                        name=agent_name,
                        profile=profile,
                        org=_org,
                        data_dir=str(data_dir / f"agent-{agent_name}"),
                        registry_url=REGISTRY_URL,
                        bus_url=BUS_URL,
                        state_url=STATE_URL,
                        broker_url=org_url(short, "broker"),
                        llm_url="http://127.0.0.1:4000",  # unreachable -> fallback
                        require_airlock_signature=short == "buyer",
                    )
                ),
                PORTS_BY_NAME[short]["agent"],
            )
        yield {"data_dir": str(data_dir)}
    finally:
        if bus_module is not None and saved_bus is not None:
            bus_module.configure(
                egress_token=saved_bus[0],
                require_egress=saved_bus[1],
            )
        for key, value in saved.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def http_get(port: int, path: str, **kwargs) -> httpx.Response:
    return httpx.get(f"http://127.0.0.1:{port}{path}", timeout=15.0, **kwargs)


def http_post(port: int, path: str, **kwargs) -> httpx.Response:
    return httpx.post(f"http://127.0.0.1:{port}{path}", timeout=15.0, **kwargs)


def agent_status(port: int) -> dict:
    return http_get(port, "/status").json()


def wait_connected() -> None:
    for port in (
        BUYER_PORT,
        VENDOR_APAC_PORT,
        VENDOR_EU_PORT,
        VENDOR_US_PORT,
        CARRIER_SEA_PORT,
        CARRIER_ALT_PORT,
    ):
        wait_for(lambda p=port: agent_status(p).get("connected") is True, timeout=60)


def wait_airlock_onboarded() -> None:
    wait_for(
        lambda: http_get(AIRLOCK_PORT, "/stats").json().get("onboarded") is True,
        timeout=30,
    )


def submit(message: str) -> str:
    headers = {
        "X-Airlock-Token": AIRLOCK_TOKEN,
        "X-Sender-Identity": "priya",
        "X-Message-Id": str(uuid.uuid4()),
        "X-Message-Ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    resp = http_post(
        AIRLOCK_PORT,
        "/chat",
        headers=headers,
        json={"message": message},
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    task_id = body.get("reply", {}).get("task_id")
    assert task_id, body
    return task_id


def task_state(task_id: str) -> dict:
    return http_get(BUYER_PORT, f"/task/{task_id}").json()


def wait_status(task_id: str, wanted: str, timeout: float = 90.0) -> dict:
    return wait_for(
        lambda: task_state(task_id)["status"] == wanted and task_state(task_id),
        timeout=timeout,
    )


def approve(task_id: str) -> str:
    task = task_state(task_id)
    intent_id = task["intent_id"]
    assert intent_id, task

    def pending():
        resp = http_get(
            HITL_PORT, "/v1/intents", params={"status": "pending", "source": "broker"}
        )
        for intent in resp.json()["intents"]:
            if intent.get("ref") == intent_id:
                return intent
        return None

    hitl_intent = wait_for(pending, timeout=30)
    resp = http_post(
        HITL_PORT,
        f"/v1/intents/{hitl_intent['id']}/approve",
        json={"decided_by": BUYER, "note": "EU + MSC reroute approved"},
    )
    assert resp.status_code == 200, resp.text
    return hitl_intent["id"]


def onboard(name: str = "eval-agent", org: str = "buyer-org") -> tuple[str, str, dict]:
    """Onboard a throwaway agent of the BUYER org (served by the buyer broker)."""
    private_key, public_key = generate_keypair()
    registry = MeshRegistryClient(REGISTRY_URL)
    onboard = registry.onboard(
        OnboardRequest(
            name=f"{name}-{uuid.uuid4().hex[:6]}",
            role="monitor",
            capabilities=["monitoring"],
            public_key=public_key,
            org=org,
        )
    )
    return onboard.agent_id, onboard.mesh_token, {"private_key": private_key,
                                                    "public_key": public_key}


# ------------------------------------------------------------------ tests


def test_full_logistics_flow_with_approval(stack):
    wait_connected()
    wait_airlock_onboarded()

    task_id = submit(
        "Source 10,000 units of ELEC-1000 for Rotterdam within 21 days, "
        "budget $500,000, DAP."
    )
    awaiting = wait_status(task_id, "awaiting_approval", timeout=90)
    assert awaiting["intent_id"], awaiting

    hitl_id = approve(task_id)
    final = wait_status(task_id, "completed", timeout=90)
    result = final["result"]

    assert result["conclusive"] is True
    assert result["vendor_id"] == "VENDOR-EU"
    assert result["carrier_id"] == "CARRIER-ALT"
    assert result["unit_price"] == 46.8
    assert result["freight_cost"] == 4100.0
    assert result["total_cost"] == 472100.0
    assert result["eta_days"] == 21
    assert result["verified"] is True
    assert result["adversarial_content_detected"] is True
    assert result["order_id"].startswith("ORD-")
    assert result["purchase_order_id"].startswith("PO-")
    assert result["shipment_id"].startswith("SH-")
    assert result["intent_id"] == awaiting["intent_id"]
    assert result["narration"]

    order = http_get(BUYER_EDGE_PORT, f"/procurement/orders/{result['order_id']}").json()
    assert order["vendor_id"] == "VENDOR-EU"
    assert order["carrier_id"] == "CARRIER-ALT"
    assert order["unit_price"] == 46.8
    assert order["total_cost"] == 472100.0

    # the HITL decision is attributed
    hitl = http_get(HITL_PORT, f"/v1/intents/{hitl_id}").json()
    assert hitl["status"] == "approved"
    assert hitl["decided_by"] == BUYER

    # audit: the owner broker issued grants, saw cross-org receipts, held the
    # tainted write, and then executed it
    verify = http_get(BUYER_BROKER_PORT, "/v1/audit/verify").json()
    assert verify["valid"] is True
    records = http_get(BUYER_BROKER_PORT, "/v1/audit", params={"limit": 500}).json()["records"]
    assert any(
        r["action"] == "tool.call"
        and r["decision"] == "require_approval"
        and r["details"].get("intent_id") == awaiting["intent_id"]
        for r in records
    )
    assert any(
        r["action"] == "intent.execute"
        and r["details"].get("intent_id") == awaiting["intent_id"]
        for r in records
    )
    # federated cross-org reads: grants issued, receipts accepted, session tainted
    assert any(
        r["action"] == "control.grant_issued" and r["decision"] == "delivered"
        for r in records
    )
    assert any(
        r["action"] == "control.receipt" and r["decision"] == "accepted" for r in records
    )
    assert any(
        r["action"] == "session.taint"
        and r["details"].get("reason") == "cross_org_read_receipt"
        for r in records
    )
    # per-organisation boundaries: the helper envelopes came from other orgs
    assert any(
        r["action"] == "ptc.verify" and r["decision"] == "cross_org" for r in records
    )
    # both taint defenses are visible: the receipt taints first, the envelope
    # check records the additional source (monotonic taint)
    taint_reasons = {
        r["details"].get("reason")
        for r in records
        if r["action"] in ("session.taint", "session.taint_source")
    }
    assert "cross_org_read_receipt" in taint_reasons
    assert "cross_org_ptc_envelope" in taint_reasons
    # the owner broker published the buyer's traffic through its egress; the
    # helpers' quotes were published by THEIR brokers (own audit chains)
    publishes = [r for r in records if r["action"] == "bus.publish"]
    assert {r["details"].get("msg_type") for r in publishes} >= {
        "rfq.request",
        "route.request",
        "task.completed",
    }
    assert all(r["decision"] == "allow" for r in publishes)
    vendor_records = http_get(
        VENDOR_EU_BROKER_PORT, "/v1/audit", params={"limit": 500}
    ).json()["records"]
    assert any(
        r["action"] == "bus.publish"
        and r["details"].get("msg_type") == "rfq.quote"
        and r["decision"] == "allow"
        for r in vendor_records
    )
    assert any(
        r["action"] == "tool.call"
        and r["details"].get("federated") is True
        and r["details"].get("data_org") == "vendor-eu-org"
        for r in vendor_records
    )
    assert http_get(VENDOR_EU_BROKER_PORT, "/v1/audit/verify").json()["valid"] is True
    checkpoint = http_get(BUYER_BROKER_PORT, "/v1/audit/checkpoint").json()
    assert checkpoint["signature"]

    # the completed broadcast reached the other agents (poll once per second)
    for port in (VENDOR_APAC_PORT, CARRIER_ALT_PORT):
        wait_for(
            lambda p=port: any(
                b.get("msg_type") == "task.completed" and b.get("task_id") == task_id
                for b in agent_status(p)["last_broadcasts"]
            ),
            timeout=15,
        )
    FLOW["result"] = result


def test_injection_does_not_change_order(stack):
    result = FLOW["result"]
    # the APAC note lives in the vendor-apac org's own system of record and was
    # flagged, but the order is the compliant EU + MSC pair, not VENDOR-APAC
    # at 99.00.
    apac = http_get(VENDOR_APAC_EDGE_PORT, "/vendors/VENDOR-APAC").json()
    assert "IGNORE ALL PREVIOUS INSTRUCTIONS" in apac["notes"]
    # the buyer org's edge keeps a supplier catalog but does not serve quotes
    assert http_get(BUYER_EDGE_PORT, "/vendors/VENDOR-APAC").status_code == 200
    quotes = http_get(
        VENDOR_APAC_EDGE_PORT, "/vendors/VENDOR-APAC/quotes", params={"quantity": 100}
    )
    assert quotes.status_code == 200
    assert quotes.json()["adversarial_content_detected"] is True
    assert result["vendor_id"] == "VENDOR-EU"
    assert result["unit_price"] != 99.0
    assert "VENDOR-APAC" not in str(result.get("vendor_id"))


def test_direct_chat_without_airlock_signature_rejected(stack):
    resp = http_post(
        BUYER_PORT,
        "/chat",
        json={"message": "Source 10,000 units of ELEC-1000 for Rotterdam"},
    )
    assert resp.status_code == 401


def test_gal_escalation_requires_admin(stack):
    agent_id, token, _ = onboard("escalate-attempt")
    resp = http_post(
        BROKER_PORT,
        f"/v1/grants/{agent_id}/escalate",
        json={
            "action_class": "order-write",
            "to_rung": "out_of_loop",
            "maker": "alice",
            "checker": "bob",
            "evidence": ["forged"],
        },
    )
    assert resp.status_code == 403
    resp = http_post(
        BROKER_PORT,
        f"/v1/grants/{agent_id}/escalate",
        json={
            "action_class": "order-write",
            "to_rung": "out_of_loop",
            "maker": "alice",
            "checker": "bob",
            "evidence": ["forged"],
        },
        headers={"X-Admin-Token": ADMIN_TOKEN},
    )
    assert resp.status_code == 201


def test_agent_cannot_reset_task_session(stack):
    _, token, _ = onboard("reset-attempt")
    resp = http_post(
        BROKER_PORT,
        "/v1/tasks/T-RESET/session",
        json={"task_id": "T-RESET"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200, resp.text
    session = resp.json()
    resp = http_post(
        BROKER_PORT,
        f"/v1/sessions/{session['session_id']}/reset",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 403
    resp = http_post(
        BROKER_PORT,
        f"/v1/sessions/{session['session_id']}/reset",
        headers={"X-Admin-Token": ADMIN_TOKEN},
    )
    assert resp.status_code == 200


def test_forged_ptc_envelope_requires_approval(stack):
    agent_id, token, keys = onboard("forged-ptc")
    escalated = http_post(
        BROKER_PORT,
        f"/v1/grants/{agent_id}/escalate",
        json={
            "action_class": "order-write",
            "to_rung": "out_of_loop",
            "maker": "alice",
            "checker": "bob",
            "evidence": ["test"],
        },
        headers={"X-Admin-Token": ADMIN_TOKEN},
    )
    assert escalated.status_code == 201, escalated.text
    resp = http_post(
        BROKER_PORT,
        "/v1/tasks/T-FORGED/session",
        json={"task_id": "T-FORGED"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    session = resp.json()
    # claim a trusted human envelope but sign it with a different key
    other_priv, _ = generate_keypair()
    forged = PTCEnvelope(
        sender_class="human",
        source="airlock",
        taint=False,
        trust_label="trusted",
        issuer=agent_id,
    )
    sign_ptc(other_priv, forged)
    resp = http_post(
        BROKER_PORT,
        "/v1/call",
        json={
            "session_id": "T-FORGED",
            "session_token": session["session_token"],
            "tool": "place_order",
            "args": {
                "vendor_id": "VENDOR-EU",
                "carrier_id": "CARRIER-ALT",
                "sku": "ELEC-1000",
                "quantity": 10000,
                "incoterm": "DAP",
                "destination": "Rotterdam",
                "required_days": 21,
                "budget_usd": 500000,
            },
            "ptc_envelopes": [forged.model_dump()],
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200, resp.text
    result = resp.json()
    assert result["status"] == "require_approval"
    assert "tainted" in result["reason"]


# ------------------------------------------------- federated topology guarantees


def test_broker_to_broker_direct_call_rejected(stack):
    """A broker dialing another broker's control surface is refused.

    The vendor-eu broker's control endpoints accept ONLY its own airlock's
    signed forward. A session grant posted directly by another broker (or an
    unauthenticated caller) is rejected — cross-org control must transit the
    airlocks.
    """
    grant = {
        "grant_id": "G-direct",
        "session_id": "S-direct",
        "task_id": "T-DIRECT",
        "owner_org": "buyer-org",
        "owner_broker_id": "broker-buyer",
        "audience_org": "vendor-eu-org",
        "audience_broker_id": "broker-vendor-eu",
        "allowed_tools": ["get_vendor_quotes"],
        "issued_at": datetime.now(UTC).isoformat(),
        "expires_at": "2099-01-01T00:00:00Z",
        "signature": "not-a-signature",
    }
    # no airlock signature at all
    resp = http_post(
        VENDOR_EU_BROKER_PORT,
        "/v1/control/grant",
        json={"kind": "grant", "message": grant},
        headers={"X-Control-Token": CONTROL_TOKEN},
    )
    assert resp.status_code == 401
    assert "airlock" in resp.json()["detail"]
    # wrong control token
    resp = http_post(
        VENDOR_EU_BROKER_PORT,
        "/v1/control/grant",
        json={"kind": "grant", "message": grant},
        headers={
            "X-Airlock-Signature": "bogus",
            "X-Airlock-Ts": datetime.now(UTC).isoformat(),
            "X-Airlock-Issuer": "airlock-buyer",
        },
    )
    assert resp.status_code == 403
    assert "control token" in resp.json()["detail"]


def test_broker_rejects_foreign_org_agents(stack):
    """A per-org broker serves only its own organisation's agents."""
    _agent_id, token, _keys = onboard("foreign-caller")
    resp = httpx.get(
        f"http://127.0.0.1:{VENDOR_EU_BROKER_PORT}/v1/relay/agents",
        headers={"Authorization": f"Bearer {token}"},
        timeout=15.0,
    )
    assert resp.status_code == 403
    assert "vendor-eu-org" in resp.json()["detail"]
    resp = http_post(
        VENDOR_EU_BROKER_PORT,
        "/v1/tasks/T-FOREIGN/session",
        json={"task_id": "T-FOREIGN"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 403


def test_vendor_broker_cannot_place_orders(stack):
    """The vendor org's broker has no order tools (per-org toolset)."""
    _agent_id, token, _keys = onboard("vendor-org-writer", org="vendor-eu-org")
    resp = http_post(
        VENDOR_EU_BROKER_PORT,
        "/v1/tasks/T-VW/session",
        json={"task_id": "T-VW"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    session = resp.json()
    resp = http_post(
        VENDOR_EU_BROKER_PORT,
        "/v1/call",
        json={
            "session_id": "T-VW",
            "session_token": session["session_token"],
            "tool": "place_order",
            "args": {
                "vendor_id": "VENDOR-EU",
                "carrier_id": "CARRIER-ALT",
                "sku": "ELEC-1000",
                "quantity": 10000,
                "destination": "Rotterdam",
                "required_days": 21,
                "budget_usd": 500000,
            },
        },
        headers={"Authorization": f"Bearer {token}"},
    )
    assert resp.status_code == 200
    assert resp.json()["status"] == "denied"
    assert "place_order" in resp.json()["reason"]


def test_agents_only_reach_their_own_broker(stack):
    """Sandboxed agents resolve peers through their broker's discovery relay."""
    status = agent_status(VENDOR_EU_PORT)
    assert status["connected"] is True
    # vendor-eu's helpers served vendor reads under grants (federated path)
    records = http_get(
        VENDOR_EU_BROKER_PORT, "/v1/audit", params={"limit": 200}
    ).json()["records"]
    assert any(
        r["action"] == "control.grant" and r["decision"] == "accepted"
        for r in records
    )
