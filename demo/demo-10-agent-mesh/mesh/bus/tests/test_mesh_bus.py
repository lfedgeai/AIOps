"""Offline tests for mesh-bus (TestClient + a fake registry gateway).

The gateway methods are monkeypatched with in-process fakes so the bus logic is
exercised without sockets; real-HTTP behavior is covered by
mesh/tests/test_mesh_integration.py.
"""

from __future__ import annotations

import inspect

import mesh_bus.app as bus_app
import pytest
from fastapi.testclient import TestClient
from mesh_bus.state import BusState, LRUSet
from superbp_common.crypto import generate_keypair, sign_message
from superbp_common.schemas import AgentRecord, AgentStatus, MeshMessage

PRIV_A, PUB_A = generate_keypair()
PRIV_B, PUB_B = generate_keypair()
PRIV_D, PUB_D = generate_keypair()
PRIV_C, PUB_C = generate_keypair()  # retired agent
PRIV_BROKER, PUB_BROKER = generate_keypair()


def _record(
    agent_id: str, name: str, role: str, public_key: str, status: AgentStatus
) -> AgentRecord:
    return AgentRecord(
        agent_id=agent_id,
        name=name,
        role=role,
        public_key=public_key,
        status=status,
    )


AGENTS: dict[str, AgentRecord] = {
    "agent-a": _record("agent-a", "diag", "owner", PUB_A, AgentStatus.active),
    "agent-b": _record("agent-b", "tel", "helper", PUB_B, AgentStatus.active),
    "agent-d": _record("agent-d", "observer", "helper", PUB_D, AgentStatus.active),
    "agent-c": _record("agent-c", "retired-one", "helper", PUB_C, AgentStatus.retired),
    "broker-one": _record("broker-one", "broker-one", "broker", PUB_BROKER, AgentStatus.active),
    "broker-old": _record("broker-old", "broker-old", "broker", PUB_C, AgentStatus.retired),
}

TOKENS = {"tok-a": "agent-a", "tok-b": "agent-b", "tok-d": "agent-d", "tok-c": "agent-c"}


def _fake_broker_public_key(broker_agent_id: str) -> str | None:
    """Registry authority: only ACTIVE broker-role records may sign egress."""
    record = AGENTS.get(broker_agent_id)
    if record is None or record.status != AgentStatus.active or record.role != "broker":
        return None
    return record.public_key


def _fake_verify(token: str) -> dict:
    if token not in TOKENS:
        return {"valid": False}
    record = AGENTS[TOKENS[token]]
    return {
        "valid": record.status == AgentStatus.active,
        "agent_id": record.agent_id,
        "name": record.name,
        "status": record.status.value,
    }


@pytest.fixture()
def bus(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(bus_app, "STATE", BusState())
    monkeypatch.setattr(bus_app.GATEWAY, "verify_token", _fake_verify)
    monkeypatch.setattr(bus_app.GATEWAY, "get_agent", lambda agent_id: AGENTS.get(agent_id))
    monkeypatch.setattr(
        bus_app.GATEWAY,
        "list_active_agents",
        lambda: [a for a in AGENTS.values() if a.status == AgentStatus.active],
    )
    monkeypatch.setattr(
        bus_app.GATEWAY, "broker_public_key", _fake_broker_public_key
    )
    return TestClient(bus_app.app)


def _signed(priv: str, **fields) -> MeshMessage:
    defaults: dict = {
        "from_agent": "agent-a",
        "to_agent": "agent-b",
        "topic": "mesh.notice",
        "msg_type": "mesh.notice",
        "payload": {"hello": "world"},
    }
    defaults.update(fields)
    msg = MeshMessage(**defaults)
    sign_message(priv, msg)
    return msg


def _send(client: TestClient, msg: MeshMessage, token: str = "tok-a"):
    return client.post(
        "/v1/send", json=msg.model_dump(), headers={"Authorization": f"Bearer {token}"}
    )


def _send_egress(
    client: TestClient, msg: MeshMessage, token: str | None = None, broker: str = "broker-one"
):
    return client.post(
        "/v1/send",
        json=msg.model_dump(),
        headers={
            "X-Bus-Egress-Token": token or bus_app.EGRESS_TOKEN,
            "X-Egress-Broker": broker,
        },
    )


def _inbox(client: TestClient, agent_id: str, token: str, peek: bool = False):
    params = {"peek": "1"} if peek else {}
    return client.get(
        f"/v1/inbox/{agent_id}", params=params, headers={"Authorization": f"Bearer {token}"}
    )


# --------------------------------------------------------------------- delivery


def test_signed_plaintext_delivered_and_consumed(bus: TestClient) -> None:
    msg = _signed(PRIV_A)
    resp = _send(bus, msg)
    assert resp.status_code == 202
    assert resp.json() == {"status": "delivered"}

    resp = _inbox(bus, "agent-b", "tok-b")
    assert resp.status_code == 200
    messages = resp.json()["messages"]
    assert len(messages) == 1
    assert messages[0]["id"] == msg.id
    assert messages[0]["payload"] == {"hello": "world"}
    # consumed on read
    assert _inbox(bus, "agent-b", "tok-b").json()["messages"] == []


def test_inbox_peek_keeps_messages(bus: TestClient) -> None:
    _send(bus, _signed(PRIV_A))
    assert len(_inbox(bus, "agent-b", "tok-b", peek=True).json()["messages"]) == 1
    assert len(_inbox(bus, "agent-b", "tok-b", peek=True).json()["messages"]) == 1
    assert len(_inbox(bus, "agent-b", "tok-b").json()["messages"]) == 1
    assert _inbox(bus, "agent-b", "tok-b").json()["messages"] == []


def test_inbox_order_preserved(bus: TestClient) -> None:
    for i in range(3):
        _send(bus, _signed(PRIV_A, payload={"i": i}))
    messages = _inbox(bus, "agent-b", "tok-b").json()["messages"]
    assert [m["payload"]["i"] for m in messages] == [0, 1, 2]


def test_sealed_message_delivered_without_decoding(bus: TestClient) -> None:
    # The bus must relay opaque ciphertext it cannot decrypt.
    msg = _signed(PRIV_A, payload=None, sealed="aGVsbG8gc2VhbGVk", epoch=0)
    resp = _send(bus, msg)
    assert resp.json() == {"status": "delivered"}
    received = _inbox(bus, "agent-b", "tok-b").json()["messages"]
    assert received[0]["sealed"] == "aGVsbG8gc2VhbGVk"
    assert received[0]["payload"] is None


# --------------------------------------------------------------------- auth


def test_missing_or_invalid_bearer_rejected(bus: TestClient) -> None:
    msg = _signed(PRIV_A)
    assert bus.post("/v1/send", json=msg.model_dump()).status_code == 401
    resp = bus.post(
        "/v1/send", json=msg.model_dump(), headers={"Authorization": "Bearer garbage"}
    )
    assert resp.status_code == 401
    # retired agent's token is invalid
    assert _send(bus, _signed(PRIV_C, from_agent="agent-c"), token="tok-c").status_code == 401


def test_inbox_requires_that_agents_token(bus: TestClient) -> None:
    _send(bus, _signed(PRIV_A))
    assert _inbox(bus, "agent-b", "tok-a").status_code == 403  # a reading b's inbox
    assert _inbox(bus, "agent-b", "garbage").status_code == 401
    assert _inbox(bus, "agent-unknown", "tok-a").status_code == 403


def test_from_agent_must_match_token(bus: TestClient) -> None:
    msg = _signed(PRIV_B, from_agent="agent-b")  # signed by b...
    resp = _send(bus, msg, token="tok-a")  # ...but sent with a's token
    assert resp.status_code == 403


# --------------------------------------------------------------------- signatures


def test_bad_signature_rejected_and_counted(bus: TestClient) -> None:
    msg = _signed(PRIV_B, from_agent="agent-a")  # signed with the wrong key
    resp = _send(bus, msg)
    assert resp.status_code == 401
    unsigned = MeshMessage(
        from_agent="agent-a", to_agent="agent-b", msg_type="task.request", payload={"x": 1}
    )
    assert _send(bus, unsigned).status_code == 401
    stats = bus.get("/v1/stats").json()
    assert stats["invalid_signature"] == 2


def test_tampered_message_rejected(bus: TestClient) -> None:
    msg = _signed(PRIV_A)
    msg.payload = {"hello": "tampered"}
    assert _send(bus, msg).status_code == 401


def test_unknown_and_retired_recipient_404(bus: TestClient) -> None:
    assert _send(bus, _signed(PRIV_A, to_agent="agent-unknown")).status_code == 404
    assert _send(bus, _signed(PRIV_A, to_agent="agent-c")).status_code == 404


def test_retired_sender_403(bus: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    # Simulates a token still cached as valid (30 s cache) while the sender's
    # record already shows retired — the fresh record check must reject with 403.
    monkeypatch.setattr(
        bus_app.GATEWAY,
        "verify_token",
        lambda token: {
            "valid": True,
            "agent_id": "agent-c",
            "name": "retired-one",
            "status": "retired",
        },
    )
    msg = _signed(PRIV_C, from_agent="agent-c")
    resp = _send(bus, msg, token="tok-c")
    assert resp.status_code == 403


# --------------------------------------------------------------------- broadcast


def test_broadcast_rules_and_fanout(bus: TestClient) -> None:
    # allowed: mesh announcement
    msg = _signed(
        PRIV_A, to_agent="*", topic="mesh.notice", msg_type="mesh.announcement",
        payload={"n": 1},
    )
    assert _send(bus, msg).json() == {"status": "delivered"}
    # fan-out: every active agent except the sender (c is retired)
    assert len(_inbox(bus, "agent-b", "tok-b").json()["messages"]) == 1
    assert len(_inbox(bus, "agent-d", "tok-d").json()["messages"]) == 1
    assert _inbox(bus, "agent-a", "tok-a").json()["messages"] == []

    # allowed: task.completed (sealed)
    msg = _signed(
        PRIV_A, to_agent="*", topic="tasks", msg_type="task.completed",
        payload=None, sealed="dGFzaw==",
    )
    assert _send(bus, msg).status_code == 202
    # allowed: task.failed (sealed)
    msg = _signed(
        PRIV_A, to_agent="*", topic="tasks", msg_type="task.failed",
        payload=None, sealed="dGFzaw==",
    )
    assert _send(bus, msg).status_code == 202

    # denied: broadcast of a non-allowed msg_type
    msg = _signed(
        PRIV_A, to_agent="*", topic="tasks", msg_type="task.request",
        payload=None, sealed="dGFzaw==",
    )
    assert _send(bus, msg).status_code == 403


# --------------------------------------------------------------------- dedup + epochs


def test_duplicate_message_ids(bus: TestClient) -> None:
    msg = _signed(PRIV_A)
    assert _send(bus, msg).json() == {"status": "delivered"}
    assert _send(bus, msg).json() == {"status": "duplicate"}
    assert len(_inbox(bus, "agent-b", "tok-b").json()["messages"]) == 1
    stats = bus.get("/v1/stats").json()
    assert stats["duplicates_dropped"] == 1
    assert stats["sent"] == 1
    assert stats["delivered"] == 1


def test_stale_epoch_rejected_but_previous_epoch_graced(bus: TestClient) -> None:
    # epoch 0 at start; rotate twice -> current epoch 2
    assert bus.post("/v1/keys/rotate", headers={"x-admin-token": "mesh-admin"}).json()["epoch"] == 1
    assert bus.post("/v1/keys/rotate", headers={"x-admin-token": "mesh-admin"}).json()["epoch"] == 2

    grace = _signed(PRIV_A, payload=None, sealed="Z3JhY2U=", epoch=1)  # current - 1
    assert _send(bus, grace).json() == {"status": "delivered"}

    stale = _signed(PRIV_A, payload=None, sealed="c3RhbGU=", epoch=0)  # current - 2
    resp = _send(bus, stale)
    assert resp.status_code == 409
    assert resp.json()["detail"] == "stale_epoch"

    # plaintext control messages are not subject to the epoch policy
    plain = _signed(PRIV_A, epoch=0)
    assert _send(bus, plain).json() == {"status": "delivered"}


def test_epoch_policy_before_rotation(bus: TestClient) -> None:
    # current epoch 0: nothing sealed can be stale yet
    assert _send(bus, _signed(PRIV_A, payload=None, sealed="eA==", epoch=0)).status_code == 202


# --------------------------------------------------------------------- keys


def test_current_key_requires_auth(bus: TestClient) -> None:
    assert bus.get("/v1/keys/current").status_code == 401
    resp = bus.get("/v1/keys/current", headers={"Authorization": "Bearer tok-b"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["epoch"] == 0
    assert body["key_b64"]
    assert body["expires_at"]


def test_rotate_requires_admin_token(bus: TestClient) -> None:
    assert bus.post("/v1/keys/rotate").status_code == 401
    assert bus.post("/v1/keys/rotate", headers={"x-admin-token": "wrong"}).status_code == 401
    resp = bus.post("/v1/keys/rotate", headers={"x-admin-token": "mesh-admin"})
    assert resp.status_code == 200
    assert resp.json()["epoch"] == 1
    key = bus.get("/v1/keys/current", headers={"Authorization": "Bearer tok-a"}).json()
    assert key["epoch"] == 1


def test_lazy_ttl_rotation(bus: TestClient) -> None:
    bus_app.STATE.current_key.expires_at = "2000-01-01T00:00:00+00:00"
    stats = bus.get("/v1/stats").json()
    assert stats["epoch"] == 1  # rotated lazily on request


def test_stats_and_healthz(bus: TestClient) -> None:
    _send(bus, _signed(PRIV_A))
    _send(bus, _signed(PRIV_A, to_agent="agent-d"))
    stats = bus.get("/v1/stats").json()
    assert stats == {
        "sent": 2,
        "delivered": 2,
        "duplicates_dropped": 0,
        "invalid_signature": 0,
        "epoch": 0,
        "messages_pending": 2,
    }
    assert bus.get("/healthz").json() == {"status": "ok", "service": "mesh-bus"}


# --------------------------------------------------------------------- broker egress


def test_broker_egress_delivers_broker_signed_message(bus: TestClient) -> None:
    msg = MeshMessage(
        from_agent="agent-a",
        to_agent="agent-b",
        topic="mesh.notice",
        msg_type="mesh.notice",
        payload={"hello": "from-broker"},
    )
    sign_message(PRIV_BROKER, msg)
    resp = _send_egress(bus, msg)
    assert resp.status_code == 202, resp.text
    assert resp.json() == {"status": "delivered"}

    messages = _inbox(bus, "agent-b", "tok-b").json()["messages"]
    assert len(messages) == 1
    assert messages[0]["from_agent"] == "agent-a"
    assert messages[0]["payload"] == {"hello": "from-broker"}


def test_broker_egress_rejects_agent_signature(bus: TestClient) -> None:
    msg = _signed(PRIV_A)  # signed by the agent, not the broker
    resp = _send_egress(bus, msg)
    assert resp.status_code == 401
    assert resp.json()["detail"] == "bad signature"


def test_broker_egress_rejects_retired_sender(bus: TestClient) -> None:
    msg = MeshMessage(
        from_agent="agent-c",
        to_agent="agent-b",
        topic="mesh.notice",
        msg_type="mesh.notice",
        payload={"hello": "retired"},
    )
    sign_message(PRIV_BROKER, msg)
    resp = _send_egress(bus, msg)
    assert resp.status_code == 403
    assert resp.json()["detail"] == "unknown or retired sender"


def test_broker_egress_rejects_wrong_token(bus: TestClient) -> None:
    msg = _signed(PRIV_A)
    resp = _send_egress(bus, msg, token="wrong-egress-token")
    assert resp.status_code == 401


def test_broker_egress_requires_named_broker(bus: TestClient) -> None:
    """The egress path must name its broker for registry-based verification."""
    msg = _signed(PRIV_BROKER)
    resp = bus.post(
        "/v1/send", json=msg.model_dump(), headers={"X-Bus-Egress-Token": bus_app.EGRESS_TOKEN}
    )
    assert resp.status_code == 401
    assert resp.json()["detail"] == "missing egress broker identity"


def test_broker_egress_rejects_non_broker_identity(bus: TestClient) -> None:
    """An agent (or retired broker) cannot be named as the egress broker."""
    msg = _signed(PRIV_BROKER)
    resp = _send_egress(bus, msg, broker="agent-a")
    assert resp.status_code == 401
    assert resp.json()["detail"] == "unknown or inactive egress broker"
    resp = _send_egress(bus, msg, broker="broker-old")
    assert resp.status_code == 401
    assert resp.json()["detail"] == "unknown or inactive egress broker"


def test_second_broker_org_egress_verifies_against_its_own_key(
    bus: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One bus, many brokers: each broker's egress verifies against its own key."""
    priv_two, pub_two = generate_keypair()
    monkeypatch.setattr(
        bus_app.GATEWAY,
        "broker_public_key",
        lambda broker_id: pub_two if broker_id == "broker-two" else None,
    )
    msg = MeshMessage(
        from_agent="agent-b",
        to_agent="agent-a",
        topic="mesh.notice",
        msg_type="mesh.notice",
        payload={"hello": "from-org-b"},
    )
    sign_message(priv_two, msg)
    resp = _send_egress(bus, msg, broker="broker-two")
    assert resp.status_code == 202, resp.text
    messages = _inbox(bus, "agent-a", "tok-a").json()["messages"]
    assert messages[0]["payload"] == {"hello": "from-org-b"}


def test_direct_send_rejected_when_egress_required(
    bus: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(bus_app, "REQUIRE_EGRESS", True)
    resp = _send(bus, _signed(PRIV_A))
    assert resp.status_code == 403
    assert resp.json()["detail"] == "direct publish disabled; use the broker egress"


def test_broker_egress_can_fetch_group_key(bus: TestClient) -> None:
    resp = bus.get(
        "/v1/keys/current", headers={"X-Bus-Egress-Token": bus_app.EGRESS_TOKEN}
    )
    assert resp.status_code == 200
    assert "key_b64" in resp.json()


# --------------------------------------------------------------------- internals


def test_lru_set_evicts_oldest() -> None:
    lru = LRUSet(maxsize=2)
    assert lru.add("a") is True
    assert lru.add("b") is True
    assert lru.add("a") is False  # duplicate, refreshed
    lru.add("c")  # evicts b (a was refreshed)
    assert len(lru) == 2
    assert lru.add("b") is True  # b was evicted, so it is new again


def test_inbox_is_bounded_drop_oldest() -> None:
    state = BusState()
    for i in range(1001):
        msg = MeshMessage(
            from_agent="x", to_agent="agent-b", msg_type="task.request", payload={"i": i}
        )
        state.enqueue("agent-b", msg)
    queue = state.inboxes["agent-b"]
    assert len(queue) == 1000
    assert queue[0].payload["i"] == 1  # oldest dropped
    assert queue[-1].payload["i"] == 1000


def test_task_messages_must_be_sealed(bus: TestClient) -> None:
    msg = _signed(PRIV_A, msg_type="task.request", payload={"x": 1})
    resp = _send(bus, msg)
    assert resp.status_code == 422
    assert "sealed" in resp.json()["detail"]


def test_stale_message_rejected(bus: TestClient) -> None:
    msg = _signed(PRIV_A, ts="2020-01-01T00:00:00+00:00")
    resp = _send(bus, msg)
    assert resp.status_code == 409
    assert resp.json()["detail"] == "stale_message"


def test_bus_never_imports_payload_decryption() -> None:
    """Structural guarantee: the relay must not be able to open sealed payloads."""
    import mesh_bus.gateway
    import mesh_bus.state

    for module in (bus_app, mesh_bus.state, mesh_bus.gateway):
        source = inspect.getsource(module)
        assert "open_sealed" not in source
        assert "group_open" not in source
