"""Cross-service integration test for the mesh control plane.

Boots registry + bus + state + hitl as real in-thread uvicorn servers on
ephemeral loopback ports and drives them with the shared superbp_common HTTP
clients — real HTTP everywhere, nothing mocked, fully offline (loopback only).

Scenario (per the mesh work order): onboard agents -> signed+sealed p2p message
deliver + decode -> group-sealed broadcast with the epoch key -> key rotate
(grace epoch delivers, stale epoch 409) -> tampered signature 401 -> dedup ->
state save/load/reset + two-phase ownership transfer with co-owner quorum ->
hitl create/approve (API and CLI).

Tests run in definition order and share one module-scoped stack.
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import mesh_bus.app as bus_app
import mesh_hitl.app as hitl_app
import mesh_registry.app as registry_app
import mesh_state.app as state_app
import pytest
import uvicorn
from mesh_bus.state import BusState
from mesh_hitl.store import HitlStore
from mesh_registry.store import RegistryStore
from mesh_state.store import StateStore
from superbp_common.audit import HashChainAudit
from superbp_common.crypto import canonical_json, generate_keypair, group_seal, sign_message
from superbp_common.mesh_client import (
    BusClient,
    HitlClient,
    MeshError,
    MeshRegistryClient,
    StateClient,
)
from superbp_common.schemas import MeshMessage, OnboardRequest

BUS_TIMEOUT = 10.0


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def serve(app, port: int) -> None:
    """Run a uvicorn server for `app` in a daemon thread and wait for readiness."""
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    threading.Thread(target=server.run, daemon=True).start()
    for _ in range(200):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.05)
    raise RuntimeError(f"server on {port} did not start")


@dataclass
class MeshAgent:
    role: str
    agent_id: str
    name: str
    token: str
    private_key: str
    bus: BusClient
    state: StateClient


@dataclass
class MeshStack:
    registry_url: str
    bus_url: str
    state_url: str
    hitl_url: str
    data_dir: Path
    registry: MeshRegistryClient
    hitl: HitlClient
    agents: dict[str, MeshAgent] = field(default_factory=dict)


def _drain(bus: BusClient) -> None:
    while bus.poll_inbox():
        pass


@pytest.fixture(scope="module")
def stack(tmp_path_factory: pytest.TempPathFactory) -> MeshStack:
    mp = pytest.MonkeyPatch()
    data_dir = tmp_path_factory.mktemp("mesh-stack")

    # Fresh, isolated stores for every service (the unit tests never touch these).
    mp.setattr(registry_app, "STORE", RegistryStore(data_dir))
    mp.setattr(state_app, "STORE", StateStore(data_dir))
    mp.setattr(hitl_app, "STORE", HitlStore(data_dir))
    mp.setattr(bus_app, "STATE", BusState())

    apps = {
        "registry": registry_app.app,
        "bus": bus_app.app,
        "state": state_app.app,
        "hitl": hitl_app.app,
    }
    urls = {}
    for name, app in apps.items():
        port = _free_port()
        serve(app, port)
        urls[name] = f"http://127.0.0.1:{port}"

    # The bus and state services read MESH_REGISTRY_URL at request time.
    mp.setenv("MESH_REGISTRY_URL", urls["registry"])

    registry = MeshRegistryClient(urls["registry"])
    mesh = MeshStack(
        registry_url=urls["registry"],
        bus_url=urls["bus"],
        state_url=urls["state"],
        hitl_url=urls["hitl"],
        data_dir=data_dir,
        registry=registry,
        hitl=HitlClient(urls["hitl"]),
    )

    roles = (
        ("buyer", "buyer-agent", ["procurement", "task-orchestration"]),
        ("vendor", "vendor-agent", ["vendor-rfq", "vendor-inventory"]),
        ("carrier", "carrier-agent", ["carrier-rfq", "freight-quotes"]),
        ("observer", "observer-agent", ["mesh-observer"]),
    )
    for role, name, capabilities in roles:
        private_key, public_key = generate_keypair()
        response = registry.onboard(
            OnboardRequest(
                name=name, role=role, capabilities=capabilities, public_key=public_key
            )
        )
        mesh.agents[role] = MeshAgent(
            role=role,
            agent_id=response.agent_id,
            name=name,
            token=response.mesh_token,
            private_key=private_key,
            bus=BusClient(
                urls["bus"], response.agent_id, response.mesh_token, private_key, registry=registry
            ),
            state=StateClient(urls["state"], response.mesh_token),
        )

    yield mesh
    mp.undo()


def _post_send(stack: MeshStack, agent: MeshAgent, msg: MeshMessage) -> httpx.Response:
    return httpx.post(
        f"{stack.bus_url}/v1/send",
        json=msg.model_dump(),
        headers={"Authorization": f"Bearer {agent.token}"},
        timeout=BUS_TIMEOUT,
    )


def _group_message(agent: MeshAgent, epoch: int, key_b64: str, payload: dict) -> MeshMessage:
    """Build a signed group-sealed broadcast under a specific epoch key."""
    msg = MeshMessage(
        epoch=epoch,
        from_agent=agent.agent_id,
        to_agent="*",
        topic="mesh.task",
        msg_type="task.completed",
        sealed=group_seal(key_b64, canonical_json(payload)),
    )
    sign_message(agent.private_key, msg)
    return msg


# --------------------------------------------------------------------- basics


def test_healthz_all_services(stack: MeshStack) -> None:
    expected = {
        stack.registry_url: "mesh-registry",
        stack.bus_url: "mesh-bus",
        stack.state_url: "mesh-state",
        stack.hitl_url: "mesh-hitl",
    }
    for url, service in expected.items():
        resp = httpx.get(f"{url}/healthz", timeout=BUS_TIMEOUT)
        assert resp.status_code == 200
        assert resp.json() == {"status": "ok", "service": service}


def test_discovery_by_capability(stack: MeshStack) -> None:
    found = stack.registry.list_agents(capability="vendor-rfq")
    assert [a.agent_id for a in found] == [stack.agents["vendor"].agent_id]
    found = stack.registry.list_agents(capability="carrier-rfq")
    assert [a.name for a in found] == ["carrier-agent"]
    stats = stack.registry.stats()
    assert stats == {"active": 4, "retired": 0, "onboarded_total": 4}


# --------------------------------------------------------------------- bus: p2p


def test_p2p_sealed_message_roundtrip(stack: MeshStack) -> None:
    diag, tel = stack.agents["buyer"], stack.agents["vendor"]
    _drain(tel.bus)

    sent = diag.bus.build_and_send(
        to_agent=tel.agent_id,
        msg_type="task.request",
        payload={"task_id": "T-0001", "sku": "ELEC-1000", "quantity": 10000},
        seal="p2p",
    )
    assert sent.sealed is not None
    assert sent.payload is None

    messages = tel.bus.poll_inbox()
    match = [m for m in messages if m.id == sent.id]
    assert len(match) == 1
    assert match[0].sealed == sent.sealed  # relayed opaquely
    decoded = tel.bus.decode_payload(match[0])
    assert decoded == {"task_id": "T-0001", "sku": "ELEC-1000", "quantity": 10000}


def test_inbox_peek_and_consume(stack: MeshStack) -> None:
    diag, tel = stack.agents["buyer"], stack.agents["vendor"]
    _drain(tel.bus)

    sent = diag.bus.build_and_send(
        to_agent=tel.agent_id, msg_type="task.request", payload={"n": 1}, seal="p2p"
    )
    peeked = tel.bus.poll_inbox(peek=True)
    assert [m.id for m in peeked] == [sent.id]
    consumed = tel.bus.poll_inbox()
    assert [m.id for m in consumed] == [sent.id]
    assert tel.bus.poll_inbox() == []


# --------------------------------------------------------------------- bus: group


def test_group_sealed_broadcast(stack: MeshStack) -> None:
    diag, tel, know = (
        stack.agents["buyer"],
        stack.agents["vendor"],
        stack.agents["carrier"],
    )
    for agent in (diag, tel, know):
        _drain(agent.bus)

    key = diag.bus.current_group_key()
    sent = diag.bus.build_and_send(
        to_agent="*",
        msg_type="task.completed",
        topic="mesh.task",
        payload={"task_id": "T-0001", "order_id": "ORD-0001"},
        seal="group",
    )
    assert sent.epoch == key["epoch"]
    assert sent.sealed is not None

    for agent in (tel, know):  # fan-out to every active agent
        messages = agent.bus.poll_inbox()
        match = [m for m in messages if m.id == sent.id]
        assert len(match) == 1
        decoded = agent.bus.decode_payload(match[0], group_key_b64=key["key_b64"])
        assert decoded["order_id"] == "ORD-0001"

    # the sender does not receive its own broadcast
    assert all(m.id != sent.id for m in diag.bus.poll_inbox())


def test_broadcast_policy_rejects_non_mesh_topics(stack: MeshStack) -> None:
    diag = stack.agents["buyer"]
    msg = MeshMessage(
        from_agent=diag.agent_id,
        to_agent="*",
        topic="tasks",
        msg_type="rfq.request",  # not an allowed broadcast type
        payload={"spoiler": True},
    )
    sign_message(diag.private_key, msg)
    resp = _post_send(stack, diag, msg)
    assert resp.status_code == 403


def test_duplicate_send_returns_duplicate(stack: MeshStack) -> None:
    diag, tel = stack.agents["buyer"], stack.agents["vendor"]
    _drain(tel.bus)

    msg = MeshMessage(
        from_agent=diag.agent_id,
        to_agent=tel.agent_id,
        topic="mesh.notice",
        msg_type="mesh.notice",
        payload={"n": 1},
    )
    sign_message(diag.private_key, msg)
    assert _post_send(stack, diag, msg).json() == {"status": "delivered"}
    assert _post_send(stack, diag, msg).json() == {"status": "duplicate"}
    assert len(tel.bus.poll_inbox()) == 1  # replay was not delivered again


# --------------------------------------------------------------------- bus: security


def test_tampered_signature_rejected(stack: MeshStack) -> None:
    diag, tel = stack.agents["buyer"], stack.agents["vendor"]
    _drain(tel.bus)

    msg = MeshMessage(
        from_agent=diag.agent_id,
        to_agent=tel.agent_id,
        topic="mesh.task",
        msg_type="task.request",
        payload={"sku": "ELEC-1000"},
    )
    sign_message(diag.private_key, msg)
    msg.payload = {"sku": "ELEC-9999"}  # tampered after signing

    resp = _post_send(stack, diag, msg)
    assert resp.status_code == 401
    stats = httpx.get(f"{stack.bus_url}/v1/stats", timeout=BUS_TIMEOUT).json()
    assert stats["invalid_signature"] >= 1
    assert tel.bus.poll_inbox() == []  # nothing was delivered


def test_from_agent_mismatch_rejected(stack: MeshStack) -> None:
    tel, know = stack.agents["vendor"], stack.agents["carrier"]
    msg = MeshMessage(
        from_agent=tel.agent_id,  # signed and authored by telemetry...
        to_agent=know.agent_id,
        topic="mesh.task",
        msg_type="task.result",
        payload={"findings": []},
    )
    sign_message(tel.private_key, msg)
    # ...but sent with the diagnostics token
    resp = _post_send(stack, stack.agents["buyer"], msg)
    assert resp.status_code == 403


def test_unknown_recipient_rejected(stack: MeshStack) -> None:
    diag = stack.agents["buyer"]
    msg = MeshMessage(
        from_agent=diag.agent_id,
        to_agent="agent-does-not-exist",
        topic="mesh.notice",
        msg_type="mesh.notice",
        payload={"x": 1},
    )
    sign_message(diag.private_key, msg)
    assert _post_send(stack, diag, msg).status_code == 404


# --------------------------------------------------------------------- bus: epochs


def test_key_rotation_grace_and_stale_epoch(stack: MeshStack) -> None:
    diag, know = stack.agents["buyer"], stack.agents["carrier"]
    _drain(know.bus)

    old_key = diag.bus.current_group_key()
    old_epoch = old_key["epoch"]

    first = diag.bus.rotate_keys("mesh-admin")
    assert first["epoch"] == old_epoch + 1

    # A message sealed under the previous epoch still delivers (one-epoch grace).
    grace = _group_message(diag, old_epoch, old_key["key_b64"], {"phase": "grace"})
    resp = _post_send(stack, diag, grace)
    assert resp.status_code == 202
    assert resp.json() == {"status": "delivered"}

    second = diag.bus.rotate_keys("mesh-admin")
    assert second["epoch"] == old_epoch + 2

    # The same old-epoch message is now stale.
    stale = _group_message(diag, old_epoch, old_key["key_b64"], {"phase": "stale"})
    resp = _post_send(stack, diag, stale)
    assert resp.status_code == 409
    assert resp.json()["detail"] == "stale_epoch"

    # Fresh messages sealed with the current key deliver after the rotations.
    sent = diag.bus.build_and_send(
        to_agent="*",
        msg_type="task.completed",
        topic="mesh.task",
        payload={"phase": "fresh"},
        seal="group",
    )
    assert sent.epoch == old_epoch + 2
    messages = know.bus.poll_inbox()
    match = [m for m in messages if m.id == sent.id]
    assert len(match) == 1
    current = diag.bus.current_group_key()
    decoded = know.bus.decode_payload(match[0], group_key_b64=current["key_b64"])
    assert decoded["phase"] == "fresh"


def test_bus_stats_shape(stack: MeshStack) -> None:
    stats = httpx.get(f"{stack.bus_url}/v1/stats", timeout=BUS_TIMEOUT).json()
    assert set(stats) == {
        "sent",
        "delivered",
        "duplicates_dropped",
        "invalid_signature",
        "epoch",
        "messages_pending",
    }
    assert stats["epoch"] >= 2  # two rotations happened above
    assert stats["sent"] >= 1
    assert stats["duplicates_dropped"] >= 1
    assert stats["invalid_signature"] >= 1


# --------------------------------------------------------------------- state


def test_state_lifecycle_save_load_reset(stack: MeshStack) -> None:
    diag, tel, know, observer = (
        stack.agents["buyer"],
        stack.agents["vendor"],
        stack.agents["carrier"],
        stack.agents["observer"],
    )
    key = "task:T-0001"

    doc = diag.state.save(
        key,
        "task",
        {"board_sn": "SN-2087", "status": "running"},
        co_owners=[tel.agent_id, know.agent_id],
    )
    assert doc.owner_agent_id == diag.agent_id
    assert doc.generation == 1

    loaded = tel.state.load(key)  # reads are open to mesh members
    assert loaded.data["status"] == "running"

    doc = tel.state.save(key, "task", {"board_sn": "SN-2087", "status": "delegated"})  # co-owner
    assert doc.generation == 2
    assert doc.owner_agent_id == diag.agent_id

    with pytest.raises(MeshError):  # outsider cannot overwrite
        observer.state.save(key, "task", {"nope": True})

    with pytest.raises(MeshError):  # reset is owner-only
        tel.state.reset(key)

    doc = diag.state.reset(key)
    assert doc.data == {"reset": True}
    assert doc.generation == 3


def test_state_ownership_transfer_with_quorum(stack: MeshStack) -> None:
    diag, tel, know, observer = (
        stack.agents["buyer"],
        stack.agents["vendor"],
        stack.agents["carrier"],
        stack.agents["observer"],
    )
    key = "task:T-0002"
    diag.state.save(
        key, "task", {"board_sn": "SN-2087"}, co_owners=[tel.agent_id, know.agent_id]
    )

    pending = diag.state.transfer(key, to_agent_id=know.agent_id, reason="shift change")
    assert pending["pending_transfer"]["to_agent_id"] == know.agent_id
    assert pending["pending_transfer"]["acks"] == []

    # New owner acks (also counts as one of two co-owner acks): not a majority yet.
    doc = know.state.ack_transfer(key)
    assert doc.owner_agent_id == diag.agent_id
    assert doc.pending_transfer is not None

    with pytest.raises(MeshError):  # an unrelated agent cannot ack
        observer.state.ack_transfer(key)

    # Second co-owner acks: 2/2 majority -> transfer completes.
    doc = tel.state.ack_transfer(key)
    assert doc.owner_agent_id == know.agent_id
    assert doc.co_owners == []
    assert doc.pending_transfer is None

    with pytest.raises(MeshError):  # the previous owner no longer owns the key
        diag.state.reset(key)


def test_state_list_delete_and_audit(stack: MeshStack) -> None:
    observer, know = stack.agents["observer"], stack.agents["carrier"]

    keys = observer.state.list_keys(prefix="task:")
    assert "task:T-0001" in keys
    assert "task:T-0002" in keys

    resp = httpx.post(
        f"{stack.state_url}/v1/state/bad key/save",
        json={"kind": "task", "data": {}},
        headers={"Authorization": f"Bearer {observer.token}"},
        timeout=BUS_TIMEOUT,
    )
    assert resp.status_code == 400

    audit = HashChainAudit(stack.data_dir / "state-audit.jsonl")
    assert audit.verify()["valid"] is True
    actions = [record.action for record in audit.records()]
    for expected in (
        "state.save",
        "state.reset",
        "state.transfer_requested",
        "state.transfer_ack",
        "state.transfer_completed",
    ):
        assert expected in actions

    result = know.state.delete("task:T-0002")  # know owns it after the transfer
    assert result == {"deleted": True}
    assert observer.state.load("task:T-0002") is None


# --------------------------------------------------------------------- hitl


def test_hitl_create_and_approve(stack: MeshStack) -> None:
    intent = stack.hitl.create_intent(
        title="Approve rework order RW-1001 for SN-2087?",
        description="Replace C45 per SB-118, station 2",
        requested_by="diagnostics-agent",
        source="broker",
        ref="intent-42",
    )
    assert intent.id.startswith("H-")
    assert intent.status == "pending"

    listed = stack.hitl.list_intents(status="pending", source="broker")
    assert intent.id in [i.id for i in listed]

    decided = stack.hitl.approve(intent.id, decided_by="Riya Patel (technician)", note="Go ahead")
    assert decided.status == "approved"
    assert decided.decided_by == "Riya Patel (technician)"
    assert decided.decided_at

    with pytest.raises(MeshError):  # decisions are immutable
        stack.hitl.approve(intent.id, decided_by="Someone Else")

    board_html = httpx.get(stack.hitl_url, timeout=BUS_TIMEOUT).text
    assert intent.title not in board_html  # decided intents leave the board


def test_hitl_cli_list_and_reject(stack: MeshStack) -> None:
    intent = stack.hitl.create_intent(
        title="Scrap all boards on line 3?",
        description="Prompt-injection defense demo: this must never be approved blindly",
        requested_by="telemetry-agent",
        source="agent",
    )
    env = {**os.environ, "MESH_HITL_URL": stack.hitl_url}

    proc = subprocess.run(
        [sys.executable, "-m", "mesh_hitl.cli", "list"],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert intent.id in proc.stdout
    assert "Scrap all boards on line 3?" in proc.stdout

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "mesh_hitl.cli",
            "reject",
            intent.id,
            "--by",
            "Ops Lead",
            "--note",
            "injection attempt",
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert stack.hitl.get_intent(intent.id).status == "rejected"
