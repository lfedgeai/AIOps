"""Offline tests for mesh-state (TestClient + a fake registry gateway)."""

from __future__ import annotations

import mesh_state.app as state_app
import pytest
from fastapi.testclient import TestClient
from mesh_state.store import StateStore, valid_key
from superbp_common.audit import HashChainAudit
from superbp_common.schemas import AgentRecord, AgentStatus

OWNER, CO_B, CO_C, OUTSIDER, TARGET = "agent-a", "agent-b", "agent-c", "agent-d", "agent-e"
RETIRED = "agent-retired"

TOKENS = {
    "tok-a": OWNER,
    "tok-b": CO_B,
    "tok-c": CO_C,
    "tok-d": OUTSIDER,
    "tok-e": TARGET,
    "tok-retired": RETIRED,
}

RECORDS = {
    agent_id: AgentRecord(
        agent_id=agent_id, name=agent_id, role="helper", public_key="pub"
    )
    for agent_id in (OWNER, CO_B, CO_C, OUTSIDER, TARGET)
}
RECORDS[RETIRED] = AgentRecord(
    agent_id=RETIRED, name=RETIRED, role="helper", public_key="pub", status=AgentStatus.retired
)


@pytest.fixture()
def state(tmp_path: str, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(state_app, "STORE", StateStore(tmp_path / "data"))
    monkeypatch.setattr(
        state_app.GATEWAY,
        "verify_token",
        lambda token: {
            "valid": token in TOKENS and TOKENS[token] != RETIRED,
            "agent_id": TOKENS.get(token),
        },
    )
    monkeypatch.setattr(state_app.GATEWAY, "get_agent", lambda agent_id: RECORDS.get(agent_id))
    return TestClient(state_app.app)


def _headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def _save(client: TestClient, key: str, token: str = "tok-a", **body) -> dict:
    payload = {"kind": "task", "data": {"sku": "ELEC-1000"}, "co_owners": []}
    payload.update(body)
    resp = client.post(f"/v1/state/{key}/save", json=payload, headers=_headers(token))
    assert resp.status_code == 201, resp.text
    return resp.json()


# --------------------------------------------------------------------- save/load


def test_save_creates_document_owned_by_caller(state: TestClient) -> None:
    doc = _save(state, "task:T-0001")
    assert doc["key"] == "task:T-0001"
    assert doc["owner_agent_id"] == OWNER
    assert doc["generation"] == 1
    assert doc["data"] == {"sku": "ELEC-1000"}

    loaded = state.get("/v1/state/task:T-0001/load", headers=_headers("tok-b")).json()
    assert loaded["key"] == "task:T-0001"  # any active mesh member may read
    assert loaded["owner_agent_id"] == OWNER


def test_load_unknown_key_and_auth(state: TestClient) -> None:
    assert state.get("/v1/state/nope/load", headers=_headers("tok-a")).status_code == 404
    assert state.get("/v1/state/nope/load").status_code == 401
    assert (
        state.get("/v1/state/nope/load", headers=_headers("garbage")).status_code == 401
    )
    assert state.get("/v1/state/nope/load", headers=_headers("tok-retired")).status_code == 401


def test_overwrite_permission_and_generation(state: TestClient) -> None:
    doc = _save(state, "task:T-0002", co_owners=[CO_B, CO_C])
    # owner overwrite
    doc = _save(state, "task:T-0002", data={"step": 2}, co_owners=[CO_B, CO_C])
    assert doc["generation"] == 2
    # co-owner overwrite
    doc = _save(state, "task:T-0002", token="tok-b", data={"step": 3})
    assert doc["generation"] == 3
    assert doc["owner_agent_id"] == OWNER  # ownership does not change on save
    # outsider rejected
    resp = state.post(
        "/v1/state/task:T-0002/save",
        json={"kind": "task", "data": {}, "co_owners": []},
        headers=_headers("tok-d"),
    )
    assert resp.status_code == 403


def test_invalid_keys_rejected(state: TestClient) -> None:
    for bad in ("bad key", "bad/key", "../etc-passwd", "key.with.dots"):
        resp = state.post(
            f"/v1/state/{bad}/save",
            json={"kind": "task", "data": {}, "co_owners": []},
            headers=_headers("tok-a"),
        )
        assert resp.status_code in (400, 404), bad  # slashes break the path; others 400


def test_key_validation_rules() -> None:
    assert valid_key("task:T-0001")
    assert valid_key("mesh-config_v2")
    assert not valid_key("bad key")
    assert not valid_key("a/b")
    assert not valid_key("..")


# --------------------------------------------------------------------- reset/delete


def test_reset_owner_only(state: TestClient) -> None:
    _save(state, "task:T-0003", co_owners=[CO_B])
    resp = state.post("/v1/state/task:T-0003/reset", headers=_headers("tok-b"))
    assert resp.status_code == 403
    resp = state.post("/v1/state/task:T-0003/reset", headers=_headers("tok-a"))
    assert resp.status_code == 200
    doc = resp.json()
    assert doc["data"] == {"reset": True}
    assert doc["generation"] == 2
    assert state.post("/v1/state/unknown/reset", headers=_headers("tok-a")).status_code == 404


def test_delete_owner_only(state: TestClient) -> None:
    _save(state, "task:T-0004")
    assert state.delete("/v1/state/task:T-0004", headers=_headers("tok-b")).status_code == 403
    resp = state.delete("/v1/state/task:T-0004", headers=_headers("tok-a"))
    assert resp.status_code == 200
    assert resp.json() == {"deleted": True}
    assert state.get("/v1/state/task:T-0004/load", headers=_headers("tok-a")).status_code == 404
    assert state.delete("/v1/state/task:T-0004", headers=_headers("tok-a")).status_code == 404


def test_list_keys_with_prefix(state: TestClient) -> None:
    _save(state, "task:T-0005")
    _save(state, "task:T-0006")
    _save(state, "agent:diag")
    assert state.get("/v1/state").json()["keys"] == [
        "agent:diag",
        "task:T-0005",
        "task:T-0006",
    ]
    assert state.get("/v1/state", params={"prefix": "task:"}).json()["keys"] == [
        "task:T-0005",
        "task:T-0006",
    ]
    assert state.get("/v1/state", params={"prefix": "nope"}).json()["keys"] == []


# --------------------------------------------------------------------- transfers


def test_transfer_errors(state: TestClient) -> None:
    _save(state, "task:T-0007", co_owners=[CO_B])
    body = {"to_agent_id": TARGET, "reason": "shift change"}
    resp = state.post(
        "/v1/state/unknown/ownership/transfer", json=body, headers=_headers("tok-a")
    )
    assert resp.status_code == 404
    # non-owner cannot initiate
    resp = state.post(
        "/v1/state/task:T-0007/ownership/transfer", json=body, headers=_headers("tok-b")
    )
    assert resp.status_code == 403
    # unknown / retired targets rejected
    resp = state.post(
        "/v1/state/task:T-0007/ownership/transfer",
        json={"to_agent_id": "ghost"},
        headers=_headers("tok-a"),
    )
    assert resp.status_code == 404
    resp = state.post(
        "/v1/state/task:T-0007/ownership/transfer",
        json={"to_agent_id": RETIRED},
        headers=_headers("tok-a"),
    )
    assert resp.status_code == 404
    # ack without a pending transfer
    resp = state.post("/v1/state/task:T-0007/ownership/ack", headers=_headers("tok-e"))
    assert resp.status_code == 409


def test_simple_transfer_completes_on_new_owner_ack(state: TestClient) -> None:
    _save(state, "task:T-0008")
    resp = state.post(
        "/v1/state/task:T-0008/ownership/transfer",
        json={"to_agent_id": TARGET, "reason": "handover"},
        headers=_headers("tok-a"),
    )
    assert resp.status_code == 202
    pending = resp.json()["pending_transfer"]
    assert pending["to_agent_id"] == TARGET
    assert pending["acks"] == []

    doc = state.post("/v1/state/task:T-0008/ownership/ack", headers=_headers("tok-e")).json()
    assert doc["owner_agent_id"] == TARGET
    assert doc["co_owners"] == []
    assert doc["pending_transfer"] is None


def test_ack_requires_new_owner_or_co_owner(state: TestClient) -> None:
    _save(state, "task:T-0009", co_owners=[CO_B])
    state.post(
        "/v1/state/task:T-0009/ownership/transfer",
        json={"to_agent_id": TARGET},
        headers=_headers("tok-a"),
    )
    resp = state.post("/v1/state/task:T-0009/ownership/ack", headers=_headers("tok-d"))
    assert resp.status_code == 403


def test_co_owner_quorum(state: TestClient) -> None:
    _save(state, "task:T-0010", co_owners=[CO_B, CO_C])
    state.post(
        "/v1/state/task:T-0010/ownership/transfer",
        json={"to_agent_id": TARGET, "reason": "quorum test"},
        headers=_headers("tok-a"),
    )
    # new owner acks (also a co-owner? no — TARGET is not in co_owners): 0/2 co-acks
    doc = state.post("/v1/state/task:T-0010/ownership/ack", headers=_headers("tok-e")).json()
    assert doc["pending_transfer"] is not None
    assert doc["owner_agent_id"] == OWNER
    assert doc["pending_transfer"]["acks"] == [TARGET]
    # one co-owner acks: 1/2 is not a majority
    doc = state.post("/v1/state/task:T-0010/ownership/ack", headers=_headers("tok-b")).json()
    assert doc["pending_transfer"] is not None
    # duplicate ack is idempotent
    doc = state.post("/v1/state/task:T-0010/ownership/ack", headers=_headers("tok-b")).json()
    assert doc["pending_transfer"]["acks"] == [TARGET, CO_B]
    # second co-owner acks: 2/2 majority -> transfer completes
    doc = state.post("/v1/state/task:T-0010/ownership/ack", headers=_headers("tok-c")).json()
    assert doc["owner_agent_id"] == TARGET
    assert doc["co_owners"] == []
    assert doc["pending_transfer"] is None


def test_transfer_to_co_owner_counts_once(state: TestClient) -> None:
    # TARGET is both the new owner and a co-owner: one ack fills both roles
    _save(state, "task:T-0011", co_owners=[TARGET, CO_B])
    state.post(
        "/v1/state/task:T-0011/ownership/transfer",
        json={"to_agent_id": TARGET},
        headers=_headers("tok-a"),
    )
    doc = state.post("/v1/state/task:T-0011/ownership/ack", headers=_headers("tok-e")).json()
    assert doc["pending_transfer"] is not None  # 1/2 co-owner acks, not a majority
    doc = state.post("/v1/state/task:T-0011/ownership/ack", headers=_headers("tok-b")).json()
    assert doc["owner_agent_id"] == TARGET


# --------------------------------------------------------------------- audit + persistence


def test_audit_chain_records_transitions(state: TestClient, tmp_path: str) -> None:
    _save(state, "task:T-0012", co_owners=[CO_B])
    state.post("/v1/state/task:T-0012/reset", headers=_headers("tok-a"))
    state.post(
        "/v1/state/task:T-0012/ownership/transfer",
        json={"to_agent_id": TARGET},
        headers=_headers("tok-a"),
    )
    # quorum: the new owner acks, then the co-owner ack completes the majority
    state.post("/v1/state/task:T-0012/ownership/ack", headers=_headers("tok-e"))
    state.post("/v1/state/task:T-0012/ownership/ack", headers=_headers("tok-b"))

    audit = HashChainAudit(tmp_path / "data" / "state-audit.jsonl")
    assert audit.verify()["valid"] is True
    actions = [rec.action for rec in audit.records()]
    assert actions == [
        "state.save",
        "state.reset",
        "state.transfer_requested",
        "state.transfer_ack",
        "state.transfer_ack",
        "state.transfer_completed",
    ]


def test_documents_survive_restart(
    state: TestClient, tmp_path: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _save(state, "task:T-0013", data={"sku": "ELEC-1000"})
    monkeypatch.setattr(state_app, "STORE", StateStore(tmp_path / "data"))
    doc = state.get("/v1/state/task:T-0013/load", headers=_headers("tok-a")).json()
    assert doc["data"] == {"sku": "ELEC-1000"}
    assert doc["generation"] == 1


def test_healthz(state: TestClient) -> None:
    assert state.get("/healthz").json() == {"status": "ok", "service": "mesh-state"}
