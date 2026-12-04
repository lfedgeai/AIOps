"""Offline tests for mesh-registry (FastAPI TestClient + temp data dirs)."""

from __future__ import annotations

import json
import stat

import mesh_registry.app as registry_app
import pytest
from fastapi.testclient import TestClient
from mesh_registry.store import RegistryStore
from superbp_common.crypto import generate_keypair
from superbp_common.schemas import OnboardRequest


def _onboard_req(
    name: str = "agent-1",
    role: str = "helper",
    capabilities: tuple[str, ...] = ("vendor-rfq",),
    public_key: str | None = None,
    enrollment_secret: str | None = None,
    zone: str = "logistics-participants-core-systems",
    org: str = "",
) -> OnboardRequest:
    return OnboardRequest(
        name=name,
        role=role,
        capabilities=list(capabilities),
        public_key=public_key or generate_keypair()[1],
        enrollment_secret=enrollment_secret,
        zone=zone,
        org=org,
    )


@pytest.fixture()
def store(tmp_path: str, monkeypatch: pytest.MonkeyPatch) -> RegistryStore:
    fresh = RegistryStore(tmp_path / "data", token_ttl_seconds=3600)
    monkeypatch.setattr(registry_app, "STORE", fresh)
    return fresh


@pytest.fixture()
def client(store: RegistryStore) -> TestClient:
    return TestClient(registry_app.app)


def _onboard(client: TestClient, **kwargs) -> dict:
    resp = client.post("/v1/agents/onboard", json=_onboard_req(**kwargs).model_dump())
    assert resp.status_code == 201, resp.text
    return resp.json()


def test_onboard_returns_token_and_record(client: TestClient) -> None:
    body = _onboard(
        client,
        name="buyer-agent",
        role="owner",
        capabilities=("procurement",),
        org="buyer-org",
    )
    assert body["agent_id"]
    assert body["mesh_token"].startswith(f"v1.{body['agent_id']}.")
    assert body["token_expires_at"]

    record = client.get(f"/v1/agents/{body['agent_id']}").json()
    assert record["name"] == "buyer-agent"
    assert record["status"] == "active"
    assert record["org"] == "buyer-org"

    verify = client.post("/v1/tokens/verify", json={"token": body["mesh_token"]}).json()
    assert verify == {
        "valid": True,
        "agent_id": body["agent_id"],
        "name": "buyer-agent",
        "status": "active",
    }


def test_verify_rejects_garbage_and_unknown_tokens(client: TestClient) -> None:
    for bad in ("garbage", "v2.x.y", "v1.agent-404.sig"):
        body = client.post("/v1/tokens/verify", json={"token": bad}).json()
        assert body["valid"] is False


def test_enrollment_secret(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ENROLLMENT_SECRET", "s3cret")
    resp = client.post("/v1/agents/onboard", json=_onboard_req().model_dump())
    assert resp.status_code == 403
    resp = client.post(
        "/v1/agents/onboard", json=_onboard_req(enrollment_secret="wrong").model_dump()
    )
    assert resp.status_code == 403
    resp = client.post(
        "/v1/agents/onboard", json=_onboard_req(enrollment_secret="s3cret").model_dump()
    )
    assert resp.status_code == 201


def test_open_enrollment_by_default(client: TestClient) -> None:
    assert client.post("/v1/agents/onboard", json=_onboard_req().model_dump()).status_code == 201


def test_duplicate_active_name_rejected(client: TestClient) -> None:
    _onboard(client, name="dup-agent")
    resp = client.post("/v1/agents/onboard", json=_onboard_req(name="dup-agent").model_dump())
    assert resp.status_code == 409


def test_retired_name_can_reonboard(client: TestClient) -> None:
    first = _onboard(client, name="phoenix")
    admin_headers = {"x-admin-token": "mesh-admin"}
    resp = client.post(f"/v1/agents/{first['agent_id']}/retire", headers=admin_headers)
    assert resp.status_code == 200
    second = _onboard(client, name="phoenix")
    assert second["agent_id"] != first["agent_id"]


def test_heartbeat(client: TestClient) -> None:
    body = _onboard(client)
    headers = {"Authorization": f"Bearer {body['mesh_token']}"}
    resp = client.post(f"/v1/agents/{body['agent_id']}/heartbeat", headers=headers, json={})
    assert resp.status_code == 200
    assert resp.json()["ok"] is True
    assert resp.json()["last_heartbeat"]
    record = client.get(f"/v1/agents/{body['agent_id']}").json()
    assert record["last_heartbeat"] == resp.json()["last_heartbeat"]


def test_heartbeat_auth_and_errors(client: TestClient) -> None:
    body = _onboard(client)
    other = _onboard(client, name="other")
    # missing token
    assert client.post(f"/v1/agents/{body['agent_id']}/heartbeat", json={}).status_code == 401
    # invalid token
    resp = client.post(
        f"/v1/agents/{body['agent_id']}/heartbeat",
        headers={"Authorization": "Bearer v1.someone.deadbeef"},
        json={},
    )
    assert resp.status_code == 401
    # unknown agent (valid token, wrong path)
    resp = client.post(
        "/v1/agents/does-not-exist/heartbeat",
        headers={"Authorization": f"Bearer {body['mesh_token']}"},
        json={},
    )
    assert resp.status_code == 404
    # token of a different agent
    resp = client.post(
        f"/v1/agents/{body['agent_id']}/heartbeat",
        headers={"Authorization": f"Bearer {other['mesh_token']}"},
        json={},
    )
    assert resp.status_code == 403


def test_list_filters(client: TestClient) -> None:
    _onboard(client, name="buyer", role="owner", capabilities=("procurement", "task-orchestration"))
    _onboard(client, name="tel", role="helper", capabilities=("vendor-rfq",))
    c = _onboard(
        client, name="carrier", role="helper", capabilities=("carrier-rfq",), zone="cloud"
    )

    agents = client.get("/v1/agents").json()["agents"]
    assert len(agents) == 3  # default status=active

    agents = client.get("/v1/agents", params={"capability": "vendor-rfq"}).json()["agents"]
    assert [a["name"] for a in agents] == ["tel"]

    agents = client.get("/v1/agents", params={"zone": "cloud"}).json()["agents"]
    assert [a["name"] for a in agents] == ["carrier"]

    assert client.get("/v1/agents", params={"status": "retired"}).json()["agents"] == []
    assert len(client.get("/v1/agents", params={"status": "all"}).json()["agents"]) == 3

    admin_headers = {"x-admin-token": "mesh-admin"}
    client.post(f"/v1/agents/{c['agent_id']}/retire", headers=admin_headers)
    assert len(client.get("/v1/agents").json()["agents"]) == 2
    assert len(client.get("/v1/agents", params={"status": "retired"}).json()["agents"]) == 1


def test_get_agent_404(client: TestClient) -> None:
    assert client.get("/v1/agents/nope").status_code == 404


def test_retire_with_self_token(client: TestClient) -> None:
    body = _onboard(client)
    resp = client.post(
        f"/v1/agents/{body['agent_id']}/retire",
        headers={"Authorization": f"Bearer {body['mesh_token']}"},
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "status": "retired"}
    # token now invalid, heartbeat rejected
    verify = client.post("/v1/tokens/verify", json={"token": body["mesh_token"]}).json()
    assert verify["valid"] is False
    assert verify["status"] == "retired"
    headers = {"Authorization": f"Bearer {body['mesh_token']}"}
    resp = client.post(f"/v1/agents/{body['agent_id']}/heartbeat", headers=headers, json={})
    assert resp.status_code == 401


def test_retire_with_admin_token(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ADMIN_TOKEN", "custom-admin")
    body = _onboard(client)
    resp = client.post(
        f"/v1/agents/{body['agent_id']}/retire", headers={"x-admin-token": "mesh-admin"}
    )
    assert resp.status_code == 401
    resp = client.post(
        f"/v1/agents/{body['agent_id']}/retire", headers={"x-admin-token": "custom-admin"}
    )
    assert resp.status_code == 200
    assert client.get(f"/v1/agents/{body['agent_id']}").json()["status"] == "retired"


def test_retire_rejects_foreign_token_and_unknown_agent(client: TestClient) -> None:
    body = _onboard(client)
    other = _onboard(client, name="other")
    resp = client.post(
        f"/v1/agents/{body['agent_id']}/retire",
        headers={"Authorization": f"Bearer {other['mesh_token']}"},
    )
    assert resp.status_code == 403
    resp = client.post("/v1/agents/nope/retire", headers={"x-admin-token": "mesh-admin"})
    assert resp.status_code == 404
    assert client.post(f"/v1/agents/{body['agent_id']}/retire").status_code == 401


def test_expired_token_is_invalid(tmp_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        registry_app, "STORE", RegistryStore(tmp_path / "expired", token_ttl_seconds=-1)
    )
    client = TestClient(registry_app.app)
    body = _onboard(client)
    verify = client.post("/v1/tokens/verify", json={"token": body["mesh_token"]}).json()
    assert verify["valid"] is False


def test_state_survives_restart(tmp_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry_app, "STORE", RegistryStore(tmp_path / "data"))
    client = TestClient(registry_app.app)
    body = _onboard(client, name="durable")

    # A fresh store instance over the same directory must see the same agents and
    # validate tokens minted before the "restart" (secret is persisted).
    monkeypatch.setattr(registry_app, "STORE", RegistryStore(tmp_path / "data"))
    client = TestClient(registry_app.app)
    verify = client.post("/v1/tokens/verify", json={"token": body["mesh_token"]}).json()
    assert verify["valid"] is True
    record = client.get(f"/v1/agents/{body['agent_id']}").json()
    assert record["name"] == "durable"
    assert client.get("/v1/stats").json() == {"active": 1, "retired": 0, "onboarded_total": 1}


def test_registry_json_has_no_raw_tokens_and_is_private(
    client: TestClient, store: RegistryStore
) -> None:
    body = _onboard(client, name="secret-holder")
    token = body["mesh_token"]
    text = store.path.read_text()
    assert token not in text
    payload = json.loads(text)
    entry = payload["tokens"][body["agent_id"]]
    assert "token" not in entry
    assert "expires_at" in entry
    assert stat.S_IMODE(store.path.stat().st_mode) == 0o600


def test_stats_and_healthz(client: TestClient) -> None:
    _onboard(client, name="a")
    b = _onboard(client, name="b")
    client.post(f"/v1/agents/{b['agent_id']}/retire", headers={"x-admin-token": "mesh-admin"})
    assert client.get("/v1/stats").json() == {"active": 1, "retired": 1, "onboarded_total": 2}
    assert client.get("/healthz").json() == {"status": "ok", "service": "mesh-registry"}
