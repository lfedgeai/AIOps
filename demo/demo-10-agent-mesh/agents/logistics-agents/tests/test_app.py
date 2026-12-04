"""Agent app tests: health, status, task endpoints, chat parsing, internal token."""

from __future__ import annotations

import stat
import time

import pytest
from fastapi.testclient import TestClient
from logistics_agents.app import create_app
from logistics_agents.runtime import AgentConfig

UNREACHABLE = "http://127.0.0.1:28999"


def make_client(tmp_path, role="buyer", **kwargs) -> TestClient:
    config = AgentConfig(
        role=role,
        name=f"{role}-test",
        data_dir=str(tmp_path),
        registry_url=UNREACHABLE,
        bus_url=UNREACHABLE,
        state_url=UNREACHABLE,
        broker_url=UNREACHABLE,
        llm_url=UNREACHABLE,
        require_airlock_signature=False,
        **kwargs,
    )
    return TestClient(create_app(config))


def wait_for_status(client: TestClient, task_id: str, timeout=10.0):
    deadline = time.monotonic() + timeout
    last = {}
    while time.monotonic() < deadline:
        last = client.get(f"/task/{task_id}").json()
        if last.get("status") in ("completed", "failed"):
            return last
        time.sleep(0.05)
    return last


def test_healthz_and_status(tmp_path):
    with make_client(tmp_path) as c:
        assert c.get("/healthz").json() == {
            "status": "ok",
            "service": "logistics-agent-buyer",
        }
        status = c.get("/status").json()
        assert status["role"] == "buyer"
        assert status["profile"] == "BUYER-1"
        assert status["org"] == ""
        assert status["tasks"]["created"] == 0


def test_vendor_and_carrier_have_no_task_routes(tmp_path):
    with make_client(tmp_path, role="vendor") as c:
        assert c.post("/task", json={"sku": "ELEC-1000", "quantity": 1,
                                     "destination": "Rotterdam"}).status_code == 404
        assert c.post("/chat", json={"message": "hi"}).status_code == 404
        assert c.get("/status").json()["profile"] == "VENDOR-EU"

    with make_client(tmp_path, role="carrier") as c:
        assert c.post("/task", json={"sku": "ELEC-1000", "quantity": 1,
                                     "destination": "Rotterdam"}).status_code == 404
        assert c.get("/status").json()["profile"] == "CARRIER-ALT"


def test_identity_file_is_private(tmp_path):
    with make_client(tmp_path) as c:
        runtime = c.app.state.runtime
        runtime._save_identity(
            {"private_key": "priv", "public_key": "pub", "mesh_token": "tok"}
        )
        path = runtime.keys_path
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert "priv" in path.read_text()


def test_invalid_role_rejected():
    with pytest.raises(ValueError):
        AgentConfig(role="diagnostics")


def test_task_endpoint_and_lifecycle(tmp_path):
    with make_client(tmp_path) as c:
        resp = c.post(
            "/task",
            json={
                "sku": "ELEC-1000",
                "quantity": 10000,
                "destination": "Rotterdam",
                "required_days": 21,
                "budget_usd": 500000,
                "incoterm": "DAP",
            },
        )
        assert resp.status_code == 202
        body = resp.json()
        assert body["status"] == "accepted"
        task_id = body["task_id"]
        assert task_id == "T-0001"
        # the task fails because the mesh is unreachable, but it reaches a
        # terminal state instead of hanging
        final = wait_for_status(c, task_id)
        assert final["status"] in ("failed", "completed")
        assert final["task_id"] == task_id


def test_task_counter_increments_and_persists(tmp_path):
    with make_client(tmp_path) as c:
        first = c.post(
            "/task",
            json={"sku": "ELEC-1000", "quantity": 1, "destination": "Rotterdam"},
        ).json()["task_id"]
        second = c.post(
            "/task",
            json={"sku": "ELEC-1000", "quantity": 2, "destination": "Rotterdam"},
        ).json()["task_id"]
        assert (first, second) == ("T-0001", "T-0002")
    with make_client(tmp_path) as c2:
        third = c2.post(
            "/task",
            json={"sku": "ELEC-1000", "quantity": 3, "destination": "Rotterdam"},
        ).json()["task_id"]
        assert third == "T-0003"


def test_chat_parses_logistics_task(tmp_path):
    with make_client(tmp_path) as c:
        resp = c.post(
            "/chat",
            json={
                "message": "Source 10,000 units of ELEC-1000 for Rotterdam "
                "within 21 days, budget $500,000, DAP.",
                "meta": {},
            },
        )
        assert resp.status_code == 202
        task_id = resp.json()["task_id"]
        final = wait_for_status(c, task_id)
        assert final["task_id"] == task_id


def test_chat_carries_airlock_ptc_envelope(tmp_path):
    envelope = {
        "sender_class": "human",
        "source": "airlock",
        "taint": False,
        "trust_label": "trusted",
        "provenance": [
            {"ts": "2026-11-13T00:00:00+00:00", "actor": "priya", "action": "airlock.accepted"}
        ],
        "issuer": "svc:airlock",
    }
    with make_client(tmp_path) as c:
        resp = c.post(
            "/chat",
            json={
                "message": "Source 10,000 units of ELEC-1000 for Rotterdam",
                "meta": {"ptc": envelope},
            },
        )
        assert resp.status_code == 202
        runtime = c.app.state.runtime
        task = runtime.tasks.get(resp.json()["task_id"])
        assert task["ptc"]["sender_class"] == "human"


def test_task_status_requires_internal_token_when_configured(tmp_path):
    with make_client(tmp_path, internal_token="internal-secret") as c:
        assert c.post(
            "/task",
            json={"sku": "ELEC-1000", "quantity": 1, "destination": "Rotterdam"},
        ).status_code == 403
        resp = c.post(
            "/task",
            json={"sku": "ELEC-1000", "quantity": 1, "destination": "Rotterdam"},
            headers={"X-Internal-Token": "internal-secret"},
        )
        assert resp.status_code == 202
        task_id = resp.json()["task_id"]
        assert c.get(f"/task/{task_id}").status_code == 403
        assert c.get(
            f"/task/{task_id}", headers={"X-Internal-Token": "internal-secret"}
        ).status_code == 200
