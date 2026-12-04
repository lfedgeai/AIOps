"""Offline tests for mesh-hitl (TestClient; CLI tests use an in-thread server)."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import threading
import time

import mesh_hitl.app as hitl_app
import pytest
import uvicorn
from fastapi.testclient import TestClient
from mesh_hitl.store import HitlStore


@pytest.fixture()
def board(tmp_path: str, monkeypatch: pytest.MonkeyPatch) -> TestClient:
    monkeypatch.setattr(hitl_app, "STORE", HitlStore(tmp_path / "data"))
    return TestClient(hitl_app.app)


def _create(client: TestClient, title: str = "Approve order ORD-1001?", **extra) -> dict:
    payload = {
        "title": title,
        "description": "VENDOR-EU + CARRIER-ALT, 472,100 USD",
        "requested_by": "buyer-agent",
        "source": "broker",
        "ref": "intent-42",
    }
    payload.update(extra)
    resp = client.post("/v1/intents", json=payload)
    assert resp.status_code == 201, resp.text
    return resp.json()


# --------------------------------------------------------------------- API


def test_create_assigns_sequential_ids(board: TestClient) -> None:
    first = _create(board)
    second = _create(board, title="Another decision")
    assert first["id"] == "H-0001"
    assert second["id"] == "H-0002"
    assert first["status"] == "pending"
    assert first["requested_by"] == "buyer-agent"
    assert first["source"] == "broker"
    assert first["created_at"]


def test_list_filters_and_order(board: TestClient) -> None:
    _create(board, title="First")
    _create(board, title="Second", source="agent")
    _create(board, title="Third")

    intents = board.get("/v1/intents").json()["intents"]
    assert [i["title"] for i in intents] == ["First", "Second", "Third"]  # newest last

    intents = board.get("/v1/intents", params={"source": "agent"}).json()["intents"]
    assert [i["title"] for i in intents] == ["Second"]

    _id = board.get("/v1/intents/H-0001").json()["id"]
    assert _id == "H-0001"
    assert board.get("/v1/intents/H-9999").status_code == 404


def test_approve_sets_decision_fields(board: TestClient) -> None:
    _create(board)
    resp = board.post(
        "/v1/intents/H-0001/approve",
        json={"decided_by": "Riya Patel (technician)", "note": "Go ahead"},
    )
    assert resp.status_code == 200
    decided = resp.json()
    assert decided["status"] == "approved"
    assert decided["decided_by"] == "Riya Patel (technician)"
    assert decided["decided_at"]
    assert decided["note"] == "Go ahead"

    assert board.get("/v1/intents", params={"status": "pending"}).json()["intents"] == []
    approved = board.get("/v1/intents", params={"status": "approved"}).json()["intents"]
    assert approved[0]["id"] == "H-0001"


def test_decisions_are_immutable(board: TestClient) -> None:
    _create(board)
    board.post("/v1/intents/H-0001/reject", json={"decided_by": "A"})
    assert board.post("/v1/intents/H-0001/approve", json={"decided_by": "B"}).status_code == 409
    assert board.post("/v1/intents/H-0001/reject", json={"decided_by": "C"}).status_code == 409
    intent = board.get("/v1/intents/H-0001").json()
    assert intent["status"] == "rejected"
    assert intent["decided_by"] == "A"  # first decision kept


def test_reject_and_unknown_intent(board: TestClient) -> None:
    _create(board)
    resp = board.post("/v1/intents/H-0001/reject", json={"decided_by": "Ops", "note": "bad batch"})
    assert resp.status_code == 200
    assert resp.json()["status"] == "rejected"
    assert board.post("/v1/intents/H-9999/approve", json={"decided_by": "X"}).status_code == 404


def test_decision_body_validation(board: TestClient) -> None:
    _create(board)
    assert board.post("/v1/intents/H-0001/approve", json={}).status_code == 422
    resp = board.post(
        "/v1/intents/H-0001/approve",
        content="not-json",
        headers={"content-type": "application/json"},
    )
    assert resp.status_code == 422


def test_state_survives_restart(tmp_path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hitl_app, "STORE", HitlStore(tmp_path / "data"))
    client = TestClient(hitl_app.app)
    _create(client)
    client.post("/v1/intents/H-0001/approve", json={"decided_by": "A"})

    monkeypatch.setattr(hitl_app, "STORE", HitlStore(tmp_path / "data"))  # "restart"
    client = TestClient(hitl_app.app)
    assert client.get("/v1/intents/H-0001").json()["status"] == "approved"
    fresh = _create(client, title="After restart")
    assert fresh["id"] == "H-0002"  # counter persisted too


# --------------------------------------------------------------------- HTML board


def test_html_board_lists_pending_with_forms(board: TestClient) -> None:
    _create(board, title="Approve order ORD-1001?")
    _create(board, title="Second question")
    board.post("/v1/intents/H-0002/approve", json={"decided_by": "A"})

    resp = board.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers["content-type"]
    body = resp.text
    assert "Approve order ORD-1001?" in body
    assert "Second question" not in body  # decided intents leave the board
    assert 'action="/v1/intents/H-0001/approve"' in body
    assert 'action="/v1/intents/H-0001/reject"' in body
    assert 'name="decided_by"' in body


def test_html_board_escapes_content(board: TestClient) -> None:
    _create(board, title="<script>alert(1)</script>")
    body = board.get("/").text
    assert "<script>" not in body
    assert "&lt;script&gt;" in body


def test_form_post_decides_and_redirects(board: TestClient) -> None:
    _create(board)
    resp = board.post(
        "/v1/intents/H-0001/approve",
        data={"decided_by": "Form Poster", "note": "via board"},
        follow_redirects=False,
    )
    assert resp.status_code == 303
    assert resp.headers["location"] == "/"
    intent = board.get("/v1/intents/H-0001").json()
    assert intent["status"] == "approved"
    assert intent["decided_by"] == "Form Poster"
    assert intent["note"] == "via board"


# --------------------------------------------------------------------- CLI


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture()
def server(tmp_path: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """Run the real hitl app on an ephemeral port; returns its base URL."""
    monkeypatch.setattr(hitl_app, "STORE", HitlStore(tmp_path / "data"))
    port = _free_port()
    config = uvicorn.Config(hitl_app.app, host="127.0.0.1", port=port, log_level="warning")
    server_ = uvicorn.Server(config)
    threading.Thread(target=server_.run, daemon=True).start()
    for _ in range(200):
        with socket.socket() as sock:
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return f"http://127.0.0.1:{port}"
        time.sleep(0.05)
    raise RuntimeError("hitl test server did not start")


def _run_cli(*args: str, url: str) -> subprocess.CompletedProcess:
    env = {**os.environ, "MESH_HITL_URL": url}
    return subprocess.run(
        [sys.executable, "-m", "mesh_hitl.cli", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_list_approve_and_errors(server: str) -> None:
    client = TestClient(hitl_app.app)  # same in-process store as the server
    _create(client, title="Approve order ORD-1001?")
    _create(client, title="Scrap all boards?")

    proc = _run_cli("list", url=server)
    assert proc.returncode == 0, proc.stderr
    assert "H-0001" in proc.stdout
    assert "Approve order ORD-1001?" in proc.stdout

    proc = _run_cli("list", "--status", "pending", "--source", "broker", url=server)
    assert proc.returncode == 0
    assert "H-0002" in proc.stdout

    proc = _run_cli(
        "approve", "H-0001", "--by", "Riya Patel (technician)", "--note", "ok", url=server
    )
    assert proc.returncode == 0, proc.stderr
    assert "H-0001 approved by Riya Patel (technician)" in proc.stdout

    proc = _run_cli("reject", "H-0002", "--by", "Ops Lead", url=server)
    assert proc.returncode == 0
    assert "H-0002 rejected by Ops Lead" in proc.stdout

    # decided intents are immutable — the CLI surfaces the API error
    proc = _run_cli("approve", "H-0001", "--by", "Someone Else", url=server)
    assert proc.returncode == 1
    assert "409" in proc.stderr

    # unknown intent
    proc = _run_cli("approve", "H-9999", "--by", "X", url=server)
    assert proc.returncode == 1


def test_cli_list_empty(server: str) -> None:
    proc = _run_cli("list", url=server)
    assert proc.returncode == 0
    assert proc.stdout.strip() == "no intents"
