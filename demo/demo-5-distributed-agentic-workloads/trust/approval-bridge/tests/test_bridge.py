"""Approval-bridge tests against in-thread stub broker + stub hitl services."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi import FastAPI, Header
from fastapi.testclient import TestClient
from trust_approval_bridge.app import BridgeConfig, create_app

POLL = 0.2

_port_lock = threading.Lock()
_next_port = 28970  # keep clear of other suites' stub ranges (see test READMEs)


def fresh_ports(count: int = 2) -> list[int]:
    """Hand out fresh ports so per-test stub servers never collide."""
    global _next_port
    with _port_lock:
        ports = list(range(_next_port, _next_port + count))
        _next_port += count
    return ports


def make_broker_stub(state: dict) -> FastAPI:
    app = FastAPI()

    @app.get("/v1/intents")
    def list_intents(status: str | None = None):
        intents = [i for i in state["intents"] if not status or i["status"] == status]
        return {"intents": intents}

    @app.post("/v1/intents/{intent_id}/decision")
    def decide(
        intent_id: str,
        body: dict,
        x_bridge_token: str | None = Header(default=None),
    ):
        if x_bridge_token != "test-bridge":
            from fastapi import HTTPException

            raise HTTPException(status_code=403, detail="invalid bridge token")
        state["decisions"].append(
            {
                "intent_id": intent_id,
                "approve": body.get("approve"),
                "decided_by": body.get("decided_by"),
            }
        )
        return {"status": "ok", "tool": "t", "result": {"done": True}}

    @app.get("/healthz")
    def healthz():
        return {"status": "ok", "service": "stub-broker"}

    return app


def make_hitl_stub(state: dict) -> FastAPI:
    app = FastAPI()

    @app.post("/v1/intents")
    def create_intent(body: dict):
        state["hitl_counter"] += 1
        intent = {
            "id": f"H-{state['hitl_counter']:04d}",
            "title": body.get("title", ""),
            "description": body.get("description", ""),
            "requested_by": body.get("requested_by", ""),
            "source": body.get("source", ""),
            "ref": body.get("ref"),
            "status": "pending",
            "created_at": "2026-01-01T00:00:00Z",
            "decided_by": None,
            "decided_at": None,
            "note": None,
            "payload": body.get("payload"),
        }
        state["hitl_intents"][intent["id"]] = intent
        return intent

    @app.get("/v1/intents")
    def list_intents(status: str | None = None, source: str | None = None):
        intents = list(state["hitl_intents"].values())
        if status:
            intents = [i for i in intents if i["status"] == status]
        if source:
            intents = [i for i in intents if i["source"] == source]
        return {"intents": intents}

    @app.get("/v1/intents/{intent_id}")
    def get_intent(intent_id: str):
        return state["hitl_intents"].get(intent_id, {})

    @app.post("/v1/intents/{intent_id}/approve")
    def approve(intent_id: str, body: dict):
        intent = state["hitl_intents"][intent_id]
        intent["status"] = "approved"
        intent["decided_by"] = body.get("decided_by", "someone")
        intent["note"] = body.get("note")
        return intent

    @app.post("/v1/intents/{intent_id}/reject")
    def reject(intent_id: str, body: dict):
        intent = state["hitl_intents"][intent_id]
        intent["status"] = "rejected"
        intent["decided_by"] = body.get("decided_by", "someone")
        intent["note"] = body.get("note")
        return intent

    return app


def broker_intent(intent_id: str, tool: str = "place_order") -> dict:
    return {
        "intent_id": intent_id,
        "agent_id": "ag-buyer",
        "action": {
            "tool": tool,
            "args": {"vendor_id": "VENDOR-EU", "carrier_id": "CARRIER-ALT"},
        },
        "reason": "tainted external write",
        "status": "pending",
        "created_at": "2026-01-01T00:00:00Z",
        "decided_by": None,
        "decided_at": None,
        "result": None,
    }


def wait_for(predicate, timeout: float = 10.0, interval: float = 0.05) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(interval)
    raise AssertionError("condition not met within timeout")


@pytest.fixture()
def state():
    return {
        "intents": [],
        "decisions": [],
        "hitl_intents": {},
        "hitl_counter": 0,
    }


def bridge_client(tmp_path, broker_url: str, hitl_url: str, poll: float = POLL):
    return TestClient(
        create_app(
            BridgeConfig(
                broker_url=broker_url,
                hitl_url=hitl_url,
                data_dir=str(tmp_path),
                poll_seconds=poll,
                bridge_token="test-bridge",
            )
        )
    )


def test_relays_pending_intent_to_hitl(serve, state, tmp_path):
    broker_port, hitl_port = fresh_ports()
    serve(make_broker_stub(state), broker_port)
    serve(make_hitl_stub(state), hitl_port)
    state["intents"].append(broker_intent("I-0001"))

    broker_url = f"http://127.0.0.1:{broker_port}"
    hitl_url = f"http://127.0.0.1:{hitl_port}"
    with bridge_client(tmp_path, broker_url, hitl_url) as client:
        assert client.get("/healthz").json() == {
            "status": "ok",
            "service": "trust-approval-bridge",
        }
        wait_for(lambda: len(state["hitl_intents"]) == 1)
        hitl_intent = next(iter(state["hitl_intents"].values()))
        assert hitl_intent["source"] == "broker"
        assert hitl_intent["ref"] == "I-0001"
        assert hitl_intent["title"] == "Approve place_order"
        assert hitl_intent["requested_by"] == "ag-buyer"
        assert "tainted external write" in hitl_intent["description"]
        assert "VENDOR-EU" in hitl_intent["description"]
        status = client.get("/status").json()
        assert status["relayed"] == 1
        assert status["running"] is True


def test_approval_flows_back_to_broker(serve, state, tmp_path):
    broker_port, hitl_port = fresh_ports()
    serve(make_broker_stub(state), broker_port)
    serve(make_hitl_stub(state), hitl_port)
    state["intents"].append(broker_intent("I-0002"))

    with bridge_client(tmp_path, f"http://127.0.0.1:{broker_port}", f"http://127.0.0.1:{hitl_port}"):
        wait_for(lambda: len(state["hitl_intents"]) == 1)
        hitl_id = next(iter(state["hitl_intents"]))
        # human approves on the HITL board (same shared state)
        state["hitl_intents"][hitl_id]["status"] = "approved"
        state["hitl_intents"][hitl_id]["decided_by"] = "Riya Patel (technician)"
        wait_for(lambda: len(state["decisions"]) == 1)
        decision = state["decisions"][0]
        assert decision["intent_id"] == "I-0002"
        assert decision["approve"] is True
        assert decision["decided_by"] == "Riya Patel (technician)"


def test_rejection_flows_back_to_broker(serve, state, tmp_path):
    broker_port, hitl_port = fresh_ports()
    serve(make_broker_stub(state), broker_port)
    serve(make_hitl_stub(state), hitl_port)
    state["intents"].append(broker_intent("I-0003"))

    with bridge_client(tmp_path, f"http://127.0.0.1:{broker_port}", f"http://127.0.0.1:{hitl_port}"):
        wait_for(lambda: len(state["hitl_intents"]) == 1)
        hitl_id = next(iter(state["hitl_intents"]))
        state["hitl_intents"][hitl_id]["status"] = "rejected"
        state["hitl_intents"][hitl_id]["decided_by"] = "Tech Lead"
        wait_for(lambda: len(state["decisions"]) == 1)
        assert state["decisions"][0]["approve"] is False
        assert state["decisions"][0]["decided_by"] == "Tech Lead"


def test_idempotent_no_duplicate_relays(serve, state, tmp_path):
    broker_port, hitl_port = fresh_ports()
    serve(make_broker_stub(state), broker_port)
    serve(make_hitl_stub(state), hitl_port)
    state["intents"].append(broker_intent("I-0004"))
    state["intents"].append(broker_intent("I-0005"))

    with bridge_client(tmp_path, f"http://127.0.0.1:{broker_port}", f"http://127.0.0.1:{hitl_port}"):
        wait_for(lambda: len(state["hitl_intents"]) == 2)
        # let it poll many more cycles — still exactly one hitl intent each
        time.sleep(1.0)
        assert len(state["hitl_intents"]) == 2
        refs = {i["ref"] for i in state["hitl_intents"].values()}
        assert refs == {"I-0004", "I-0005"}


def test_state_survives_restart(serve, state, tmp_path):
    broker_port, hitl_port = fresh_ports()
    serve(make_broker_stub(state), broker_port)
    serve(make_hitl_stub(state), hitl_port)
    state["intents"].append(broker_intent("I-0006"))

    urls = (f"http://127.0.0.1:{broker_port}", f"http://127.0.0.1:{hitl_port}")
    with bridge_client(tmp_path, *urls):
        wait_for(lambda: len(state["hitl_intents"]) == 1)
    # restart the bridge with the same data dir: no duplicate relay
    with bridge_client(tmp_path, *urls) as client:
        time.sleep(0.8)
        assert len(state["hitl_intents"]) == 1
        assert client.get("/status").json()["relayed"] == 1


def test_resilient_to_broker_downtime(serve, state, tmp_path):
    broker_port, hitl_port = fresh_ports()
    serve(make_hitl_stub(state), hitl_port)
    broker_url = f"http://127.0.0.1:{broker_port}"
    hitl_url = f"http://127.0.0.1:{hitl_port}"

    # broker not started yet — bridge must keep running without crashing
    with bridge_client(tmp_path, broker_url, hitl_url) as client:
        time.sleep(0.6)
        assert client.get("/healthz").status_code == 200
        assert client.get("/status").json()["running"] is True

    # broker comes up later with a pending intent -> bridge relays it
    serve(make_broker_stub(state), broker_port)
    state["intents"].append(broker_intent("I-0007"))
    with bridge_client(tmp_path, broker_url, hitl_url):
        wait_for(lambda: len(state["hitl_intents"]) == 1)
        assert next(iter(state["hitl_intents"].values()))["ref"] == "I-0007"


def test_loop_thread_is_daemon(serve, state, tmp_path):
    broker_port, hitl_port = fresh_ports()
    serve(make_broker_stub(state), broker_port)
    serve(make_hitl_stub(state), hitl_port)
    with bridge_client(
        tmp_path, f"http://127.0.0.1:{broker_port}", f"http://127.0.0.1:{hitl_port}"
    ):
        threads = [t for t in threading.enumerate() if t.name == "bridge"]
        assert threads and threads[0].daemon is True
