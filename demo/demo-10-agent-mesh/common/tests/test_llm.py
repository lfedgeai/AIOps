import json

import httpx
import pytest
from superbp_common.crypto import (
    generate_keypair,
    open_sealed,
    verify_message,
)
from superbp_common.llm import LLMClient, LLMError
from superbp_common.mesh_client import BusClient
from superbp_common.schemas import MeshMessage, OnboardRequest, ToolCall


def test_chat_with_fallback_when_gateway_unreachable():
    client = LLMClient(base_url="http://127.0.0.1:1", model="stub-1", timeout=0.5)
    messages = [{"role": "user", "content": "narrate"}]
    assert (
        client.chat_with_fallback(messages, fallback="deterministic narration")
        == "deterministic narration"
    )


def test_chat_raises_llm_error_when_unreachable():
    client = LLMClient(base_url="http://127.0.0.1:1", model="stub-1", timeout=0.5)
    with pytest.raises(LLMError):
        client.chat([{"role": "user", "content": "hi"}])


def test_onboard_request_shape():
    req = OnboardRequest(
        name="vendor-eu",
        role="vendor",
        capabilities=["vendor-rfq"],
        public_key="cHVi",
    )
    body = req.model_dump()
    assert body["name"] == "vendor-eu"
    assert body["capabilities"] == ["vendor-rfq"]
    assert body["public_key"] == "cHVi"
    assert "enrollment_secret" in body


def test_tool_call_body_shape():
    call = ToolCall(
        session_id="s-1",
        session_token="task-token",
        tool="place_order",
        args={"vendor_id": "VENDOR-EU", "carrier_id": "CARRIER-ALT"},
        ptc_envelopes=[
            {"sender_class": "external", "source": "vendor", "taint": True,
             "trust_label": "untrusted"}
        ],
    )
    body = call.model_dump()
    assert body["session_id"] == "s-1"
    assert body["session_token"] == "task-token"
    assert body["tool"] == "place_order"
    assert body["ptc_envelopes"][0]["taint"] is True


def test_bus_build_and_send_p2p_roundtrip(monkeypatch):
    priv_a, pub_a = generate_keypair()
    priv_b, pub_b = generate_keypair()
    sent = {}

    def fake_post(url, json=None, headers=None, timeout=None):
        sent["url"] = url
        sent["json"] = json
        return httpx.Response(202, json={"status": "delivered"})

    class FakeRegistry:
        def get_agent(self, agent_id):
            class R:
                public_key = pub_b

            return R()

    monkeypatch.setattr(httpx, "post", fake_post)
    bus = BusClient(
        "http://bus",
        agent_id="agent-a",
        token="v1.agent-a.x",
        private_key_b64=priv_a,
        registry=FakeRegistry(),
    )
    bus.build_and_send(
        to_agent="agent-b",
        msg_type="task.request",
        payload={"task_id": "T-0001", "sku": "ELEC-1000"},
        seal="p2p",
    )
    assert sent["url"] == "http://bus/v1/send"
    posted = MeshMessage.model_validate(sent["json"])
    assert posted.sealed is not None and posted.payload is None
    assert posted.sig
    # signature verifies with the sender's registered public key
    assert verify_message(pub_a, posted)
    # the recipient can open the sealed payload with its private key
    decoded = json.loads(open_sealed(priv_b, posted.sealed))
    assert decoded["sku"] == "ELEC-1000"
