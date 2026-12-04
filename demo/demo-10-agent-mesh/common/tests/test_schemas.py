from superbp_common.schemas import (
    AgentRecord,
    PTCEnvelope,
    StateDoc,
    ToolResult,
    rung_at_least,
)


def test_agent_record_defaults():
    rec = AgentRecord(
        agent_id="a-1", name="buyer", role="buyer", public_key="cHVi"
    )
    assert rec.status.value == "active"
    assert rec.zone == "logistics-participants-core-systems"
    assert rec.trust_class == "member"
    assert rec.org == ""


def test_rung_ordering():
    assert rung_at_least("out_of_loop", "on_loop")
    assert rung_at_least("in_loop", "in_loop")
    assert not rung_at_least("recommend", "in_loop")
    assert not rung_at_least("in_loop", "on_loop")


def test_ptc_envelope_defaults_to_untrusted_external():
    env = PTCEnvelope(source="logistics-participants-core-systems")
    assert env.sender_class.value == "external"
    assert env.taint is False
    assert env.trust_label == "untrusted"
    assert env.org is None


def test_tool_result_serialization():
    res = ToolResult(status="require_approval", tool="place_order", intent_id="I-1")
    data = res.model_dump()
    assert data["status"] == "require_approval"
    assert data["intent_id"] == "I-1"
    assert data["result"] is None


def test_state_doc_pending_transfer_optional():
    doc = StateDoc(key="task:T-1", kind="task", owner_agent_id="a-1", data={})
    assert doc.pending_transfer is None
    assert doc.generation == 0
