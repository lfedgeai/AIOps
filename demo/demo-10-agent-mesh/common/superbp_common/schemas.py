"""Pydantic v2 models for every cross-service contract.

This module IS the contract in docs/CONTRACTS.md — services must import these models
rather than redeclaring them. Timestamps are RFC 3339 UTC strings via utcnow().
"""

from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


def utcnow() -> str:
    """Current UTC time as an RFC 3339 string."""
    return datetime.now(UTC).isoformat()


def new_id() -> str:
    return str(uuid4())


class AgentStatus(StrEnum):
    active = "active"
    retired = "retired"


class Rung(StrEnum):
    """GAL autonomy ladder: recommend < in_loop < on_loop < out_of_loop."""

    recommend = "recommend"
    in_loop = "in_loop"
    on_loop = "on_loop"
    out_of_loop = "out_of_loop"


RUNG_ORDER: dict[str, int] = {
    Rung.recommend.value: 0,
    Rung.in_loop.value: 1,
    Rung.on_loop.value: 2,
    Rung.out_of_loop.value: 3,
}


def rung_at_least(current: str, required: str) -> bool:
    return RUNG_ORDER.get(current, 0) >= RUNG_ORDER[required]


class ToolCallStatus(StrEnum):
    ok = "ok"
    denied = "denied"
    require_approval = "require_approval"
    error = "error"


class IntentStatus(StrEnum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"
    executed = "executed"
    failed = "failed"


class HitlStatus(StrEnum):
    pending = "pending"
    approved = "approved"
    rejected = "rejected"


class SenderClass(StrEnum):
    internal = "internal"
    external = "external"
    agent = "agent"
    human = "human"


# ---------------------------------------------------------------- registry


class OnboardRequest(BaseModel):
    name: str
    role: str
    capabilities: list[str] = Field(default_factory=list)
    public_key: str  # base64 Ed25519 public key
    owner: str = "mesh"
    org: str = ""
    zone: str = "logistics-participants-core-systems"
    enrollment_secret: str | None = None


class AgentRecord(BaseModel):
    agent_id: str
    name: str
    role: str
    capabilities: list[str] = Field(default_factory=list)
    public_key: str
    trust_class: str = "member"
    status: AgentStatus = AgentStatus.active
    owner: str = "mesh"
    org: str = ""
    zone: str = "logistics-participants-core-systems"
    created_at: str = Field(default_factory=utcnow)
    last_heartbeat: str | None = None


class OnboardResponse(BaseModel):
    agent_id: str
    mesh_token: str
    token_expires_at: str


class HeartbeatRequest(BaseModel):
    status_hint: str | None = None
    workload: str | None = None


class TokenVerifyResponse(BaseModel):
    valid: bool
    agent_id: str | None = None
    name: str | None = None
    status: str | None = None


# ---------------------------------------------------------------- bus


class MeshMessage(BaseModel):
    """A2A message. Exactly one of payload (plaintext) / sealed (encrypted) must be
    set. sig is the Ed25519 signature over the canonical JSON of all other fields,
    made by the originating agent on the direct path or by the broker on the egress
    path."""

    id: str = Field(default_factory=new_id)
    ts: str = Field(default_factory=utcnow)
    epoch: int = 0
    from_agent: str
    to_agent: str  # agent_id or "*"
    topic: str = "mesh.task"
    msg_type: str
    nonce: str = Field(default_factory=new_id)
    payload: dict[str, Any] | None = None
    sealed: str | None = None
    sig: str | None = None

    @model_validator(mode="after")
    def _payload_xor_sealed(self) -> MeshMessage:
        if (self.payload is None) == (self.sealed is None):
            raise ValueError("exactly one of payload/sealed must be set")
        return self


class KeyInfo(BaseModel):
    epoch: int
    key_b64: str
    expires_at: str
    # the previous epoch's key stays valid for one epoch of grace; agents cache it so
    # they can decode group-sealed messages that were sealed just before a rotation
    previous_epoch: int | None = None
    previous_key_b64: str | None = None


class BusPublishRequest(BaseModel):
    """Agent request to publish through the broker egress (broker builds the envelope)."""

    to_agent: str  # agent_id or "*"
    msg_type: str
    topic: str = "mesh.task"
    payload: dict[str, Any] = Field(default_factory=dict)
    seal: str = "p2p"  # "p2p" | "group"


class BusPublishResponse(BaseModel):
    """Result of a broker-mediated bus publish."""

    status: str
    message_id: str
    epoch: int
    redactions: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------- PTC / GAL / broker


class ProvenanceEntry(BaseModel):
    ts: str
    actor: str
    action: str
    detail: str | None = None


class PTCEnvelope(BaseModel):
    """PTC — Provenance & Trust Context.

    Travels with data across agent and tool boundaries; ``taint=True`` marks data
    that originated outside the trust boundary. ``issuer`` is the Ed25519 identity
    (an agent_id, or ``svc:broker``) that signed the envelope; ``signature`` is
    the base64 signature over the canonical JSON of every other field. ``org`` is
    the organisation the issuer claims; the broker treats the registry as the
    authority and taints a session when the claim differs.
    """

    sender_class: SenderClass = SenderClass.external
    source: str
    taint: bool = False
    trust_label: str = "untrusted"
    provenance: list[ProvenanceEntry] = Field(default_factory=list)
    issuer: str | None = None
    org: str | None = None
    signature: str | None = None
    ts: str = Field(default_factory=utcnow)


class ToolCall(BaseModel):
    """A broker tool call.

    ``session_token`` is the broker-issued task-session capability. It is the
    authoritative taint context for writes. ``session_id`` remains for audit and
    for ad-hoc read-only sessions.
    """

    session_id: str | None = None
    session_token: str | None = None
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)
    ptc_envelopes: list[PTCEnvelope] = Field(default_factory=list)

    @model_validator(mode="after")
    def _session_required(self) -> ToolCall:
        if not self.session_id and not self.session_token:
            raise ValueError("one of session_id / session_token is required")
        return self


class TaskSessionRequest(BaseModel):
    task_id: str
    ttl_seconds: int | None = None


class TaskSessionResponse(BaseModel):
    session_id: str
    session_token: str
    expires_at: str


class SessionGrantRequest(BaseModel):
    """Owner-agent request to its broker: authorise helper orgs for a session."""

    orgs: list[str] = Field(default_factory=list)
    tools: list[str] = Field(default_factory=list)


class SessionGrant(BaseModel):
    """Cross-organisation read authorisation issued by the task owner's broker.

    Signed (Ed25519) by the owner broker's key and delivered to the helper
    organisation's broker through the airlock control relay. A helper broker
    accepts a tool call under a grant only from agents of the audience org and
    only for tools on the allowlist. Grants never authorise writes.
    """

    grant_id: str
    session_id: str
    task_id: str
    owner_org: str
    owner_broker_id: str
    audience_org: str
    audience_broker_id: str
    allowed_tools: list[str] = Field(default_factory=list)
    issued_at: str = Field(default_factory=utcnow)
    expires_at: str = ""
    signature: str = ""


class ReadReceipt(BaseModel):
    """Signed proof of a helper broker's read, addressed to the owner broker.

    Signed (Ed25519) by the helper broker's key and delivered to the owner
    organisation's broker through the airlock control relay. The owner broker
    taints the task session when ``data_org`` differs from its own org.
    """

    receipt_id: str
    grant_id: str
    session_id: str
    task_id: str
    owner_org: str
    owner_broker_id: str
    caller_org: str
    caller_broker_id: str
    data_org: str
    tool: str
    result_hash: str
    issued_at: str = Field(default_factory=utcnow)
    signature: str = ""


class ControlRelayRequest(BaseModel):
    """Local broker -> own airlock: relay a control message to a peer org.

    The airlock signs the relay hop with its key; the receiving organisation's
    airlock authenticates the relay, applies the service-profile gates, and
    forwards to its local broker with its own signature. Brokers never dial
    brokers or foreign airlocks.
    """

    destination_org: str
    kind: str  # "grant" | "receipt"
    message: dict = Field(default_factory=dict)


class ToolResult(BaseModel):
    status: ToolCallStatus
    tool: str
    result: Any = None
    reason: str | None = None
    intent_id: str | None = None
    ptc: PTCEnvelope | None = None
    audit_seq: int | None = None


class GALGrant(BaseModel):
    agent_id: str
    action_class: str
    rung: Rung = Rung.in_loop
    issued_at: str = Field(default_factory=utcnow)
    expires_at: str | None = None
    evidence: list[str] = Field(default_factory=list)
    maker: str = "system"
    checker: str = "system"
    signature: str = ""


class GrantEscalateRequest(BaseModel):
    action_class: str
    to_rung: Rung
    maker: str
    checker: str
    evidence: list[str] = Field(default_factory=list)


class GrantDemoteRequest(BaseModel):
    action_class: str
    to_rung: Rung | None = None
    reason: str = "auto"


class IntentAction(BaseModel):
    tool: str
    args: dict[str, Any] = Field(default_factory=dict)


class Intent(BaseModel):
    intent_id: str
    agent_id: str
    action: IntentAction
    reason: str
    status: IntentStatus = IntentStatus.pending
    created_at: str = Field(default_factory=utcnow)
    decided_by: str | None = None
    decided_at: str | None = None
    result: Any = None


# ---------------------------------------------------------------- state


class SaveStateRequest(BaseModel):
    kind: str = "task"
    data: dict[str, Any] = Field(default_factory=dict)
    co_owners: list[str] = Field(default_factory=list)


class PendingTransfer(BaseModel):
    to_agent_id: str
    reason: str | None = None
    requested_at: str = Field(default_factory=utcnow)
    acks: list[str] = Field(default_factory=list)


class StateDoc(BaseModel):
    key: str
    kind: str
    owner_agent_id: str
    co_owners: list[str] = Field(default_factory=list)
    generation: int = 0
    data: dict[str, Any] = Field(default_factory=dict)
    saved_at: str = Field(default_factory=utcnow)
    pending_transfer: PendingTransfer | None = None


class TransferRequest(BaseModel):
    to_agent_id: str
    reason: str | None = None


# ---------------------------------------------------------------- HITL


class HitlCreateRequest(BaseModel):
    title: str
    description: str = ""
    requested_by: str
    source: str
    ref: str | None = None
    payload: dict[str, Any] | None = None


class HitlDecisionRequest(BaseModel):
    decided_by: str
    note: str | None = None


class HitlIntent(BaseModel):
    id: str
    title: str
    description: str = ""
    requested_by: str
    source: str
    ref: str | None = None
    status: HitlStatus = HitlStatus.pending
    created_at: str = Field(default_factory=utcnow)
    decided_by: str | None = None
    decided_at: str | None = None
    note: str | None = None
    payload: dict[str, Any] | None = None


# ---------------------------------------------------------------- audit


class AuditRecord(BaseModel):
    seq: int
    ts: str
    actor: str
    action: str
    decision: str
    details: dict[str, Any] = Field(default_factory=dict)
    prev_hash: str
    hash: str = ""


# ---------------------------------------------------------------- airlock / agents


class AirlockChatRequest(BaseModel):
    message: str
    meta: dict[str, Any] = Field(default_factory=dict)


class AirlockChatResponse(BaseModel):
    reply: Any = None
    airlock: dict[str, Any] = Field(default_factory=dict)


class LogisticsTaskRequest(BaseModel):
    """Structured sourcing task accepted by the buyer agent."""

    sku: str
    quantity: int = Field(gt=0)
    destination: str
    required_days: int = Field(default=21, gt=0)
    budget_usd: float = Field(default=500000.0, gt=0)
    incoterm: str = "DAP"
    notes: str | None = None


class AgentTaskStatus(BaseModel):
    task_id: str
    status: str  # accepted | running | awaiting_approval | completed | failed
    result: dict[str, Any] | None = None
