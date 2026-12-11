"""mesh-bus — the secure agent-to-agent (A2A) message relay of the Agent Mesh.

Implements the mesh-bus contract from docs/CONTRACTS.md (blueprint §5.2.3):
every message is Ed25519-signed by the sender and verified against the sender's
registered public key; payloads are either point-to-point sealed (X25519
SealedBox to the recipient) or group-sealed with the bus's rotating epoch key.
**The bus can never read sealed payloads** — it only relays opaque ciphertext.

Message flow through ``POST /v1/send``:

1. Auth: either a bearer mesh token for a direct send, or ``X-Bus-Egress-Token``
   for the broker egress path. With ``BUS_REQUIRE_EGRESS=1``, direct sends are
   rejected and every publish must come through the broker.
2. ``from_agent`` must match the token's agent (direct path only). On the egress
   path the broker authenticated the originating agent and kept ``from_agent``
   as the originator.
3. sender must be a known, active agent — 403 otherwise
4. signature verified with the sender's registered public key (direct) or the
   named egress broker's registered public key (egress, ``X-Egress-Broker`` —
   the registry is the authority, one broker key per organisation) — 401 on
   failure
5. recipient checks: ``to_agent="*"`` only for ``mesh.*`` topics or
   ``task.completed``/``task.failed`` (403); specific recipients must exist and
   be active (404)
6. stale epochs: any sealed message with ``epoch < current - 1`` → 409
   ``stale_epoch`` (the previous epoch stays valid for one epoch of grace)
7. message-id dedup (LRU, 4096): replays return ``202 {"status": "duplicate"}``
8. delivery: append to per-agent inboxes (max 1000, drop-oldest); broadcasts fan
   out to every active agent except the sender

Run: ``python -m mesh_bus.app`` (env: PORT, MESH_REGISTRY_URL, KEY_TTL_SECONDS,
ADMIN_TOKEN, BUS_EGRESS_TOKEN, BUS_REQUIRE_EGRESS — see README.md).
"""

from __future__ import annotations

from datetime import UTC, datetime

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from superbp_common.config import (
    DEFAULT_BUS_EGRESS_TOKEN,
    env_bool,
    env_int,
    env_str,
    load_service_settings,
)
from superbp_common.crypto import constant_time_equals, verify_message
from superbp_common.schemas import KeyInfo, MeshMessage
from superbp_common.telemetry import setup_telemetry

from .gateway import RegistryGateway
from .state import BusState

TRACER, METER = setup_telemetry("mesh-bus")
SETTINGS = load_service_settings("mesh-bus", 8101)

STATE = BusState()  # first epoch key is generated here, at startup
GATEWAY = RegistryGateway()

BROADCAST_MSG_TYPES = {"task.completed", "task.failed", "mesh.announcement"}
MAX_MESSAGE_AGE_SECONDS = env_int("BUS_MAX_MESSAGE_AGE_SECONDS", 300)
EGRESS_TOKEN = env_str("BUS_EGRESS_TOKEN", DEFAULT_BUS_EGRESS_TOKEN)
REQUIRE_EGRESS = env_bool("BUS_REQUIRE_EGRESS", False)


def configure(
    *,
    egress_token: str | None = None,
    require_egress: bool | None = None,
) -> None:
    """Override module-level egress settings (used by embedded tests/deployments)."""
    global EGRESS_TOKEN, REQUIRE_EGRESS
    if egress_token is not None:
        EGRESS_TOKEN = egress_token
    if require_egress is not None:
        REQUIRE_EGRESS = require_egress


def _parse_ts(raw: str) -> datetime | None:
    try:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)

app = FastAPI(
    title="mesh-bus",
    version="0.1.0",
    description="Secure signed+encrypted agent-to-agent relay with epoch key rotation.",
)


def _bearer_token(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = auth.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(status_code=401, detail="missing bearer token")
    return token


def _require_agent(request: Request) -> dict:
    """Authenticate the caller via the registry; returns the verify result."""
    result = GATEWAY.verify_token(_bearer_token(request))
    if not result.get("valid"):
        raise HTTPException(status_code=401, detail="invalid token")
    return result


def _is_egress(request: Request) -> bool:
    """True when the request carries the broker egress credential."""
    token = request.headers.get("x-bus-egress-token")
    return bool(token) and constant_time_equals(token, EGRESS_TOKEN)


def _reject_bad_egress(request: Request) -> None:
    """A present but invalid egress token must not fall back to agent auth."""
    if request.headers.get("x-bus-egress-token") is not None and not _is_egress(request):
        raise HTTPException(status_code=401, detail="invalid egress token")


def _require_agent_or_egress(request: Request) -> None:
    """Allow an active agent or the authenticated broker (group-key fetch)."""
    _reject_bad_egress(request)
    if _is_egress(request):
        return
    _require_agent(request)


@app.post("/v1/send", status_code=202)
def send(msg: MeshMessage, request: Request) -> dict[str, str]:
    """Accept a signed A2A message for delivery (see module docstring)."""
    STATE.maybe_rotate()
    _reject_bad_egress(request)
    if _is_egress(request):
        # Broker egress path: the broker authenticated the originating agent and
        # signed the envelope with its own key. from_agent stays the originator.
        # The broker names itself (X-Egress-Broker) and the registry is the
        # authority for its key — one broker per organisation, many brokers.
        sender = GATEWAY.get_agent(msg.from_agent)
        if sender is None or sender.status != "active":
            raise HTTPException(status_code=403, detail="unknown or retired sender")
        broker_id = request.headers.get("x-egress-broker", "").strip()
        if not broker_id:
            raise HTTPException(status_code=401, detail="missing egress broker identity")
        broker_key = GATEWAY.broker_public_key(broker_id)
        if not broker_key:
            raise HTTPException(status_code=401, detail="unknown or inactive egress broker")
        signing_key = broker_key
    else:
        if REQUIRE_EGRESS:
            raise HTTPException(
                status_code=403,
                detail="direct publish disabled; use the broker egress",
            )
        caller = _require_agent(request)
        if msg.from_agent != caller.get("agent_id"):
            raise HTTPException(
                status_code=403, detail="from_agent does not match bearer token"
            )
        sender = GATEWAY.get_agent(msg.from_agent)
        if sender is None or sender.status != "active":
            raise HTTPException(status_code=403, detail="unknown or retired sender")
        signing_key = sender.public_key

    if not verify_message(signing_key, msg):
        with STATE.lock:
            STATE.stats.invalid_signature += 1
        raise HTTPException(status_code=401, detail="bad signature")

    ts = _parse_ts(msg.ts)
    if ts is None or abs((datetime.now(UTC) - ts).total_seconds()) > MAX_MESSAGE_AGE_SECONDS:
        raise HTTPException(status_code=409, detail="stale_message")

    # Task data must be encrypted end-to-end (p2p or group-sealed). The bus
    # cannot inspect the ciphertext, but it can refuse an unsealed task message.
    if msg.msg_type.startswith("task.") and msg.sealed is None:
        raise HTTPException(status_code=422, detail="task messages must be sealed")

    if msg.to_agent == "*":
        if msg.msg_type not in BROADCAST_MSG_TYPES:
            raise HTTPException(
                status_code=403,
                detail=f"broadcast not allowed for msg_type {msg.msg_type!r}",
            )
        recipients = [a for a in GATEWAY.list_active_agents() if a.agent_id != msg.from_agent]
    else:
        recipient = GATEWAY.get_agent(msg.to_agent)
        if recipient is None or recipient.status != "active":
            raise HTTPException(status_code=404, detail="unknown or retired recipient")
        recipients = [recipient]

    if msg.sealed is not None and msg.epoch < STATE.epoch - 1:
        raise HTTPException(status_code=409, detail="stale_epoch")

    with STATE.lock:
        if not STATE.dedup.add(msg.id):
            STATE.stats.duplicates_dropped += 1
            return {"status": "duplicate"}
        for recipient in recipients:
            STATE.enqueue(recipient.agent_id, msg)
        STATE.stats.sent += 1
        STATE.stats.delivered += len(recipients)
    return {"status": "delivered"}


@app.get("/v1/inbox/{agent_id}")
def inbox(agent_id: str, request: Request, peek: int = 0) -> dict:
    """Drain an agent's inbox in delivery order; ``?peek=1`` keeps the messages."""
    caller = _require_agent(request)
    if caller.get("agent_id") != agent_id:
        raise HTTPException(status_code=403, detail="inbox belongs to another agent")
    with STATE.lock:
        queue = STATE.inboxes.get(agent_id)
        messages = list(queue) if queue else []
        if queue is not None and not peek:
            queue.clear()
    return {"messages": [m.model_dump() for m in messages]}


@app.get("/v1/keys/current", response_model=KeyInfo)
def current_key(request: Request) -> KeyInfo:
    """Current epoch group key (plus the grace-period previous key) — only for
    authenticated active agents or the broker egress."""
    _require_agent_or_egress(request)
    STATE.maybe_rotate()
    key = STATE.current_key
    prev = STATE.previous_key
    return KeyInfo(
        epoch=key.epoch,
        key_b64=key.key_b64,
        expires_at=key.expires_at,
        previous_epoch=prev.epoch if prev else None,
        previous_key_b64=prev.key_b64 if prev else None,
    )


@app.post("/v1/keys/rotate")
def rotate_keys(request: Request) -> dict:
    """Rotate the epoch key (admin only): increments the epoch, previous key
    stays valid for one more epoch."""
    admin = request.headers.get("x-admin-token")
    if admin is None or not constant_time_equals(admin, env_str("ADMIN_TOKEN", "mesh-admin")):
        raise HTTPException(status_code=401, detail="invalid admin token")
    key = STATE.rotate()
    return {"epoch": key.epoch, "expires_at": key.expires_at}


@app.get("/v1/stats")
def stats() -> dict[str, int]:
    STATE.maybe_rotate()
    return STATE.stats_snapshot()


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "mesh-bus"}


if __name__ == "__main__":
    uvicorn.run(app, host=SETTINGS.host, port=SETTINGS.port)
