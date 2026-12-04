"""mesh-state — state lifecycle and two-phase ownership transfer for the Agent Mesh.

Implements the mesh-state contract from docs/CONTRACTS.md (blueprint §5.2.1
state lifecycle tasks): **save / load / reset / delete / ownership transfer**.

- Each state key is one JSON document at ``SUPERBP_DATA_DIR/state/<safe-key>.json``
  (keys are restricted to ``[A-Za-z0-9:_-]`` — also safe filenames).
- ``save`` creates a doc owned by the caller (generation 1); the owner or a
  co-owner may overwrite (generation += 1); anyone else gets 403.
- ``load`` is open to any active mesh member; ``reset`` and ``delete`` are
  owner-only.
- **Ownership transfer** is two-phase with both parties authenticated: the owner
  requests (202 + pending_transfer), then acks are recorded per agent. The
  transfer completes when the new owner has acked **and**, if ``co_owners`` is
  non-empty, a majority of co_owners has acked. On completion the new owner
  takes over, ``co_owners`` is emptied, and the pending transfer is cleared.
- Every transition (save/reset/delete/transfer events) is appended to the
  hash-chained audit at ``SUPERBP_DATA_DIR/state-audit.jsonl``.

Run: ``python -m mesh_state.app`` (env: PORT, SUPERBP_DATA_DIR,
MESH_REGISTRY_URL — see README.md).
"""

from __future__ import annotations

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from superbp_common.config import load_service_settings
from superbp_common.schemas import (
    PendingTransfer,
    SaveStateRequest,
    StateDoc,
    TransferRequest,
    utcnow,
)
from superbp_common.telemetry import setup_telemetry

from .gateway import RegistryGateway
from .store import StateStore, valid_key

TRACER, METER = setup_telemetry("mesh-state")
SETTINGS = load_service_settings("mesh-state", 8102)

STORE = StateStore(SETTINGS.data_dir)
GATEWAY = RegistryGateway()

app = FastAPI(
    title="mesh-state",
    version="0.1.0",
    description="State lifecycle (save/load/reset/delete) and two-phase ownership transfer.",
)


def _require_agent(request: Request) -> str:
    """Authenticate via Bearer mesh token against the registry; returns agent_id."""
    auth = request.headers.get("authorization", "")
    if not auth.startswith("Bearer "):
        raise HTTPException(status_code=401, detail="missing bearer token")
    token = auth.removeprefix("Bearer ").strip()
    if not token:
        raise HTTPException(status_code=401, detail="missing bearer token")
    result = GATEWAY.verify_token(token)
    if not result.get("valid"):
        raise HTTPException(status_code=401, detail="invalid token")
    return str(result["agent_id"])


def _check_key(key: str) -> None:
    if not valid_key(key):
        raise HTTPException(status_code=400, detail="invalid key (allowed: [A-Za-z0-9:_-])")


def _audit(actor: str, action: str, decision: str, details: dict) -> None:
    STORE.audit.append(actor=actor, action=action, decision=decision, details=details)


@app.post("/v1/state/{key}/save", status_code=201, response_model=StateDoc)
def save(key: str, req: SaveStateRequest, request: Request) -> StateDoc:
    """Create or overwrite a state document; owner or co-owner only."""
    _check_key(key)
    caller = _require_agent(request)
    with STORE.lock:
        doc = STORE.load(key)
        if doc is None:
            doc = StateDoc(
                key=key,
                kind=req.kind,
                owner_agent_id=caller,
                co_owners=list(req.co_owners),
                generation=1,
                data=req.data,
                saved_at=utcnow(),
            )
            decision = "created"
        else:
            if caller != doc.owner_agent_id and caller not in doc.co_owners:
                raise HTTPException(
                    status_code=403, detail="only the owner or a co-owner may overwrite"
                )
            doc.kind = req.kind
            doc.data = req.data
            doc.co_owners = list(req.co_owners)
            doc.generation += 1
            doc.saved_at = utcnow()
            decision = "updated"
        STORE.save(doc)
        _audit(
            actor=caller,
            action="state.save",
            decision=decision,
            details={"key": key, "generation": doc.generation, "kind": doc.kind},
        )
    return doc


@app.get("/v1/state/{key}/load", response_model=StateDoc)
def load(key: str, request: Request) -> StateDoc:
    """Load a state document — reads are open to any active mesh member."""
    _check_key(key)
    _require_agent(request)
    with STORE.lock:
        doc = STORE.load(key)
    if doc is None:
        raise HTTPException(status_code=404, detail="unknown key")
    return doc


@app.post("/v1/state/{key}/reset", response_model=StateDoc)
def reset(key: str, request: Request) -> StateDoc:
    """Reset a document's data to {"reset": true} (owner only)."""
    _check_key(key)
    caller = _require_agent(request)
    with STORE.lock:
        doc = STORE.load(key)
        if doc is None:
            raise HTTPException(status_code=404, detail="unknown key")
        if caller != doc.owner_agent_id:
            raise HTTPException(status_code=403, detail="only the owner may reset")
        doc.data = {"reset": True}
        doc.generation += 1
        doc.saved_at = utcnow()
        STORE.save(doc)
        _audit(actor=caller, action="state.reset", decision="ok", details={"key": key})
    return doc


@app.delete("/v1/state/{key}")
def delete(key: str, request: Request) -> dict:
    """Delete a state document (owner only)."""
    _check_key(key)
    caller = _require_agent(request)
    with STORE.lock:
        doc = STORE.load(key)
        if doc is None:
            raise HTTPException(status_code=404, detail="unknown key")
        if caller != doc.owner_agent_id:
            raise HTTPException(status_code=403, detail="only the owner may delete")
        STORE.delete(key)
        _audit(actor=caller, action="state.delete", decision="ok", details={"key": key})
    return {"deleted": True}


@app.get("/v1/state")
def list_keys(prefix: str | None = None) -> dict:
    """List stored keys (optionally by prefix). No auth: only names are exposed."""
    return {"keys": STORE.keys(prefix)}


@app.post("/v1/state/{key}/ownership/transfer", status_code=202)
def transfer(key: str, req: TransferRequest, request: Request) -> dict:
    """Phase 1 of ownership transfer: owner requests, target must be active."""
    _check_key(key)
    caller = _require_agent(request)
    target = GATEWAY.get_agent(req.to_agent_id)  # HTTP call outside the store lock
    with STORE.lock:
        doc = STORE.load(key)
        if doc is None:
            raise HTTPException(status_code=404, detail="unknown key")
        if caller != doc.owner_agent_id:
            raise HTTPException(status_code=403, detail="only the owner may initiate a transfer")
        if target is None or target.status != "active":
            raise HTTPException(status_code=404, detail="transfer target unknown or not active")
        doc.pending_transfer = PendingTransfer(
            to_agent_id=req.to_agent_id, reason=req.reason, acks=[]
        )
        STORE.save(doc)
        _audit(
            actor=caller,
            action="state.transfer_requested",
            decision="ok",
            details={"key": key, "to_agent_id": req.to_agent_id, "reason": req.reason},
        )
        return {"pending_transfer": doc.pending_transfer.model_dump()}


@app.post("/v1/state/{key}/ownership/ack", response_model=StateDoc)
def ack(key: str, request: Request) -> StateDoc:
    """Phase 2 of ownership transfer: record an ack; completes on quorum.

    The new owner must ack, and when ``co_owners`` is non-empty a majority of the
    co_owners must ack too. On completion: owner becomes the target, co_owners
    are emptied, the pending transfer is cleared.
    """
    _check_key(key)
    caller = _require_agent(request)
    with STORE.lock:
        doc = STORE.load(key)
        if doc is None:
            raise HTTPException(status_code=404, detail="unknown key")
        pending = doc.pending_transfer
        if pending is None:
            raise HTTPException(status_code=409, detail="no pending transfer")
        if caller != pending.to_agent_id and caller not in doc.co_owners:
            raise HTTPException(status_code=403, detail="only the new owner or a co-owner may ack")
        if caller not in pending.acks:
            pending.acks.append(caller)
            STORE.save(doc)
            _audit(
                actor=caller,
                action="state.transfer_ack",
                decision="ok",
                details={
                    "key": key,
                    "to_agent_id": pending.to_agent_id,
                    "acks": list(pending.acks),
                },
            )
        co_owner_acks = [a for a in pending.acks if a in doc.co_owners]
        majority = len(co_owner_acks) * 2 > len(doc.co_owners) if doc.co_owners else True
        new_owner_acked = pending.to_agent_id in pending.acks
        if new_owner_acked and majority:
            doc.owner_agent_id = pending.to_agent_id
            doc.co_owners = []
            doc.pending_transfer = None
            STORE.save(doc)
            _audit(
                actor=caller,
                action="state.transfer_completed",
                decision="ok",
                details={
                    "key": key,
                    "owner_agent_id": doc.owner_agent_id,
                    "acks": list(pending.acks),
                },
            )
        return doc


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "service": "mesh-state"}


if __name__ == "__main__":
    uvicorn.run(app, host=SETTINGS.host, port=SETTINGS.port)
