"""HTTP clients for mesh control-plane services and the trust broker.

All clients are synchronous (httpx) with short timeouts; they are safe to call from
FastAPI handlers and background threads. Methods mirror docs/CONTRACTS.md exactly.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
from nacl.exceptions import CryptoError

from .crypto import canonical_json, group_open, group_seal, open_sealed, seal_to_agent, sign_message
from .schemas import (
    AgentRecord,
    BusPublishRequest,
    BusPublishResponse,
    GALGrant,
    HitlIntent,
    Intent,
    MeshMessage,
    OnboardRequest,
    OnboardResponse,
    PTCEnvelope,
    StateDoc,
    ToolResult,
)

DEFAULT_TIMEOUT = 10.0


class MeshError(Exception):
    """Peer service returned an error or was unreachable."""


def _raise_for(resp: httpx.Response) -> httpx.Response:
    if resp.status_code >= 400:
        try:
            detail = resp.json()
        except ValueError:
            detail = resp.text
        raise MeshError(f"HTTP {resp.status_code}: {detail}")
    return resp


# ---------------------------------------------------------------- registry


class MeshRegistryClient:
    def __init__(self, base_url: str, timeout: float = DEFAULT_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def onboard(self, req: OnboardRequest) -> OnboardResponse:
        resp = httpx.post(
            f"{self.base_url}/v1/agents/onboard", json=req.model_dump(), timeout=self.timeout
        )
        return OnboardResponse.model_validate(_raise_for(resp).json())

    def heartbeat(self, agent_id: str, token: str, status_hint: str | None = None) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/agents/{agent_id}/heartbeat",
            json={"status_hint": status_hint},
            headers={"Authorization": f"Bearer {token}"},
            timeout=self.timeout,
        )
        return _raise_for(resp).json()

    def list_agents(
        self,
        capability: str | None = None,
        status: str | None = "active",
        role: str | None = None,
        org: str | None = None,
    ) -> list[AgentRecord]:
        params: dict[str, str] = {}
        if capability:
            params["capability"] = capability
        if status:
            params["status"] = status
        if role:
            params["role"] = role
        if org:
            params["org"] = org
        resp = httpx.get(f"{self.base_url}/v1/agents", params=params, timeout=self.timeout)
        return [AgentRecord.model_validate(a) for a in _raise_for(resp).json()["agents"]]

    def get_agent(self, agent_id: str) -> AgentRecord | None:
        resp = httpx.get(f"{self.base_url}/v1/agents/{agent_id}", timeout=self.timeout)
        if resp.status_code == 404:
            return None
        return AgentRecord.model_validate(_raise_for(resp).json())

    def retire(self, agent_id: str, token: str) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/agents/{agent_id}/retire",
            headers={"Authorization": f"Bearer {token}"},
            timeout=self.timeout,
        )
        return _raise_for(resp).json()

    def verify_token(self, token: str) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/tokens/verify", json={"token": token}, timeout=self.timeout
        )
        return _raise_for(resp).json()

    def stats(self) -> dict:
        resp = httpx.get(f"{self.base_url}/v1/stats", timeout=self.timeout)
        return _raise_for(resp).json()


class RelayRegistryClient:
    """Registry access forwarded by the agent's organisation broker.

    Sandboxed agents can only reach their org airlock and org broker, so every
    registry call (onboarding, token verification, discovery, heartbeats) is
    relayed by the broker, which authenticates the caller and rejects
    foreign-org agents. The broker is therefore inside the agent's trust
    boundary for registry traffic — it already verifies the agent's bearer
    token on every call. Surface mirrors ``MeshRegistryClient``.
    """

    def __init__(self, broker_base_url: str, timeout: float = DEFAULT_TIMEOUT):
        self.base_url = broker_base_url.rstrip("/")
        self.timeout = timeout
        # set once the runtime has onboarded; authenticated relays require it
        self.token: str | None = None

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def set_token(self, token: str | None) -> None:
        self.token = token

    def onboard(self, req: OnboardRequest) -> OnboardResponse:
        resp = httpx.post(
            f"{self.base_url}/v1/relay/onboard", json=req.model_dump(), timeout=self.timeout
        )
        return OnboardResponse.model_validate(_raise_for(resp).json())

    def verify_token(self, token: str) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/relay/tokens/verify",
            json={"token": token},
            timeout=self.timeout,
        )
        return _raise_for(resp).json()

    def heartbeat(self, agent_id: str, token: str, status_hint: str | None = None) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/relay/heartbeat",
            json={"status_hint": status_hint, "agent_id": agent_id},
            headers={"Authorization": f"Bearer {token}"},
            timeout=self.timeout,
        )
        return _raise_for(resp).json()

    def list_agents(
        self,
        capability: str | None = None,
        status: str | None = "active",
        role: str | None = None,
        org: str | None = None,
    ) -> list[AgentRecord]:
        params: dict[str, str] = {}
        if capability:
            params["capability"] = capability
        if status:
            params["status"] = status
        if role:
            params["role"] = role
        if org:
            params["org"] = org
        resp = httpx.get(
            f"{self.base_url}/v1/relay/agents",
            params=params,
            headers=self._headers(),
            timeout=self.timeout,
        )
        return [AgentRecord.model_validate(a) for a in _raise_for(resp).json()["agents"]]

    def get_agent(self, agent_id: str) -> AgentRecord | None:
        resp = httpx.get(
            f"{self.base_url}/v1/relay/agents/{agent_id}",
            headers=self._headers(),
            timeout=self.timeout,
        )
        if resp.status_code == 404:
            return None
        return AgentRecord.model_validate(_raise_for(resp).json())


# ---------------------------------------------------------------- bus


class BusClient:
    """Mesh bus client for one agent.

    Sends go through the broker egress when ``egress_url`` is set: the agent
    hands the broker a plaintext publish request, and the broker applies policy,
    redacts, seals, signs, and relays. Without ``egress_url`` the client keeps
    the legacy direct path (build, sign, seal, POST to the bus) for tests and
    local tooling.

    Inbox polling and group-key fetches stay direct so the agent can decode
    inbound messages and broadcasts.
    """

    def __init__(
        self,
        base_url: str,
        agent_id: str,
        token: str,
        private_key_b64: str,
        registry: MeshRegistryClient | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        egress_url: str | None = None,
        relay_url: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.agent_id = agent_id
        self.token = token
        self.private_key_b64 = private_key_b64
        self.registry = registry
        self.timeout = timeout
        self.egress_url = egress_url.rstrip("/") if egress_url else None
        # When relay_url is set (sandboxed agents), inbox polling and group-key
        # fetches are forwarded by the org broker instead of dialling the bus.
        self.relay_url = relay_url.rstrip("/") if relay_url else None
        self._group_keys: dict[int, str] = {}
        self._epoch_cache: int | None = None

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"}

    def _fetch_group_key(self) -> dict:
        info = self.current_group_key()
        self._group_keys[int(info["epoch"])] = info["key_b64"]
        if info.get("previous_key_b64") and info.get("previous_epoch") is not None:
            # keep the grace-period key so pre-rotation broadcasts stay decodable
            self._group_keys.setdefault(int(info["previous_epoch"]), info["previous_key_b64"])
        self._epoch_cache = int(info["epoch"])
        return info

    def _cached_group_key(self) -> dict:
        if self._epoch_cache is None or self._epoch_cache not in self._group_keys:
            return self._fetch_group_key()
        return {"epoch": self._epoch_cache, "key_b64": self._group_keys[self._epoch_cache]}

    def send_message(self, msg: MeshMessage) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/send",
            json=msg.model_dump(),
            headers=self._headers(),
            timeout=self.timeout,
        )
        return _raise_for(resp).json()

    def _publish_via_broker(
        self,
        to_agent: str,
        msg_type: str,
        payload: dict[str, Any] | None,
        topic: str,
        seal: str,
    ) -> BusPublishResponse:
        """Hand a plaintext publish request to the broker egress."""
        if not self.egress_url:
            raise MeshError("broker egress URL is not configured")
        request = BusPublishRequest(
            to_agent=to_agent,
            msg_type=msg_type,
            topic=topic,
            payload=payload or {},
            seal="group" if to_agent == "*" else seal,
        )
        resp = httpx.post(
            f"{self.egress_url}/v1/bus/send",
            json=request.model_dump(),
            headers=self._headers(),
            timeout=self.timeout,
        )
        return BusPublishResponse.model_validate(_raise_for(resp).json())

    def build_and_send(
        self,
        to_agent: str,
        msg_type: str,
        payload: dict[str, Any] | None = None,
        topic: str = "mesh.task",
        epoch: int | None = None,
        seal: str = "p2p",  # "p2p" | "group" | "none"
        recipient_public_key: str | None = None,
    ) -> MeshMessage | BusPublishResponse:
        """Send a message.

        With ``egress_url`` set, the broker applies policy, redacts, seals, and
        signs the message before relaying it to the bus. Without it, the client
        keeps the direct build/sign/seal path for tests and local tooling.
        """
        if self.egress_url:
            return self._publish_via_broker(to_agent, msg_type, payload, topic, seal)

        last_error: MeshError | None = None
        for attempt in range(2):
            sealed: str | None = None
            plaintext: dict[str, Any] | None = None
            used_epoch = epoch if epoch is not None else 0
            if seal == "p2p":
                pubkey = recipient_public_key
                if pubkey is None:
                    if self.registry is None:
                        raise MeshError("p2p sealing requires a registry client or explicit key")
                    record = self.registry.get_agent(to_agent)
                    if record is None:
                        raise MeshError(f"unknown recipient {to_agent}")
                    pubkey = record.public_key
                sealed = seal_to_agent(pubkey, canonical_json(payload or {}))
                if epoch is None and self._epoch_cache is not None:
                    used_epoch = self._epoch_cache
            elif seal == "group":
                # always seal with a FRESH key fetch: a cached key from an earlier
                # epoch would still deliver (grace window) but be undecodable by
                # agents that only ever saw the newer key
                info = self._fetch_group_key()
                if epoch is not None:
                    used_epoch = epoch
                    key = self._group_keys.get(epoch, info["key_b64"])
                else:
                    used_epoch = info["epoch"]
                    key = info["key_b64"]
                sealed = group_seal(key, canonical_json(payload or {}))
            else:
                plaintext = payload or {}

            msg = MeshMessage(
                epoch=used_epoch,
                from_agent=self.agent_id,
                to_agent=to_agent,
                topic=topic,
                msg_type=msg_type,
                payload=plaintext,
                sealed=sealed,
            )
            sign_message(self.private_key_b64, msg)
            try:
                self.send_message(msg)
                return msg
            except MeshError as exc:
                last_error = exc
                if attempt == 0 and "stale_epoch" in str(exc):
                    self._epoch_cache = None  # force a fresh fetch on the retry
                    continue
                raise
        raise last_error or MeshError("send failed")

    def poll_inbox(self, peek: bool = False) -> list[MeshMessage]:
        params = {"peek": "1"} if peek else {}
        if self.relay_url:
            resp = httpx.get(
                f"{self.relay_url}/v1/relay/inbox",
                params=params,
                headers=self._headers(),
                timeout=self.timeout,
            )
        else:
            resp = httpx.get(
                f"{self.base_url}/v1/inbox/{self.agent_id}",
                params=params,
                headers=self._headers(),
                timeout=self.timeout,
            )
        return [MeshMessage.model_validate(m) for m in _raise_for(resp).json()["messages"]]

    def current_group_key(self) -> dict:
        if self.relay_url:
            resp = httpx.get(
                f"{self.relay_url}/v1/relay/bus/keys/current",
                headers=self._headers(),
                timeout=self.timeout,
            )
        else:
            resp = httpx.get(
                f"{self.base_url}/v1/keys/current", headers=self._headers(), timeout=self.timeout
            )
        info = _raise_for(resp).json()
        # every fetch teaches us the current key — keep the per-epoch cache warm
        self._group_keys[int(info["epoch"])] = info["key_b64"]
        self._epoch_cache = int(info["epoch"])
        return info

    def rotate_keys(self, admin_token: str) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/keys/rotate",
            headers={"X-Admin-Token": admin_token},
            timeout=self.timeout,
        )
        return _raise_for(resp).json()

    def stats(self) -> dict:
        resp = httpx.get(f"{self.base_url}/v1/stats", timeout=self.timeout)
        return _raise_for(resp).json()

    def decode_payload(self, msg: MeshMessage, group_key_b64: str | None = None) -> dict:
        """Decode a received message body: plaintext payload, p2p-sealed (our key), or
        group-sealed (epoch-specific key from the cache, then any cached key, then the
        current epoch key fetched from the bus)."""
        if msg.payload is not None:
            return msg.payload
        if msg.sealed is None:
            return {}
        try:
            return json.loads(open_sealed(self.private_key_b64, msg.sealed))
        except (ValueError, CryptoError):
            pass
        candidates: list[str] = []
        if group_key_b64:
            candidates.append(group_key_b64)
        if msg.epoch in self._group_keys:
            candidates.append(self._group_keys[msg.epoch])
        candidates.extend(self._group_keys.values())
        try:
            info = self._fetch_group_key()
            candidates.append(info["key_b64"])
        except MeshError:
            pass
        for key in dict.fromkeys(candidates):  # de-duplicated, order preserved
            try:
                return json.loads(group_open(key, msg.sealed))
            except (ValueError, CryptoError):
                continue
        raise MeshError("unable to decode sealed payload: no matching group key")


# ---------------------------------------------------------------- state


class StateClient:
    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        timeout: float = DEFAULT_TIMEOUT,
        relay_url: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        # When relay_url is set (sandboxed agents), save/load are forwarded by
        # the org broker instead of dialling mesh-state directly.
        self.relay_url = relay_url.rstrip("/") if relay_url else None

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def save(self, key: str, kind: str, data: dict, co_owners: list[str] | None = None) -> StateDoc:
        target = f"{self.relay_url}/v1/relay/state/{key}/save" if self.relay_url else (
            f"{self.base_url}/v1/state/{key}/save"
        )
        resp = httpx.post(
            target,
            json={"kind": kind, "data": data, "co_owners": co_owners or []},
            headers=self._headers(),
            timeout=self.timeout,
        )
        return StateDoc.model_validate(_raise_for(resp).json())

    def load(self, key: str) -> StateDoc | None:
        target = f"{self.relay_url}/v1/relay/state/{key}/load" if self.relay_url else (
            f"{self.base_url}/v1/state/{key}/load"
        )
        resp = httpx.get(target, headers=self._headers(), timeout=self.timeout)
        if resp.status_code == 404:
            return None
        return StateDoc.model_validate(_raise_for(resp).json())

    def reset(self, key: str) -> StateDoc:
        resp = httpx.post(
            f"{self.base_url}/v1/state/{key}/reset", headers=self._headers(), timeout=self.timeout
        )
        return StateDoc.model_validate(_raise_for(resp).json())

    def delete(self, key: str) -> dict:
        resp = httpx.delete(
            f"{self.base_url}/v1/state/{key}", headers=self._headers(), timeout=self.timeout
        )
        return _raise_for(resp).json()

    def transfer(self, key: str, to_agent_id: str, reason: str | None = None) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/state/{key}/ownership/transfer",
            json={"to_agent_id": to_agent_id, "reason": reason},
            headers=self._headers(),
            timeout=self.timeout,
        )
        return _raise_for(resp).json()

    def ack_transfer(self, key: str) -> StateDoc:
        resp = httpx.post(
            f"{self.base_url}/v1/state/{key}/ownership/ack",
            headers=self._headers(),
            timeout=self.timeout,
        )
        return StateDoc.model_validate(_raise_for(resp).json())

    def list_keys(self, prefix: str | None = None) -> list[str]:
        params = {"prefix": prefix} if prefix else {}
        resp = httpx.get(
            f"{self.base_url}/v1/state", params=params, timeout=self.timeout
        )
        return _raise_for(resp).json()["keys"]


# ---------------------------------------------------------------- HITL


class HitlClient:
    def __init__(self, base_url: str, timeout: float = DEFAULT_TIMEOUT):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def create_intent(
        self,
        title: str,
        description: str,
        requested_by: str,
        source: str,
        ref: str | None = None,
        payload: dict | None = None,
    ) -> HitlIntent:
        resp = httpx.post(
            f"{self.base_url}/v1/intents",
            json={
                "title": title,
                "description": description,
                "requested_by": requested_by,
                "source": source,
                "ref": ref,
                "payload": payload,
            },
            timeout=self.timeout,
        )
        return HitlIntent.model_validate(_raise_for(resp).json())

    def list_intents(
        self, status: str | None = None, source: str | None = None
    ) -> list[HitlIntent]:
        params: dict[str, str] = {}
        if status:
            params["status"] = status
        if source:
            params["source"] = source
        resp = httpx.get(f"{self.base_url}/v1/intents", params=params, timeout=self.timeout)
        return [HitlIntent.model_validate(i) for i in _raise_for(resp).json()["intents"]]

    def get_intent(self, intent_id: str) -> HitlIntent | None:
        resp = httpx.get(f"{self.base_url}/v1/intents/{intent_id}", timeout=self.timeout)
        if resp.status_code == 404:
            return None
        return HitlIntent.model_validate(_raise_for(resp).json())

    def approve(self, intent_id: str, decided_by: str, note: str | None = None) -> HitlIntent:
        resp = httpx.post(
            f"{self.base_url}/v1/intents/{intent_id}/approve",
            json={"decided_by": decided_by, "note": note},
            timeout=self.timeout,
        )
        return HitlIntent.model_validate(_raise_for(resp).json())

    def reject(self, intent_id: str, decided_by: str, note: str | None = None) -> HitlIntent:
        resp = httpx.post(
            f"{self.base_url}/v1/intents/{intent_id}/reject",
            json={"decided_by": decided_by, "note": note},
            timeout=self.timeout,
        )
        return HitlIntent.model_validate(_raise_for(resp).json())


# ---------------------------------------------------------------- broker


class BrokerClient:
    def __init__(
        self,
        base_url: str,
        token: str | None = None,
        timeout: float = 30.0,
        bridge_token: str = "",
    ):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self.bridge_token = bridge_token

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self.token}"} if self.token else {}

    def _bridge_headers(self) -> dict[str, str]:
        return {"X-Bridge-Token": self.bridge_token} if self.bridge_token else {}

    def create_task_session(self, task_id: str, ttl_seconds: int | None = None) -> dict:
        body: dict[str, Any] = {"task_id": task_id}
        if ttl_seconds is not None:
            body["ttl_seconds"] = ttl_seconds
        resp = httpx.post(
            f"{self.base_url}/v1/tasks/{task_id}/session",
            json=body,
            headers=self._headers(),
            timeout=self.timeout,
        )
        return _raise_for(resp).json()

    def issue_grants(
        self, task_id: str, orgs: list[str], tools: list[str]
    ) -> list[dict]:
        """Ask the org broker to authorise helper orgs for a task session.

        The owner broker signs one ``SessionGrant`` per helper organisation and
        delivers it through the airlock control relay. Returns per-org delivery
        results: ``{org, grant_id, delivered, detail?}``.
        """
        resp = httpx.post(
            f"{self.base_url}/v1/tasks/{task_id}/grants",
            json={"orgs": orgs, "tools": tools},
            headers=self._headers(),
            timeout=self.timeout,
        )
        return _raise_for(resp).json()["grants"]

    def call(
        self,
        session_id: str | None,
        tool: str,
        args: dict[str, Any],
        ptc_envelopes: list[PTCEnvelope] | None = None,
        session_token: str | None = None,
    ) -> ToolResult:
        body: dict[str, Any] = {
            "tool": tool,
            "args": args,
            "ptc_envelopes": [e.model_dump() for e in (ptc_envelopes or [])],
        }
        if session_id:
            body["session_id"] = session_id
        if session_token:
            body["session_token"] = session_token
        resp = httpx.post(
            f"{self.base_url}/v1/call", json=body, headers=self._headers(), timeout=self.timeout
        )
        return ToolResult.model_validate(_raise_for(resp).json())

    def get_intent(self, intent_id: str) -> Intent | None:
        resp = httpx.get(f"{self.base_url}/v1/intents/{intent_id}", timeout=self.timeout)
        if resp.status_code == 404:
            return None
        return Intent.model_validate(_raise_for(resp).json())

    def list_intents(self, status: str | None = None) -> list[Intent]:
        params = {"status": status} if status else {}
        resp = httpx.get(f"{self.base_url}/v1/intents", params=params, timeout=self.timeout)
        return [Intent.model_validate(i) for i in _raise_for(resp).json()["intents"]]

    def decide_intent(
        self, intent_id: str, approve: bool, decided_by: str, note: str | None = None
    ) -> ToolResult:
        resp = httpx.post(
            f"{self.base_url}/v1/intents/{intent_id}/decision",
            json={"approve": approve, "decided_by": decided_by, "note": note},
            headers=self._bridge_headers(),
            timeout=self.timeout,
        )
        return ToolResult.model_validate(_raise_for(resp).json())

    def audit_checkpoint(self) -> dict:
        resp = httpx.get(
            f"{self.base_url}/v1/audit/checkpoint", timeout=self.timeout
        )
        return _raise_for(resp).json()

    def reset_session(self, session_id: str) -> dict:
        resp = httpx.post(
            f"{self.base_url}/v1/sessions/{session_id}/reset",
            headers=self._headers(),
            timeout=self.timeout,
        )
        return _raise_for(resp).json()

    def list_grants(self, agent_id: str) -> list[GALGrant]:
        resp = httpx.get(f"{self.base_url}/v1/grants/{agent_id}", timeout=self.timeout)
        return [GALGrant.model_validate(g) for g in _raise_for(resp).json()["grants"]]

    def escalate(
        self,
        agent_id: str,
        action_class: str,
        to_rung: str,
        maker: str,
        checker: str,
        evidence: list[str] | None = None,
    ) -> GALGrant:
        resp = httpx.post(
            f"{self.base_url}/v1/grants/{agent_id}/escalate",
            json={
                "action_class": action_class,
                "to_rung": to_rung,
                "maker": maker,
                "checker": checker,
                "evidence": evidence or [],
            },
            timeout=self.timeout,
        )
        return GALGrant.model_validate(_raise_for(resp).json())

    def audit(self, limit: int | None = None) -> list[dict]:
        params = {"limit": limit} if limit else {}
        resp = httpx.get(f"{self.base_url}/v1/audit", params=params, timeout=self.timeout)
        return _raise_for(resp).json()["records"]

    def audit_verify(self) -> dict:
        resp = httpx.get(f"{self.base_url}/v1/audit/verify", timeout=self.timeout)
        return _raise_for(resp).json()

    def manifest(self) -> dict:
        resp = httpx.get(f"{self.base_url}/v1/manifest", timeout=self.timeout)
        return _raise_for(resp).json()
