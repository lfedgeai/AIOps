"""GAL broker core: policy decision point, grants, intents, sessions, audit chain.

The broker is the only component allowed to execute tools. Agents authenticate
with their mesh token (verified against the registry, cached 30 s); every call
is decided by the PDP matrix from docs/CONTRACTS.md:

    unknown tool                       -> denied
    read internal                      -> allow
    read external                      -> allow + taint the session (+ signed PTC)
    write, tainted session             -> require_approval (auto-demote after 3)
    write, untainted, rung >= threshold -> allow
    write, rung below threshold        -> require_approval
    external irreversible write
      without a task session           -> require_approval

Taint is broker-owned. A task owner creates a task session at task start and
shares its token with helpers; any external read by any holder taints the task
session. A caller-supplied ``session_id``, a fresh session, or a forged PTC
envelope cannot clear that state. Only an admin can reset a task session.

Every decision and grant change is appended to the hash-chained audit log.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from superbp_common.audit import HashChainAudit
from superbp_common.config import DEFAULT_BUS_EGRESS_TOKEN
from superbp_common.crypto import (
    GENESIS_HASH,
    canonical_json,
    generate_keypair,
    group_seal,
    seal_to_agent,
    sha256_hex,
    sign_bytes,
    sign_control,
    sign_message,
    sign_ptc,
    verify_control,
    verify_ptc,
)
from superbp_common.mcp_client import MCPClient, MCPError
from superbp_common.mesh_client import MeshError, MeshRegistryClient
from superbp_common.schemas import (
    RUNG_ORDER,
    BusPublishRequest,
    BusPublishResponse,
    ControlRelayRequest,
    GALGrant,
    GrantEscalateRequest,
    Intent,
    IntentAction,
    IntentStatus,
    MeshMessage,
    OnboardRequest,
    ProvenanceEntry,
    PTCEnvelope,
    ReadReceipt,
    Rung,
    SenderClass,
    SessionGrant,
    SessionGrantRequest,
    TaskSessionRequest,
    TaskSessionResponse,
    ToolCall,
    ToolResult,
    utcnow,
)
from superbp_common.storage import atomic_write_text

from .egress import (
    MAX_PAYLOAD_BYTES,
    EgressPolicyError,
    redact_payload,
    validate_publish,
)

logger = logging.getLogger("trust_broker")

# ---------------------------------------------------------------- manifest

TOOL_MANIFEST: dict[str, dict[str, Any]] = {
    "get_vendor_quotes": {
        "rw": "read",
        "scope": "external",
        "reversible": None,
        "action_class": "vendor-read",
        "description": "Read a vendor's inventory and structured quote.",
    },
    "get_carrier_quotes": {
        "rw": "read",
        "scope": "external",
        "reversible": None,
        "action_class": "logistics-read",
        "description": "Read a carrier's route, capacity, and freight quote.",
    },
    "get_port_status": {
        "rw": "read",
        "scope": "external",
        "reversible": None,
        "action_class": "logistics-read",
        "description": "Read port / corridor status.",
    },
    "search_trade_knowledge": {
        "rw": "read",
        "scope": "external",
        "reversible": None,
        "action_class": "trade-read",
        "description": "Search customs, Incoterms, and trade bulletins.",
    },
    "get_order": {
        "rw": "read",
        "scope": "external",
        "reversible": None,
        "action_class": "order-read",
        "description": "Read a procurement order by id.",
    },
    "place_order": {
        "rw": "write",
        "scope": "external",
        "reversible": False,
        "action_class": "order-write",
        "description": "Create a purchase order + shipment booking (IRREVERSIBLE).",
    },
    "mesh_status": {
        "rw": "read",
        "scope": "internal",
        "reversible": None,
        "action_class": "mesh-read",
        "description": "Read mesh registry stats (internal).",
    },
}

ALL_ACTION_CLASSES: list[str] = sorted({t["action_class"] for t in TOOL_MANIFEST.values()})

# Minimum rung for an UNTAINTED write, keyed by (scope, reversible).
WRITE_THRESHOLDS: dict[tuple[str, bool], str] = {
    ("internal", True): Rung.in_loop.value,
    ("internal", False): Rung.out_of_loop.value,
    ("external", True): Rung.on_loop.value,
    ("external", False): Rung.out_of_loop.value,
}

TAINT_ESCALATION_LIMIT = 3
DEFAULT_ADMIN_TOKEN = "mesh-admin"
DEFAULT_BRIDGE_TOKEN = "bridge-demo-token"
DEFAULT_BUS_URL = "http://127.0.0.1:8101"
DEFAULT_CONTROL_TOKEN = "control-demo-token"
BROKER_ISSUER = "svc:broker"
BUS_PUBLISH_TIMEOUT_SECONDS = 10.0
CONTROL_RELAY_TIMEOUT_SECONDS = 10.0
# Registry capabilities for a per-org broker service identity.
BROKER_ROLE_CAPABILITIES = ["bus-egress", "ptc-control"]
AIRLOCK_ROLE = "airlock"
BROKER_ROLE = "broker"

# Per-organisation toolsets (federated deployment: one broker per org). The
# broker only decides and executes the tools its organisation is the system of
# record for. "full" is the original combined set (tests, central mode).
BROKER_TOOLSETS: dict[str, frozenset[str]] = {
    "full": frozenset(TOOL_MANIFEST),
    "buyer": frozenset(
        {"place_order", "get_order", "get_port_status", "search_trade_knowledge", "mesh_status"}
    ),
    "vendor": frozenset({"get_vendor_quotes", "mesh_status"}),
    "carrier": frozenset({"get_carrier_quotes", "mesh_status"}),
}


def broker_toolset_names(toolset: str) -> frozenset[str]:
    """Resolve a toolset name to tool names; unknown names fail closed."""
    try:
        return BROKER_TOOLSETS[toolset]
    except KeyError as exc:
        raise ValueError(
            f"unknown BROKER_TOOLSET {toolset!r}; expected one of {sorted(BROKER_TOOLSETS)}"
        ) from exc


class RegistryUnavailable(Exception):
    """The registry could not be reached to verify a mesh token."""


class BrokerError(Exception):
    """Domain error raised by broker operations (mapped to HTTP 4xx)."""


def _atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, separators=(",", ":")))


def _parse_ts(raw: str | None) -> datetime | None:
    if not raw:
        return None
    try:
        ts = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def _step_down(rung: str) -> str:
    order = sorted(RUNG_ORDER.items(), key=lambda kv: kv[1])
    for i, (name, _rank) in enumerate(order):
        if name == rung:
            return order[max(0, i - 1)][0]
    return Rung.recommend.value


def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class BrokerConfig:
    """Explicit configuration so tests can construct isolated instances."""

    def __init__(
        self,
        registry_url: str = "http://127.0.0.1:8100",
        mcp_url: str = "http://127.0.0.1:8095",
        bus_url: str = DEFAULT_BUS_URL,
        state_url: str = "http://127.0.0.1:8102",
        data_dir: str | Path = "./data",
        admin_token: str = DEFAULT_ADMIN_TOKEN,
        bridge_token: str = DEFAULT_BRIDGE_TOKEN,
        mcp_service_token: str = "",
        bus_egress_token: str = DEFAULT_BUS_EGRESS_TOKEN,
        grant_ttl: int = 3600,
        task_session_ttl: int = 3600,
        token_cache_seconds: float = 30.0,
        org: str = "",
        name: str = "",
        airlock_url: str = "",
        control_token: str = DEFAULT_CONTROL_TOKEN,
        llm_url: str = "",
        llm_api_key: str = "",
        enrollment_secret: str | None = None,
        toolset: str = "full",
    ):
        self.registry_url = registry_url
        self.mcp_url = mcp_url
        self.bus_url = bus_url
        self.state_url = state_url
        self.data_dir = str(data_dir)
        self.admin_token = admin_token
        self.bridge_token = bridge_token
        self.mcp_service_token = mcp_service_token
        self.bus_egress_token = bus_egress_token
        self.grant_ttl = grant_ttl
        self.task_session_ttl = task_session_ttl
        self.token_cache_seconds = token_cache_seconds
        # federated deployment: this broker serves exactly one organisation
        self.org = org
        self.name = name or (f"broker-{org}" if org else "broker")
        # own-org airlock control relay (the ONLY cross-org egress path)
        self.airlock_url = airlock_url
        self.control_token = control_token
        # LLM gateway relay for sandboxed agents
        self.llm_url = llm_url
        self.llm_api_key = llm_api_key
        self.enrollment_secret = enrollment_secret
        self.toolset = toolset

    @classmethod
    def from_env(cls) -> BrokerConfig:
        from superbp_common.config import env_int, env_str, load_service_settings

        settings = load_service_settings("trust-broker", 8080)
        org = env_str("BROKER_ORG", "")
        return cls(
            registry_url=env_str("MESH_REGISTRY_URL", "http://127.0.0.1:8100"),
            mcp_url=env_str("MCP_TOOLS_URL", "http://127.0.0.1:8095"),
            bus_url=env_str("MESH_BUS_URL", DEFAULT_BUS_URL),
            state_url=env_str("MESH_STATE_URL", "http://127.0.0.1:8102"),
            data_dir=settings.data_dir,
            admin_token=env_str("ADMIN_TOKEN", DEFAULT_ADMIN_TOKEN),
            bridge_token=env_str("BRIDGE_TOKEN", DEFAULT_BRIDGE_TOKEN),
            mcp_service_token=env_str("MCP_TOOLS_TOKEN", ""),
            bus_egress_token=env_str("BUS_EGRESS_TOKEN", DEFAULT_BUS_EGRESS_TOKEN),
            grant_ttl=env_int("GRANT_TTL_SECONDS", 3600),
            task_session_ttl=env_int("TASK_SESSION_TTL_SECONDS", 3600),
            org=org,
            name=env_str("AGENT_NAME", f"broker-{org}" if org else "broker"),
            airlock_url=env_str("AIRLOCK_URL", ""),
            control_token=env_str("AIRLOCK_CONTROL_TOKEN", DEFAULT_CONTROL_TOKEN),
            llm_url=env_str("SUPERBP_LLM_URL", ""),
            llm_api_key=env_str("SUPERBP_LLM_API_KEY", ""),
            enrollment_secret=env_str("ENROLLMENT_SECRET", "") or None,
            toolset=env_str("BROKER_TOOLSET", "full"),
        )


class Broker:
    """All broker state and policy logic (thread-safe)."""

    def __init__(self, config: BrokerConfig):
        self.config = config
        self.data_dir = Path(config.data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.audit = HashChainAudit(self.data_dir / "broker-audit.jsonl")
        self.secret = self._load_or_create_secret()
        self.broker_agent_id: str | None = None
        self.mesh_token: str | None = None
        self.private_key, self.public_key = self._load_or_create_identity()
        self.registry = MeshRegistryClient(config.registry_url)
        self.mcp = MCPClient(config.mcp_url, service_token=config.mcp_service_token)
        self.tools = {
            name: info
            for name, info in TOOL_MANIFEST.items()
            if name in broker_toolset_names(config.toolset)
        }
        self._token_cache: dict[str, tuple[str, float]] = {}
        self._org_cache: dict[str, tuple[str, float]] = {}
        self.http = httpx.Client(timeout=CONTROL_RELAY_TIMEOUT_SECONDS)

        grants_path = self.data_dir / "grants.json"
        self.grants: dict[str, dict[str, dict]] = (
            json.loads(grants_path.read_text()) if grants_path.exists() else {}
        )
        intents_path = self.data_dir / "intents.json"
        raw = json.loads(intents_path.read_text()) if intents_path.exists() else {}
        self.intents: dict[str, dict] = raw.get("intents", {})
        self.intent_context: dict[str, dict] = raw.get("context", {})
        self.intent_counter: int = raw.get("counter", 0)
        sessions_path = self.data_dir / "sessions.json"
        self.sessions: dict[str, dict] = (
            json.loads(sessions_path.read_text()) if sessions_path.exists() else {}
        )
        task_sessions_path = self.data_dir / "task-sessions.json"
        self.task_sessions: dict[str, dict] = (
            json.loads(task_sessions_path.read_text())
            if task_sessions_path.exists()
            else {}
        )
        control_grants_path = self.data_dir / "control-grants.json"
        self.control_grants: dict[str, dict[str, dict]] = (
            json.loads(control_grants_path.read_text())
            if control_grants_path.exists()
            else {}
        )
        # registry service identity for this broker (role=broker, org=<own org>)
        self._ensure_onboarded()

    # ------------------------------------------------------------ persistence

    def _load_or_create_secret(self) -> str:
        path = self.data_dir / "broker-secret.txt"
        if path.exists():
            secret = path.read_text().strip()
            if secret:
                try:
                    path.chmod(0o600)
                except OSError:
                    pass
                return secret
        secret = secrets.token_hex(32)
        self._write_private(path, secret)
        return secret

    def _load_or_create_identity(self) -> tuple[str, str]:
        path = self.data_dir / "keys" / "broker.json"
        if path.exists():
            try:
                data = json.loads(path.read_text())
                if data.get("private_key") and data.get("public_key"):
                    try:
                        path.chmod(0o600)
                    except OSError:
                        pass
                    self.broker_agent_id = data.get("agent_id")
                    self.mesh_token = data.get("mesh_token")
                    return data["private_key"], data["public_key"]
            except (ValueError, OSError):
                logger.warning("could not read %s; rotating broker identity", path)
        private_key, public_key = generate_keypair()
        self._write_private(
            path,
            json.dumps(
                {"private_key": private_key, "public_key": public_key}
            ),
        )
        return private_key, public_key

    def _write_identity(self, private_key: str, public_key: str) -> None:
        self._write_private(
            self.data_dir / "keys" / "broker.json",
            json.dumps(
                {
                    "private_key": private_key,
                    "public_key": public_key,
                    "agent_id": self.broker_agent_id,
                    "mesh_token": self.mesh_token,
                }
            ),
        )

    def _ensure_onboarded(self) -> None:
        """Resume or create this broker's registry service identity (best effort).

        The federated topology has one broker per organisation. The registry is
        the authority for broker identities: airlocks and owner brokers verify
        session-grant / read-receipt signatures against the signing broker's
        registered public key, and the bus resolves the egress key the same way.
        """
        if self.broker_agent_id and self.mesh_token:
            try:
                info = self.registry.verify_token(self.mesh_token)
                if info.get("valid") and info.get("status") == "active":
                    return
            except (MeshError, httpx.HTTPError):
                logger.warning(
                    "registry unavailable; broker identity verification deferred"
                )
                return
        try:
            response = self.registry.onboard(
                OnboardRequest(
                    name=self.config.name,
                    role=BROKER_ROLE,
                    capabilities=list(BROKER_ROLE_CAPABILITIES),
                    public_key=self.public_key,
                    owner=self.config.org or "mesh",
                    org=self.config.org,
                    enrollment_secret=self.config.enrollment_secret,
                )
            )
        except (MeshError, httpx.HTTPError) as exc:
            logger.warning("broker onboarding failed (will retry on demand): %s", exc)
            return
        self.broker_agent_id = response.agent_id
        self.mesh_token = response.mesh_token
        self._write_identity(self.private_key, self.public_key)
        logger.info("broker onboarded as %s (org %s)", self.broker_agent_id, self.config.org)

    @property
    def issuer(self) -> str:
        """The issuer id stamped on this broker's envelopes and control models."""
        return self.broker_agent_id or (
            f"{BROKER_ISSUER}-{self.config.org}" if self.config.org else BROKER_ISSUER
        )

    @staticmethod
    def _write_private(path: Path, text: str) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            path.parent.chmod(0o700)
        except OSError:
            pass
        fd = os.open(
            path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)

    def _persist_grants(self) -> None:
        _atomic_write_json(self.data_dir / "grants.json", self.grants)

    def _persist_intents(self) -> None:
        _atomic_write_json(
            self.data_dir / "intents.json",
            {
                "counter": self.intent_counter,
                "intents": self.intents,
                "context": self.intent_context,
            },
        )

    def _persist_sessions(self) -> None:
        _atomic_write_json(self.data_dir / "sessions.json", self.sessions)
        _atomic_write_json(self.data_dir / "task-sessions.json", self.task_sessions)

    def _persist_control_grants(self) -> None:
        _atomic_write_json(self.data_dir / "control-grants.json", self.control_grants)

    def _sign_grant(self, grant: GALGrant) -> str:
        payload = canonical_json(grant.model_dump(exclude={"signature"}))
        return hmac.new(
            self.secret.encode("utf-8"), payload, hashlib.sha256
        ).hexdigest()

    def _grant_signature_valid(self, grant: GALGrant) -> bool:
        expected = self._sign_grant(grant)
        return hmac.compare_digest(expected, grant.signature)

    # ------------------------------------------------------------ identity / auth

    def identity(self) -> dict:
        return {
            "issuer": self.issuer,
            "public_key": self.public_key,
            "org": self.config.org,
            "toolset": self.config.toolset,
        }

    def _broker_public_key(self, broker_agent_id: str | None) -> str | None:
        """Resolve another broker's public key from the registry (role check).

        Only active records with role ``broker`` are accepted — the registry is
        the authority for which service identities may sign grants, receipts,
        and bus egress.
        """
        if not broker_agent_id:
            return None
        if broker_agent_id == self.issuer:
            return self.public_key
        try:
            record = self.registry.get_agent(broker_agent_id)
        except (MeshError, httpx.HTTPError):
            return None
        if record is None or record.status.value != "active" or record.role != BROKER_ROLE:
            return None
        return record.public_key

    def verify_token(self, token: str) -> str | None:
        """Resolve a mesh token to an agent_id via the registry (30s cache)."""
        now = time.monotonic()
        cached = self._token_cache.get(token)
        if cached and cached[1] > now:
            return cached[0]
        try:
            info = self.registry.verify_token(token)
        except (MeshError, httpx.HTTPError) as exc:
            raise RegistryUnavailable(str(exc)) from exc
        if info.get("valid") and info.get("status") == "active" and info.get("agent_id"):
            agent_id = str(info["agent_id"])
            self._token_cache[token] = (agent_id, now + self.config.token_cache_seconds)
            return agent_id
        return None

    def _issuer_public_key(self, issuer: str | None) -> str | None:
        if not issuer:
            return None
        if issuer == self.issuer:
            return self.public_key
        try:
            record = self.registry.get_agent(issuer)
        except (MeshError, httpx.HTTPError):
            return None
        if record is None or record.status.value != "active":
            return None
        return record.public_key

    def _agent_org(self, agent_id: str | None) -> str:
        """Resolve an agent's organisation from the registry (30s cache)."""
        if not agent_id:
            return ""
        now = time.monotonic()
        cached = self._org_cache.get(agent_id)
        if cached and cached[1] > now:
            return cached[0]
        try:
            record = self.registry.get_agent(agent_id)
        except (MeshError, httpx.HTTPError):
            return ""
        org = record.org if record is not None else ""
        self._org_cache[agent_id] = (org, now + self.config.token_cache_seconds)
        return org

    def agent_org(self, agent_id: str | None) -> str:
        """Public wrapper: the caller's organisation per the registry."""
        return self._agent_org(agent_id)

    def airlock_public_key(self, issuer: str | None) -> str | None:
        """Resolve an airlock's public key; only this org's own airlock is valid."""
        if not issuer:
            return None
        try:
            record = self.registry.get_agent(issuer)
        except (MeshError, httpx.HTTPError):
            return None
        if record is None or record.status.value != "active":
            return None
        if record.role != AIRLOCK_ROLE:
            return None
        if self.config.org and record.org != self.config.org:
            return None
        return record.public_key

    # ------------------------------------------------------------ bus egress

    def _bus_group_key(self) -> dict:
        """Fetch the current bus epoch key using the broker egress credential."""
        try:
            resp = httpx.get(
                f"{self.config.bus_url}/v1/keys/current",
                headers={"X-Bus-Egress-Token": self.config.bus_egress_token},
                timeout=BUS_PUBLISH_TIMEOUT_SECONDS,
            )
        except httpx.HTTPError as exc:
            raise MeshError(f"bus unavailable: {exc}") from exc
        if resp.status_code >= 400:
            raise MeshError(
                f"bus key fetch failed: HTTP {resp.status_code}: {resp.text}"
            )
        return resp.json()

    def _deny_publish(self, agent_id: str, req: BusPublishRequest, reason: str) -> None:
        self.audit.append(
            agent_id,
            "bus.publish",
            "denied",
            {
                "to_agent": req.to_agent,
                "msg_type": req.msg_type,
                "topic": req.topic,
                "reason": reason,
            },
        )

    def publish_bus_message(
        self, agent_id: str, req: BusPublishRequest
    ) -> BusPublishResponse:
        """Apply egress policy, redact, seal, sign, and relay one message to the bus.

        The broker is the only component with bus publish credentials. It signs
        the envelope with its own key and keeps ``from_agent`` as the originating
        agent, so delivery and reply correlation stay unchanged. The bus verifies
        the broker signature via the egress token, never a direct agent publish.
        """
        original = req.payload or {}
        original_size = len(canonical_json(original))
        if original_size > MAX_PAYLOAD_BYTES:
            reason = f"payload too large: {original_size} > {MAX_PAYLOAD_BYTES} bytes"
            self._deny_publish(agent_id, req, reason)
            raise BrokerError(reason)
        redacted, redactions = redact_payload(original)
        try:
            validate_publish(req.to_agent, req.msg_type, req.seal, redacted)
        except EgressPolicyError as exc:
            self._deny_publish(agent_id, req, str(exc))
            raise BrokerError(str(exc)) from exc

        recipient = None
        if req.to_agent != "*":
            try:
                recipient = self.registry.get_agent(req.to_agent)
            except (MeshError, httpx.HTTPError) as exc:
                raise MeshError(f"registry unavailable: {exc}") from exc
            if recipient is None or recipient.status.value != "active":
                reason = f"unknown or retired recipient: {req.to_agent}"
                self._deny_publish(agent_id, req, reason)
                raise BrokerError(reason)

        msg: MeshMessage | None = None
        status = "delivered"
        for attempt in range(2):
            key_info = self._bus_group_key()
            epoch = int(key_info.get("epoch") or 0)
            try:
                if req.seal == "group":
                    sealed = group_seal(key_info["key_b64"], canonical_json(redacted))
                else:
                    assert recipient is not None
                    sealed = seal_to_agent(
                        recipient.public_key, canonical_json(redacted)
                    )
            except (KeyError, ValueError) as exc:
                raise MeshError(f"bus key response is invalid: {exc}") from exc

            msg = MeshMessage(
                epoch=epoch,
                from_agent=agent_id,
                to_agent=req.to_agent,
                topic=req.topic,
                msg_type=req.msg_type,
                payload=None,
                sealed=sealed,
            )
            sign_message(self.private_key, msg)
            headers = {
                "X-Bus-Egress-Token": self.config.bus_egress_token,
                # name this broker for registry-based signature verification:
                # one broker per organisation, the bus resolves the key by id
                "X-Egress-Broker": self.issuer,
            }
            if not self.broker_agent_id:
                self._ensure_onboarded()
                headers["X-Egress-Broker"] = self.issuer
            try:
                resp = httpx.post(
                    f"{self.config.bus_url}/v1/send",
                    json=msg.model_dump(),
                    headers=headers,
                    timeout=BUS_PUBLISH_TIMEOUT_SECONDS,
                )
            except httpx.HTTPError as exc:
                raise MeshError(f"bus unavailable: {exc}") from exc
            if resp.status_code == 409 and "stale_epoch" in resp.text and attempt == 0:
                continue
            if resp.status_code >= 400:
                raise MeshError(
                    f"bus rejected message: HTTP {resp.status_code}: {resp.text}"
                )
            status = str(resp.json().get("status") or "delivered")
            break

        if msg is None:
            raise MeshError("bus publish failed")

        self.audit.append(
            agent_id,
            "bus.publish",
            "allow",
            {
                "to_agent": req.to_agent,
                "msg_type": req.msg_type,
                "topic": req.topic,
                "message_id": msg.id,
                "task_id": redacted.get("task_id"),
                "seal": req.seal,
                "redactions": redactions,
                "original_sha256": sha256_hex(canonical_json(original)),
                "published_sha256": sha256_hex(canonical_json(redacted)),
            },
        )
        return BusPublishResponse(
            status=status,
            message_id=msg.id,
            epoch=msg.epoch,
            redactions=redactions,
        )

    # ------------------------------------------------------------ grants

    def _grant(self, agent_id: str, action_class: str) -> GALGrant | None:
        raw = self.grants.get(agent_id, {}).get(action_class)
        return GALGrant.model_validate(raw) if raw else None

    def ensure_grants(self, agent_id: str) -> None:
        """Create in_loop grants for every action class the agent is missing."""
        with self.lock:
            existing = self.grants.setdefault(agent_id, {})
            missing = [ac for ac in ALL_ACTION_CLASSES if ac not in existing]
            if not missing:
                return
            for action_class in missing:
                grant = GALGrant(
                    agent_id=agent_id,
                    action_class=action_class,
                    rung=Rung.in_loop,
                    expires_at=self._expiry(),
                    maker="system",
                    checker="system",
                )
                grant.signature = self._sign_grant(grant)
                existing[action_class] = grant.model_dump()
            self._persist_grants()
            self.audit.append(
                agent_id,
                "grant.auto_create",
                "created",
                {"action_classes": missing, "rung": Rung.in_loop.value},
            )

    def _expiry(self) -> str:
        expires = datetime.now(UTC).timestamp() + self.config.grant_ttl
        return datetime.fromtimestamp(expires, UTC).isoformat()

    def _check_ttl(self, agent_id: str) -> None:
        """Expired grants reset to in_loop at call time (audited, re-signed)."""
        now = datetime.now(UTC)
        changed = False
        for action_class, raw in self.grants.get(agent_id, {}).items():
            grant = GALGrant.model_validate(raw)
            if not self._grant_signature_valid(grant):
                grant.rung = Rung.in_loop
                grant.issued_at = utcnow()
                grant.expires_at = self._expiry()
                grant.signature = self._sign_grant(grant)
                self.grants[agent_id][action_class] = grant.model_dump()
                self.audit.append(
                    agent_id,
                    "grant.integrity",
                    "demoted",
                    {"action_class": action_class, "to_rung": Rung.in_loop.value},
                )
                changed = True
                continue
            expires = _parse_ts(grant.expires_at)
            if expires is None or expires >= now:
                continue
            if grant.rung == Rung.in_loop:
                grant.expires_at = self._expiry()
                grant.signature = self._sign_grant(grant)
                raw["expires_at"] = grant.expires_at
                raw["signature"] = grant.signature
                continue
            demoted = Rung.in_loop
            grant.rung = demoted
            grant.issued_at = utcnow()
            grant.expires_at = self._expiry()
            grant.signature = self._sign_grant(grant)
            self.grants[agent_id][action_class] = grant.model_dump()
            self.audit.append(
                agent_id,
                "grant.ttl_reset",
                "demoted",
                {"action_class": action_class, "to_rung": demoted.value},
            )
            changed = True
        if changed:
            self._persist_grants()

    def get_grants(self, agent_id: str) -> list[GALGrant]:
        with self.lock:
            return [
                GALGrant.model_validate(raw)
                for raw in self.grants.get(agent_id, {}).values()
            ]

    def escalate(self, agent_id: str, req: GrantEscalateRequest) -> GALGrant:
        if req.maker == req.checker:
            raise BrokerError("maker must differ from checker (GAL ceremony requirement)")
        with self.lock:
            self.ensure_grants(agent_id)
            grant = self._grant(agent_id, req.action_class)
            if grant is None:
                raise BrokerError(f"unknown action class: {req.action_class}")
            grant.rung = req.to_rung
            grant.issued_at = utcnow()
            grant.expires_at = self._expiry()
            grant.maker = req.maker
            grant.checker = req.checker
            grant.evidence = req.evidence
            grant.signature = self._sign_grant(grant)
            self.grants[agent_id][req.action_class] = grant.model_dump()
            self._persist_grants()
            self.audit.append(
                agent_id,
                "grant.escalate",
                "escalated",
                {
                    "action_class": req.action_class,
                    "to_rung": req.to_rung.value,
                    "maker": req.maker,
                    "checker": req.checker,
                },
            )
            return grant

    def demote(
        self,
        agent_id: str,
        action_class: str,
        to_rung: str | None,
        reason: str,
        actor: str = "admin",
    ) -> GALGrant:
        with self.lock:
            grant = self._grant(agent_id, action_class)
            if grant is None:
                raise BrokerError(f"no grant for {agent_id}/{action_class}")
            target = to_rung or _step_down(grant.rung.value)
            if target == grant.rung.value and to_rung is None:
                return grant
            if RUNG_ORDER.get(target, 0) >= RUNG_ORDER.get(grant.rung.value, 0):
                raise BrokerError("demote must lower the rung")
            grant.rung = Rung(target)
            grant.issued_at = utcnow()
            grant.expires_at = self._expiry()
            grant.signature = self._sign_grant(grant)
            self.grants[agent_id][action_class] = grant.model_dump()
            self._persist_grants()
            self.audit.append(
                actor,
                "grant.demote",
                "demoted",
                {
                    "agent_id": agent_id,
                    "action_class": action_class,
                    "to_rung": target,
                    "reason": reason,
                },
            )
            return grant

    # ------------------------------------------------------------ task sessions

    def create_task_session(
        self, agent_id: str, req: TaskSessionRequest
    ) -> TaskSessionResponse:
        ttl = req.ttl_seconds or self.config.task_session_ttl
        token = secrets.token_urlsafe(32)
        session_id = f"S-{uuid4().hex[:12]}"
        expires_at = datetime.fromtimestamp(
            datetime.now(UTC).timestamp() + ttl, UTC
        ).isoformat()
        owner_org = self._agent_org(agent_id)
        with self.lock:
            self.task_sessions[_token_hash(token)] = {
                "session_id": session_id,
                "task_id": req.task_id,
                "owner_agent_id": agent_id,
                "owner_org": owner_org,
                "tainted": False,
                "taint_escalations": 0,
                "created_at": utcnow(),
                "expires_at": expires_at,
                # federated cross-org reads: grants issued to helper orgs and
                # the read receipts they return (the owner broker must see a
                # receipt for every grant before it decides a write)
                "grants": {},
                "receipts": [],
            }
            self._persist_sessions()
            self.audit.append(
                agent_id,
                "task_session.create",
                "created",
                {
                    "session_id": session_id,
                    "task_id": req.task_id,
                    "ttl": ttl,
                    "owner_org": owner_org,
                },
            )
        return TaskSessionResponse(
            session_id=session_id, session_token=token, expires_at=expires_at
        )

    def _resolve_session(self, agent_id: str, call: ToolCall) -> tuple[dict, bool]:
        """Return (session, is_task_session). Raises BrokerError on invalid/expired."""
        if call.session_token:
            raw = self.task_sessions.get(_token_hash(call.session_token))
            if raw is None:
                raise BrokerError("invalid task session token")
            expires = _parse_ts(raw.get("expires_at"))
            if expires is None or expires < datetime.now(UTC):
                raise BrokerError("task session expired")
            return raw, True
        session_id = call.session_id or "default"
        key = f"{agent_id}:{session_id}"
        raw = self.sessions.get(key)
        if raw is None:
            raw = {
                "session_id": session_id,
                "agent_id": agent_id,
                "tainted": False,
                "taint_escalations": 0,
            }
            self.sessions[key] = raw
        return raw, False

    def _taint(self, session: dict, reason: str) -> None:
        if session.get("tainted"):
            # Taint is monotonic, but every additional source is recorded:
            # the audit must show each boundary crossing (receipts AND
            # envelopes), not just the first one.
            self.audit.append(
                session.get("owner_agent_id") or session.get("agent_id") or "broker",
                "session.taint_source",
                "already_tainted",
                {
                    "session": session.get("session_id"),
                    "task_id": session.get("task_id"),
                    "reason": reason,
                },
            )
            return
        session["tainted"] = True
        self._persist_sessions()
        self.audit.append(
            session.get("owner_agent_id") or session.get("agent_id") or "broker",
            "session.taint",
            "tainted",
            {
                "session": session.get("session_id"),
                "task_id": session.get("task_id"),
                "reason": reason,
            },
        )

    # ------------------------------------------------------------ control plane
    #
    # Cross-organisation control flow (all of it transits airlocks; a broker
    # never dials another broker or a foreign airlock):
    #
    #   owner broker --(own airlock relay)--> helper org airlock --> helper broker
    #   helper broker --(own airlock relay)--> owner org airlock --> owner broker
    #
    # The owner broker issues signed SessionGrants; helper brokers execute
    # reads on their own organisation's systems and return signed ReadReceipts;
    # the owner broker owns the session, the taint state, and the write gate.

    def _task_session_by_id(self, session_id: str) -> dict | None:
        for raw in self.task_sessions.values():
            if raw.get("session_id") == session_id:
                return raw
        return None

    def _control_grant_for(self, session_id: str | None, org: str) -> dict | None:
        """The stored inbound session grant matching (session, caller org).

        Grants are stored per session keyed by the OWNER org; one session has
        one owner, so the match is on the grant's audience organisation.
        """
        if not session_id:
            return None
        for grant in (self.control_grants.get(session_id) or {}).values():
            if grant.get("audience_org") == org:
                return grant
        return None

    def _relay_control(self, destination_org: str, kind: str, message: dict) -> str:
        """Hand a control message to the OWN airlock for relay to a peer org.

        Returns "" on success or a human-readable failure reason. This is the
        only cross-org egress path from a broker.
        """
        if not self.config.airlock_url:
            return "no airlock control relay configured for this broker"
        if not self.broker_agent_id:
            self._ensure_onboarded()
        body = ControlRelayRequest(
            destination_org=destination_org, kind=kind, message=message
        ).model_dump()
        try:
            resp = self.http.post(
                f"{self.config.airlock_url.rstrip('/')}/v1/control/relay",
                json=body,
                headers={"X-Control-Token": self.config.control_token},
            )
        except httpx.HTTPError as exc:
            return f"airlock relay unreachable: {exc}"
        if resp.status_code >= 400:
            return f"airlock relay rejected: HTTP {resp.status_code}: {resp.text[:200]}"
        return ""

    def issue_grants(
        self, agent_id: str, task_id: str, req: SessionGrantRequest
    ) -> list[dict]:
        """Owner-only: sign and deliver session grants to helper organisations."""
        with self.lock:
            session = None
            for raw in self.task_sessions.values():
                if raw.get("task_id") == task_id:
                    session = raw
                    break
            if session is None:
                raise BrokerError(f"no task session for task {task_id}")
            if session.get("owner_agent_id") != agent_id:
                raise BrokerError("only the task owner may issue session grants")
            if not req.orgs:
                raise BrokerError("at least one helper organisation is required")

            unknown = [t for t in req.tools if t not in TOOL_MANIFEST]
            if unknown:
                raise BrokerError(f"unknown tools: {', '.join(unknown)}")

            results: list[dict] = []
            for org in req.orgs:
                if org == self.config.org:
                    results.append(
                        {"org": org, "delivered": False, "detail": "own organisation"}
                    )
                    continue
                try:
                    peers = self.registry.list_agents(
                        role=BROKER_ROLE, org=org, status="active"
                    )
                except (MeshError, httpx.HTTPError) as exc:
                    results.append({"org": org, "delivered": False, "detail": str(exc)})
                    continue
                if not peers:
                    results.append(
                        {"org": org, "delivered": False, "detail": "no active broker for org"}
                    )
                    continue
                audience = peers[0]
                expires_at = datetime.fromtimestamp(
                    datetime.now(UTC).timestamp() + self.config.grant_ttl, UTC
                ).isoformat()
                grant = SessionGrant(
                    grant_id=f"G-{uuid4().hex[:10]}",
                    session_id=session["session_id"],
                    task_id=task_id,
                    owner_org=self.config.org or session.get("owner_org") or "",
                    owner_broker_id=self.issuer,
                    audience_org=org,
                    audience_broker_id=audience.agent_id,
                    allowed_tools=list(req.tools),
                    issued_at=utcnow(),
                    expires_at=expires_at,
                )
                sign_control(self.private_key, grant)
                error = self._relay_control(org, "grant", grant.model_dump())
                entry = {
                    "org": org,
                    "grant_id": grant.grant_id,
                    "session_id": grant.session_id,
                    "delivered": not error,
                    "broker": audience.agent_id,
                }
                if error:
                    entry["detail"] = error
                session.setdefault("grants", {})[org] = {
                    "grant_id": grant.grant_id,
                    "tools": list(req.tools),
                    "broker": audience.agent_id,
                    "receipt": None,
                }
                results.append(entry)
            self._persist_sessions()
            for entry in results:
                self.audit.append(
                    agent_id,
                    "control.grant_issued",
                    "delivered" if entry.get("delivered") else "failed",
                    {
                        "task_id": task_id,
                        "session": session.get("session_id"),
                        "org": entry.get("org"),
                        "grant_id": entry.get("grant_id"),
                        "tools": req.tools,
                    },
                )
            return results

    def receive_control_grant(self, grant: SessionGrant) -> dict:
        """Store an inbound session grant delivered by the own-org airlock."""
        with self.lock:
            if grant.audience_org != self.config.org:
                raise BrokerError("session grant audience is not this organisation")
            if grant.audience_broker_id != self.issuer:
                raise BrokerError("session grant is addressed to a different broker")
            key = self._broker_public_key(grant.owner_broker_id)
            if key is None or not verify_control(key, grant):
                self.audit.append(
                    grant.owner_broker_id or "unknown",
                    "control.grant",
                    "rejected",
                    {"session": grant.session_id, "reason": "unverified issuer"},
                )
                raise BrokerError("unverified session grant (unknown or invalid issuer)")
            owner_org = self._agent_org(grant.owner_broker_id)
            if not owner_org or owner_org != grant.owner_org:
                raise BrokerError("session grant owner org mismatch")
            expires = _parse_ts(grant.expires_at)
            if expires is not None and expires < datetime.now(UTC):
                raise BrokerError("session grant expired")

            stored = (self.control_grants.get(grant.session_id) or {}).get(
                grant.owner_org
            )
            if stored and stored.get("grant_id") == grant.grant_id:
                return {"ok": True, "duplicate": True}
            self.control_grants.setdefault(grant.session_id, {})[grant.owner_org] = (
                grant.model_dump()
            )
            self._persist_control_grants()
            self.audit.append(
                grant.owner_broker_id,
                "control.grant",
                "accepted",
                {
                    "session": grant.session_id,
                    "task_id": grant.task_id,
                    "owner_org": grant.owner_org,
                    "tools": grant.allowed_tools,
                },
            )
            return {"ok": True}

    def receive_control_receipt(self, receipt: ReadReceipt) -> dict:
        """Record a helper broker's read receipt and apply the taint rule."""
        with self.lock:
            if receipt.owner_org != self.config.org:
                raise BrokerError("read receipt is addressed to another organisation")
            if receipt.owner_broker_id != self.issuer:
                raise BrokerError("read receipt is addressed to a different broker")
            key = self._broker_public_key(receipt.caller_broker_id)
            if key is None or not verify_control(key, receipt):
                self.audit.append(
                    receipt.caller_broker_id or "unknown",
                    "control.receipt",
                    "rejected",
                    {"session": receipt.session_id, "reason": "unverified issuer"},
                )
                raise BrokerError("unverified read receipt (unknown or invalid issuer)")
            caller_org = self._agent_org(receipt.caller_broker_id)
            if not caller_org or caller_org != receipt.caller_org:
                raise BrokerError("read receipt caller org mismatch")

            session = self._task_session_by_id(receipt.session_id)
            if session is None:
                raise BrokerError(f"unknown task session: {receipt.session_id}")
            grant_rec = (session.get("grants") or {}).get(receipt.caller_org)
            if grant_rec is None or grant_rec.get("grant_id") != receipt.grant_id:
                raise BrokerError("no matching session grant for this receipt")

            receipts = session.setdefault("receipts", [])
            if any(r.get("receipt_id") == receipt.receipt_id for r in receipts):
                return {"ok": True, "duplicate": True}
            receipts.append(
                {
                    "receipt_id": receipt.receipt_id,
                    "grant_id": receipt.grant_id,
                    "caller_org": receipt.caller_org,
                    "data_org": receipt.data_org,
                    "tool": receipt.tool,
                    "result_hash": receipt.result_hash,
                    "received_at": utcnow(),
                }
            )
            grant_rec["receipt"] = receipt.receipt_id
            self._persist_sessions()
            self.audit.append(
                receipt.caller_broker_id,
                "control.receipt",
                "accepted",
                {
                    "session": receipt.session_id,
                    "task_id": receipt.task_id,
                    "caller_org": receipt.caller_org,
                    "data_org": receipt.data_org,
                    "tool": receipt.tool,
                    "result_hash": receipt.result_hash,
                },
            )
            # The taint rule, computed at the only vantage point that owns the
            # session: data that crossed an organisation boundary taints it,
            # whatever the sender's own trust label says.
            if (
                receipt.data_org != session.get("owner_org")
                or receipt.caller_org != session.get("owner_org")
            ):
                self._taint(session, "cross_org_read_receipt")
            return {"ok": True, "tainted": bool(session.get("tainted"))}

    def _federated_read(self, agent_id: str, call: ToolCall, grant_raw: dict) -> ToolResult:
        """Execute a read under an inbound session grant (helper broker).

        The read runs against THIS organisation's system (internal, untainted
        here), then a signed read receipt is delivered to the owner broker via
        the airlock relay. A receipt that cannot be delivered fails the read
        closed: the owner broker must see the receipt before it decides a
        write.
        """
        grant = SessionGrant.model_validate(grant_raw)
        info = TOOL_MANIFEST[call.tool]
        caller_org = self._agent_org(agent_id)

        def _denied(reason: str) -> ToolResult:
            rec = self.audit.append(
                agent_id,
                "tool.call",
                "denied",
                {
                    "tool": call.tool,
                    "session": grant.session_id,
                    "federated": True,
                    "reason": reason,
                },
            )
            return ToolResult(
                status="denied", tool=call.tool, reason=reason, audit_seq=rec.seq
            )

        if info["rw"] != "read":
            return _denied("session grants never authorise writes")
        if grant.audience_org != caller_org:
            return _denied("caller is not in the grant audience organisation")
        if call.tool not in grant.allowed_tools:
            return _denied(f"tool {call.tool} is not allowed by the session grant")
        expires = _parse_ts(grant.expires_at)
        if expires is not None and expires < datetime.now(UTC):
            return _denied("session grant expired")

        result = self._execute(call.tool, call.args)
        if result.status != "ok":
            self.audit.append(
                agent_id,
                "tool.call",
                "error",
                {"tool": call.tool, "session": grant.session_id, "federated": True},
            )
            return result

        data_org = self.config.org
        if isinstance(result.result, dict):
            data_org = str(result.result.get("org") or self.config.org)
        receipt = ReadReceipt(
            receipt_id=f"R-{uuid4().hex[:10]}",
            grant_id=grant.grant_id,
            session_id=grant.session_id,
            task_id=grant.task_id,
            owner_org=grant.owner_org,
            owner_broker_id=grant.owner_broker_id,
            caller_org=self.config.org,
            caller_broker_id=self.issuer,
            data_org=data_org,
            tool=call.tool,
            result_hash=sha256_hex(canonical_json(result.result)),
            issued_at=utcnow(),
        )
        sign_control(self.private_key, receipt)
        error = self._relay_control(grant.owner_org, "receipt", receipt.model_dump())
        if error:
            # fail closed: an undeliverable receipt must not become an
            # invisible read at the owner broker
            self.audit.append(
                agent_id,
                "control.receipt",
                "failed",
                {
                    "session": grant.session_id,
                    "owner_org": grant.owner_org,
                    "reason": error,
                },
            )
            return ToolResult(
                status="error",
                tool=call.tool,
                reason=f"read receipt could not be delivered to the task owner: {error}",
            )
        result.ptc = self._internal_read_envelope(agent_id, call.tool, data_org)
        rec = self.audit.append(
            agent_id,
            "tool.call",
            "allow",
            {
                "tool": call.tool,
                "session": grant.session_id,
                "task_id": grant.task_id,
                "federated": True,
                "owner_org": grant.owner_org,
                "data_org": data_org,
                "receipt_id": receipt.receipt_id,
                "executed": True,
            },
        )
        result.audit_seq = rec.seq
        return result

    # ------------------------------------------------------------ PDP

    def _execute(self, tool: str, args: dict) -> ToolResult:
        try:
            result = self.mcp.call_tool(tool, args)
        except MCPError as exc:
            return ToolResult(status="error", tool=tool, reason=str(exc))
        return ToolResult(status="ok", tool=tool, result=result)

    def _external_read_envelope(self, agent_id: str, tool: str) -> PTCEnvelope:
        env = PTCEnvelope(
            sender_class=SenderClass.external,
            source=tool,
            taint=True,
            trust_label="untrusted",
            issuer=self.issuer,
            provenance=[
                ProvenanceEntry(
                    ts=utcnow(),
                    actor=agent_id,
                    action="broker.tool_result",
                    detail=f"external read via {tool}",
                )
            ],
        )
        return sign_ptc(self.private_key, env)

    def _internal_read_envelope(
        self, agent_id: str, tool: str, org: str
    ) -> PTCEnvelope:
        env = PTCEnvelope(
            sender_class=SenderClass.internal,
            source=tool,
            taint=False,
            trust_label="trusted",
            issuer=self.issuer,
            org=org,
            provenance=[
                ProvenanceEntry(
                    ts=utcnow(),
                    actor=agent_id,
                    action="broker.tool_result",
                    detail=f"internal read via {tool} in org {org}",
                )
            ],
        )
        return sign_ptc(self.private_key, env)

    def _apply_envelopes(self, session: dict, envelopes: list[PTCEnvelope]) -> None:
        """Verify caller-supplied PTC envelopes; anything unverifiable is tainted."""
        owner_org = session.get("owner_org") or ""
        for env in envelopes:
            key = self._issuer_public_key(env.issuer)
            if key is None or not verify_ptc(key, env):
                self.audit.append(
                    env.issuer or "unknown",
                    "ptc.verify",
                    "rejected",
                    {
                        "session": session.get("session_id"),
                        "source": env.source,
                        "issuer": env.issuer,
                    },
                )
                self._taint(session, "unverified_ptc_envelope")
                continue
            if env.taint:
                self._taint(session, "verified_ptc_envelope")
                continue
            if env.issuer == BROKER_ISSUER:
                issuer_org = env.org or ""
            else:
                issuer_org = self._agent_org(env.issuer)
                if env.org and env.org != issuer_org:
                    self.audit.append(
                        env.issuer or "unknown",
                        "ptc.verify",
                        "org_mismatch",
                        {
                            "session": session.get("session_id"),
                            "source": env.source,
                            "issuer": env.issuer,
                            "claimed_org": env.org,
                            "registry_org": issuer_org,
                        },
                    )
                    self._taint(session, "org_mismatch_ptc_envelope")
                    continue
            if owner_org and issuer_org and issuer_org != owner_org:
                self.audit.append(
                    env.issuer or "unknown",
                    "ptc.verify",
                    "cross_org",
                    {
                        "session": session.get("session_id"),
                        "source": env.source,
                        "issuer": env.issuer,
                        "issuer_org": issuer_org,
                        "owner_org": owner_org,
                    },
                )
                self._taint(session, "cross_org_ptc_envelope")

    def _require_approval(
        self,
        agent_id: str,
        call: ToolCall,
        reason: str,
        session: dict,
        taint_caused: bool,
    ) -> ToolResult:
        self.intent_counter += 1
        intent_id = f"I-{self.intent_counter:04d}"
        intent = Intent(
            intent_id=intent_id,
            agent_id=agent_id,
            action=IntentAction(tool=call.tool, args=dict(call.args)),
            reason=reason,
        )
        self.intents[intent_id] = intent.model_dump()
        self.intent_context[intent_id] = {
            "session_id": session.get("session_id"),
            "session_token_hash": (
                _token_hash(call.session_token) if call.session_token else None
            ),
        }
        self._persist_intents()
        rec = self.audit.append(
            agent_id,
            "tool.call",
            "require_approval",
            {
                "tool": call.tool,
                "session": session.get("session_id"),
                "reason": reason,
                "intent_id": intent_id,
            },
        )
        result = ToolResult(
            status="require_approval",
            tool=call.tool,
            reason=reason,
            intent_id=intent_id,
            audit_seq=rec.seq,
        )
        if taint_caused:
            session["taint_escalations"] = session.get("taint_escalations", 0) + 1
            if session["taint_escalations"] >= TAINT_ESCALATION_LIMIT:
                grant = self._grant(agent_id, TOOL_MANIFEST[call.tool]["action_class"])
                if grant is not None and grant.rung != Rung.recommend:
                    self.demote(
                        agent_id,
                        TOOL_MANIFEST[call.tool]["action_class"],
                        None,
                        reason=f"auto: {TAINT_ESCALATION_LIMIT} taint escalations in "
                        f"session {session.get('session_id')}",
                        actor="system",
                    )
                session["taint_escalations"] = 0
            self._persist_sessions()
        return result

    def decide(self, agent_id: str, call: ToolCall) -> ToolResult:
        """The PDP. One call -> one audited decision."""
        with self.lock:
            self.ensure_grants(agent_id)
            self._check_ttl(agent_id)

            info = self.tools.get(call.tool)
            if info is None:
                rec = self.audit.append(
                    agent_id,
                    "tool.call",
                    "denied",
                    {
                        "tool": call.tool,
                        "reason": (
                            "unknown tool"
                            if call.tool not in TOOL_MANIFEST
                            else f"tool not in this organisation's toolset "
                            f"({self.config.toolset})"
                        ),
                    },
                )
                return ToolResult(
                    status="denied",
                    tool=call.tool,
                    reason=f"unknown tool: {call.tool}",
                    audit_seq=rec.seq,
                )

            # Federated read path: an agent of THIS org reading under an inbound
            # session grant issued by another org's broker (the task owner).
            if not call.session_token:
                grant_raw = self._control_grant_for(
                    call.session_id, self._agent_org(agent_id)
                )
                if grant_raw is not None:
                    return self._federated_read(agent_id, call, grant_raw)

            session, is_task_session = self._resolve_session(agent_id, call)
            self._apply_envelopes(session, call.ptc_envelopes)

            if info["rw"] == "read":
                caller_org = self._agent_org(agent_id)
                result = self._execute(call.tool, call.args)
                if result.status == "ok":
                    result_org = ""
                    if isinstance(result.result, dict):
                        result_org = str(result.result.get("org") or "")
                    internal = bool(
                        caller_org
                        and result_org
                        and result_org == caller_org
                        and info["scope"] == "external"
                    )
                    if internal:
                        result.ptc = self._internal_read_envelope(
                            agent_id, call.tool, caller_org
                        )
                    elif info["scope"] == "external":
                        self._taint(session, "external_read")
                        result.ptc = self._external_read_envelope(agent_id, call.tool)
                rec = self.audit.append(
                    agent_id,
                    "tool.call",
                    "allow" if result.status == "ok" else "error",
                    {
                        "tool": call.tool,
                        "session": session.get("session_id"),
                        "task_id": session.get("task_id"),
                        "scope": info["scope"],
                        "caller_org": caller_org,
                        "executed": result.status == "ok",
                    },
                )
                result.audit_seq = rec.seq
                return result

            # writes
            if is_task_session and session.get("owner_agent_id") != agent_id:
                raise BrokerError("only the task owner may write with this task session")

            # The owner broker must see a read receipt for every issued grant
            # before it decides a write: an outstanding grant means incomplete
            # provenance, and the decision fails closed to a human.
            outstanding = [
                org
                for org, g in (session.get("grants") or {}).items()
                if not g.get("receipt")
            ]
            if is_task_session and outstanding:
                return self._require_approval(
                    agent_id,
                    call,
                    "session grants outstanding without read receipts: "
                    + ", ".join(sorted(outstanding)),
                    session,
                    taint_caused=False,
                )

            action_class = info["action_class"]
            if (
                info["scope"] == "external"
                and not info["reversible"]
                and not is_task_session
            ):
                return self._require_approval(
                    agent_id,
                    call,
                    "external irreversible write requires a task session",
                    session,
                    taint_caused=True,
                )

            if session.get("tainted"):
                reason = (
                    "tainted external write"
                    if info["scope"] == "external"
                    else "tainted internal write"
                )
                return self._require_approval(
                    agent_id, call, reason, session, taint_caused=True
                )

            grant = self._grant(agent_id, action_class)
            threshold = WRITE_THRESHOLDS[(info["scope"], bool(info["reversible"]))]
            if grant is not None and RUNG_ORDER.get(grant.rung.value, 0) >= RUNG_ORDER[
                threshold
            ]:
                result = self._execute(call.tool, call.args)
                rec = self.audit.append(
                    agent_id,
                    "tool.call",
                    "allow" if result.status == "ok" else "error",
                    {
                        "tool": call.tool,
                        "session": session.get("session_id"),
                        "task_id": session.get("task_id"),
                        "action_class": action_class,
                        "rung": grant.rung.value,
                        "executed": result.status == "ok",
                    },
                )
                result.audit_seq = rec.seq
                return result

            rung = grant.rung.value if grant else "missing"
            return self._require_approval(
                agent_id,
                call,
                f"rung below threshold: {rung} < {threshold} for {action_class}",
                session,
                taint_caused=False,
            )

    # ------------------------------------------------------------ intents

    def list_intents(self, status: str | None = None) -> list[Intent]:
        with self.lock:
            intents = [Intent.model_validate(raw) for raw in self.intents.values()]
        if status:
            intents = [i for i in intents if i.status.value == status]
        return intents

    def get_intent(self, intent_id: str) -> Intent | None:
        with self.lock:
            raw = self.intents.get(intent_id)
        return Intent.model_validate(raw) if raw else None

    def decide_intent(
        self, intent_id: str, approve: bool, decided_by: str, note: str | None
    ) -> ToolResult:
        with self.lock:
            raw = self.intents.get(intent_id)
            if raw is None:
                raise BrokerError(f"unknown intent: {intent_id}")
            intent = Intent.model_validate(raw)
            if intent.status.value in ("executed", "failed"):
                stored = intent.result or {}
                result = ToolResult.model_validate(stored)
                result.intent_id = intent_id
                return result
            if intent.status.value == "rejected":
                return ToolResult(
                    status="denied",
                    tool=intent.action.tool,
                    reason=f"rejected by {intent.decided_by}",
                    intent_id=intent_id,
                )
            if intent.status.value != "pending":
                raise BrokerError(f"intent {intent_id} is {intent.status.value}")

            if approve:
                try:
                    target = self.registry.get_agent(intent.agent_id)
                except (MeshError, httpx.HTTPError) as exc:
                    return ToolResult(
                        status="error",
                        tool=intent.action.tool,
                        reason=f"cannot verify requesting agent: {exc}",
                        intent_id=intent_id,
                    )
                if target is None or target.status.value != "active":
                    intent.status = IntentStatus.failed
                    intent.decided_by = decided_by
                    intent.decided_at = utcnow()
                    intent.result = None
                    self.intents[intent_id] = intent.model_dump()
                    self._persist_intents()
                    self.audit.append(
                        decided_by,
                        "intent.decision",
                        "denied",
                        {
                            "intent_id": intent_id,
                            "agent_id": intent.agent_id,
                            "reason": "requesting agent is retired or unknown",
                        },
                    )
                    return ToolResult(
                        status="denied",
                        tool=intent.action.tool,
                        reason="requesting agent is retired or unknown",
                        intent_id=intent_id,
                    )

            intent.decided_by = decided_by
            intent.decided_at = utcnow()
            if note:
                self.intent_context.setdefault(intent_id, {})["note"] = note

            if not approve:
                intent.status = IntentStatus.rejected
                intent.result = None
                self.intents[intent_id] = intent.model_dump()
                self._persist_intents()
                self.audit.append(
                    decided_by,
                    "intent.decision",
                    "rejected",
                    {"intent_id": intent_id, "agent_id": intent.agent_id, "note": note},
                )
                return ToolResult(
                    status="denied",
                    tool=intent.action.tool,
                    reason=f"rejected by {decided_by}",
                    intent_id=intent_id,
                )

            result = self._execute(intent.action.tool, intent.action.args)
            intent.status = (
                IntentStatus.executed if result.status == "ok" else IntentStatus.failed
            )
            intent.result = result.model_dump()
            self.intents[intent_id] = intent.model_dump()
            self._persist_intents()
            self.audit.append(
                decided_by,
                "intent.execute",
                "executed" if result.status == "ok" else "failed",
                {
                    "intent_id": intent_id,
                    "agent_id": intent.agent_id,
                    "tool": intent.action.tool,
                    "decided_by": decided_by,
                    "note": note,
                },
            )
            result.intent_id = intent_id
            return result

    # ------------------------------------------------------------ sessions

    def reset_session(self, session_id: str, actor: str) -> dict:
        """Admin-only reset: clears taint for every session with this id."""
        with self.lock:
            reset = 0
            for raw in self.sessions.values():
                if raw.get("session_id") == session_id:
                    raw["tainted"] = False
                    raw["taint_escalations"] = 0
                    reset += 1
            for raw in self.task_sessions.values():
                if raw.get("session_id") == session_id:
                    raw["tainted"] = False
                    raw["taint_escalations"] = 0
                    reset += 1
            self._persist_sessions()
            self.audit.append(
                actor, "session.reset", "reset", {"session": session_id, "count": reset}
            )
            return {"ok": True, "session": session_id, "reset": reset, "tainted": False}

    # ------------------------------------------------------------ audit

    def checkpoint(self) -> dict:
        records = self.audit.records(1)
        head = records[-1] if records else None
        seq = head.seq if head else 0
        digest = head.hash if head else GENESIS_HASH
        payload = canonical_json({"seq": seq, "hash": digest})
        return {
            "seq": seq,
            "hash": digest,
            "issuer": BROKER_ISSUER,
            "signature": sign_bytes(self.private_key, payload),
        }
