"""Agent runtime: identity, mesh onboarding, inbox polling, heartbeats.

One runtime per agent process. Roles share this code; role-specific behavior
lives in behavior.py. The runtime is resilient: if the registry/bus are down it
keeps retrying (onboard every 3 s) while /healthz and /status still answer.
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from superbp_common.config import default_urls, env_int, env_str, load_service_settings
from superbp_common.crypto import generate_keypair
from superbp_common.llm import LLMClient
from superbp_common.mesh_client import (
    BrokerClient,
    BusClient,
    MeshError,
    MeshRegistryClient,
    RelayRegistryClient,
)
from superbp_common.schemas import OnboardRequest
from superbp_common.storage import atomic_write_text

logger = logging.getLogger("logistics_agents")

ROLE_CAPABILITIES: dict[str, list[str]] = {
    "buyer": ["procurement", "task-orchestration"],
    "vendor": ["vendor-rfq", "vendor-inventory"],
    "carrier": ["carrier-rfq", "freight-quotes"],
}
ROLE_PORTS: dict[str, int] = {"buyer": 8090, "vendor": 8091, "carrier": 8092}
ROLE_DEFAULT_PROFILE: dict[str, str] = {
    "buyer": "BUYER-1",
    "vendor": "VENDOR-EU",
    "carrier": "CARRIER-ALT",
}


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class AgentConfig:
    """Explicit configuration so tests can construct isolated instances."""

    role: str
    name: str = ""
    profile: str = ""
    org: str = ""
    port: int = 0
    data_dir: str = "./data"
    registry_url: str = "http://127.0.0.1:8100"
    bus_url: str = "http://127.0.0.1:8101"
    state_url: str = "http://127.0.0.1:8102"
    broker_url: str = "http://127.0.0.1:8080"
    llm_url: str = "http://127.0.0.1:4000"
    llm_model: str = "stub-1"
    enrollment_secret: str | None = None
    heartbeat_seconds: float = 30.0
    poll_seconds: float = 1.0
    connect_retry_seconds: float = 3.0
    quote_timeout_seconds: float = 60.0
    approval_timeout_seconds: float = 120.0
    internal_token: str = ""
    require_airlock_signature: bool = True
    airlock_capability: str = "ptc-airlock"

    def __post_init__(self) -> None:
        if self.role not in ROLE_CAPABILITIES:
            raise ValueError(f"AGENT_ROLE must be one of {sorted(ROLE_CAPABILITIES)}")
        if not self.name:
            self.name = f"{self.role}-agent"
        if not self.profile:
            self.profile = ROLE_DEFAULT_PROFILE[self.role]
        if not self.port:
            self.port = ROLE_PORTS[self.role]

    @property
    def capabilities(self) -> list[str]:
        return list(ROLE_CAPABILITIES[self.role])

    @classmethod
    def from_env(cls) -> AgentConfig:
        urls = default_urls()
        role = env_str("AGENT_ROLE", "buyer")
        if role not in ROLE_CAPABILITIES:
            logger.warning("unknown AGENT_ROLE %r; falling back to buyer", role)
            role = "buyer"
        settings = load_service_settings(f"logistics-agent-{role}", ROLE_PORTS[role])
        return cls(
            role=role,
            name=env_str("AGENT_NAME", f"{role}-agent"),
            profile=env_str("AGENT_PROFILE", ROLE_DEFAULT_PROFILE[role]),
            org=env_str("AGENT_ORG", ""),
            port=settings.port,
            data_dir=settings.data_dir,
            registry_url=urls["registry"],
            bus_url=urls["bus"],
            state_url=urls["state"],
            broker_url=urls["broker"],
            llm_url=urls["llm"],
            llm_model=env_str("SUPERBP_LLM_MODEL", "stub-1"),
            enrollment_secret=env_str("ENROLLMENT_SECRET", "") or None,
            internal_token=env_str("INTERNAL_API_TOKEN", ""),
            require_airlock_signature=_env_bool("AIRLOCK_REQUIRE_SIGNATURE", True),
            # how long the buyer waits for a human decision before failing the
            # task — generous by default: presenters read the intent arguments
            # aloud before approving (guided demo step 4)
            approval_timeout_seconds=float(
                env_int("APPROVAL_TIMEOUT_SECONDS", 600)
            ),
        )


class TaskManager:
    """Buyer task store: counter + task records, persisted to tasks.json."""

    def __init__(self, data_dir: str | Path):
        self.path = Path(data_dir) / "tasks.json"
        self.lock = threading.RLock()
        self._data: dict[str, Any] = {"counter": 0, "tasks": {}}
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except (ValueError, OSError):
                logger.warning("could not load %s; starting fresh", self.path)

    def save(self) -> None:
        with self.lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            payload = json.loads(json.dumps(self._data))
            for task in payload["tasks"].values():
                task.pop("session_token", None)
            atomic_write_text(self.path, json.dumps(payload))

    def create(
        self,
        sku: str,
        quantity: int,
        destination: str,
        required_days: int,
        budget_usd: float,
        incoterm: str,
        notes: str,
        ptc_envelope: dict | None = None,
    ) -> dict:
        with self.lock:
            self._data["counter"] += 1
            task_id = f"T-{self._data['counter']:04d}"
            task = {
                "task_id": task_id,
                "sku": sku,
                "quantity": quantity,
                "destination": destination,
                "required_days": required_days,
                "budget_usd": budget_usd,
                "incoterm": incoterm,
                "notes": notes,
                "status": "accepted",
                "created_at": _utcnow(),
                "result": None,
                "intent_id": None,
                "ptc": ptc_envelope,
                "session_id": None,
                "session_token": None,
            }
            self._data["tasks"][task_id] = task
            self.save()
            return dict(task)

    def get(self, task_id: str) -> dict | None:
        with self.lock:
            task = self._data["tasks"].get(task_id)
            return dict(task) if task else None

    def update(self, task_id: str, **fields: Any) -> dict | None:
        with self.lock:
            task = self._data["tasks"].get(task_id)
            if task is None:
                return None
            task.update(fields)
            self.save()
            return dict(task)

    def finish(self, task_id: str, status: str, result: dict | None = None) -> dict | None:
        return self.update(task_id, status=status, result=result)

    def counts(self) -> dict[str, int]:
        with self.lock:
            tasks = self._data["tasks"]
        return {
            "created": len(tasks),
            "completed": sum(1 for t in tasks.values() if t["status"] == "completed"),
            "failed": sum(1 for t in tasks.values() if t["status"] == "failed"),
            "awaiting_approval": sum(
                1 for t in tasks.values() if t["status"] == "awaiting_approval"
            ),
        }


def _utcnow() -> str:
    from superbp_common.schemas import utcnow

    return utcnow()


class AgentRuntime:
    """Mesh lifecycle + message routing for one agent instance."""

    def __init__(self, config: AgentConfig):
        self.config = config
        # Sandboxed agents reach only their org airlock and org broker, so all
        # registry traffic (onboarding, verification, discovery, heartbeats)
        # goes through the broker's relay endpoints. The broker authenticates
        # the caller and rejects foreign-org agents on every relay.
        self.registry: MeshRegistryClient = RelayRegistryClient(config.broker_url)
        self.llm = LLMClient(config.llm_url, config.llm_model)
        self.tasks = TaskManager(config.data_dir)
        self.keys_path = Path(config.data_dir) / "keys" / f"{config.name}.json"

        self.agent_id: str | None = None
        self.token: str | None = None
        self.private_key: str | None = None
        self.public_key: str | None = None
        self.bus: BusClient | None = None
        self.group_key: dict | None = None
        self.connected = False
        self.last_error: str | None = None

        self.counters: dict[str, int] = {
            "messages_received": 0,
            "rfqs_handled": 0,
            "quotes_sent": 0,
            "broadcasts_sent": 0,
        }
        self.last_broadcasts: list[dict] = []

        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._results_cond = threading.Condition()
        self._pending_quotes: dict[str, dict[str, dict]] = {}
        self._broker: BrokerClient | None = None
        self._airlock_key: str | None = None
        self._airlock_key_expires: float = 0.0

    # ------------------------------------------------------------ lifecycle

    def start(self) -> None:
        self._stop.clear()
        self._spawn(self._connect_loop, name=f"{self.config.name}-connect")

    def stop(self) -> None:
        self._stop.set()
        with self._results_cond:
            self._results_cond.notify_all()
        for thread in self._threads:
            thread.join(timeout=5.0)
        self._threads = []

    def _spawn(self, target, name: str) -> threading.Thread:
        thread = threading.Thread(target=target, daemon=True, name=name)
        thread.start()
        self._threads.append(thread)
        return thread

    # ------------------------------------------------------------ identity

    def _load_identity(self) -> dict:
        if self.keys_path.exists():
            try:
                data = json.loads(self.keys_path.read_text())
                try:
                    self.keys_path.chmod(0o600)
                except OSError:
                    pass
                return data
            except (ValueError, OSError):
                logger.warning("could not read key file %s", self.keys_path)
        private_key, public_key = generate_keypair()
        return {"private_key": private_key, "public_key": public_key}

    def _save_identity(self, identity: dict) -> None:
        self.keys_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.keys_path.parent.chmod(0o700)
        except OSError:
            pass
        fd = os.open(
            self.keys_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(identity))

    def _connect_loop(self) -> None:
        """Onboard (or resume) then hand over to the poller + heartbeat loops."""
        while not self._stop.is_set() and not self.connected:
            try:
                self._connect_once()
            except Exception as exc:  # noqa: BLE001 — keep retrying
                self.last_error = str(exc)
                logger.warning(
                    "%s: mesh connect failed (%s); retrying in %.1fs",
                    self.config.name,
                    exc,
                    self.config.connect_retry_seconds,
                )
                self._stop.wait(self.config.connect_retry_seconds)
        if self.connected:
            self._spawn(self._poll_loop, name=f"{self.config.name}-poll")
            self._spawn(self._heartbeat_loop, name=f"{self.config.name}-heartbeat")

    def _connect_once(self) -> None:
        identity = self._load_identity()
        self.private_key = identity.get("private_key")
        self.public_key = identity.get("public_key")
        assert self.private_key and self.public_key

        agent_id = identity.get("agent_id")
        token = identity.get("mesh_token")
        if agent_id and token:
            info = self.registry.verify_token(token)
            if info.get("valid") and info.get("status") == "active":
                logger.info("%s: resumed mesh identity %s", self.config.name, agent_id)
            else:
                agent_id, token = None, None  # stale token -> re-onboard

        if not agent_id or not token:
            response = self.registry.onboard(
                OnboardRequest(
                    name=self.config.name,
                    role=self.config.role,
                    capabilities=self.config.capabilities,
                    public_key=self.public_key,
                    owner=self.config.org or "mesh",
                    org=self.config.org,
                    enrollment_secret=self.config.enrollment_secret,
                )
            )
            agent_id, token = response.agent_id, response.mesh_token
            identity["agent_id"] = agent_id
            identity["mesh_token"] = token
            self._save_identity(identity)
            logger.info("%s: onboarded as %s", self.config.name, agent_id)

        self.agent_id = agent_id
        self.token = token
        if hasattr(self.registry, "set_token"):
            self.registry.set_token(token)
        self.bus = BusClient(
            self.config.bus_url,
            agent_id,
            token,
            self.private_key,
            registry=self.registry,
            egress_url=self.config.broker_url,
            # sandboxed agents poll the bus and fetch group keys through the
            # broker relay instead of dialling the bus directly
            relay_url=self.config.broker_url,
        )
        self.group_key = self.bus.current_group_key()
        self._broker = BrokerClient(self.config.broker_url, token=token)
        self.connected = True
        self.last_error = None

    def broker(self) -> BrokerClient:
        if self._broker is None:
            self._broker = BrokerClient(self.config.broker_url, token=self.token)
        return self._broker

    def airlock_public_key(self, issuer: str | None = None) -> str | None:
        """Resolve THIS organisation's airlock public key (cached 30 s).

        With one airlock per organisation several airlocks are registered; the
        buyer only accepts forwards from its own organisation's airlock (the
        registry supplies role and org)."""
        now = time.monotonic()
        if self._airlock_key and self._airlock_key_expires > now:
            return self._airlock_key
        try:
            if issuer:
                record = self.registry.get_agent(issuer)
                if (
                    record is not None
                    and record.status.value == "active"
                    and record.role == "airlock"
                    and (not self.config.org or record.org == self.config.org)
                ):
                    self._airlock_key = record.public_key
                    self._airlock_key_expires = now + 30.0
                    return self._airlock_key
            agents = self.registry.list_agents(
                capability=self.config.airlock_capability,
                role="airlock",
                org=self.config.org or None,
            )
        except Exception:  # noqa: BLE001 — fail closed on any lookup error
            return None
        agents = [a for a in agents if not self.config.org or a.org == self.config.org]
        if agents:
            self._airlock_key = agents[0].public_key
            self._airlock_key_expires = now + 30.0
            return self._airlock_key
        return None

    # ------------------------------------------------------------ heartbeat

    def _heartbeat_loop(self) -> None:
        while not self._stop.wait(self.config.heartbeat_seconds):
            if not self.connected or self.agent_id is None:
                continue
            try:
                self.registry.heartbeat(
                    self.agent_id, self.token or "", status_hint=self.config.role
                )
            except Exception as exc:  # noqa: BLE001 — heartbeats must never kill the loop
                self.last_error = str(exc)
                logger.warning("%s: heartbeat failed: %s", self.config.name, exc)

    # ------------------------------------------------------------ inbox

    def _poll_loop(self) -> None:
        while not self._stop.wait(self.config.poll_seconds):
            if not self.connected or self.bus is None:
                continue
            try:
                messages = self.bus.poll_inbox()
            except MeshError as exc:
                self.last_error = str(exc)
                logger.warning("%s: inbox poll failed: %s", self.config.name, exc)
                continue
            except Exception as exc:  # noqa: BLE001 — decode errors must not kill the loop
                logger.warning("%s: inbox poll error: %s", self.config.name, exc)
                continue
            for message in messages:
                self._dispatch(message)

    def _dispatch(self, message) -> None:
        """Route one inbox message to the role behavior."""
        from . import behavior

        try:
            payload = self.bus.decode_payload(message) if self.bus else {}
        except Exception as exc:  # noqa: BLE001 — a bad seal must not kill the poller
            logger.warning("%s: could not decode message: %s", self.config.name, exc)
            return
        self.counters["messages_received"] += 1

        if message.msg_type == "rfq.request" and self.config.role == "vendor":
            self._spawn(
                lambda m=message, p=payload: behavior.handle_rfq(self, m, p),
                name=f"{self.config.name}-rfq",
            )
        elif message.msg_type == "route.request" and self.config.role == "carrier":
            self._spawn(
                lambda m=message, p=payload: behavior.handle_route(self, m, p),
                name=f"{self.config.name}-route",
            )
        elif (
            message.msg_type in ("rfq.quote", "route.quote")
            and self.config.role == "buyer"
        ):
            task_id = payload.get("task_id")
            if task_id:
                with self._results_cond:
                    self._pending_quotes.setdefault(task_id, {})[message.from_agent] = payload
                    self._results_cond.notify_all()
        elif message.msg_type in ("task.completed", "task.failed"):
            self.last_broadcasts.append(
                {"msg_type": message.msg_type, "from_agent": message.from_agent, **payload}
            )
            if len(self.last_broadcasts) > 50:
                del self.last_broadcasts[:-50]

    def wait_for_quotes(
        self, task_id: str, expected_agents: set[str], timeout: float
    ) -> dict[str, dict]:
        """Block until every expected agent replied (or the deadline)."""
        deadline = time.monotonic() + timeout
        with self._results_cond:
            while True:
                got = self._pending_quotes.get(task_id, {})
                if expected_agents <= set(got):
                    return self._pending_quotes.pop(task_id, {})
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return self._pending_quotes.pop(task_id, {})
                self._results_cond.wait(timeout=min(1.0, remaining))

    def clear_quotes(self, task_id: str) -> None:
        with self._results_cond:
            self._pending_quotes.pop(task_id, None)

    # ------------------------------------------------------------ senders

    def send_rfq(self, to_agent: str, payload: dict) -> None:
        if self.bus is None:
            raise MeshError("not connected to the mesh bus")
        self.bus.build_and_send(
            to_agent=to_agent,
            msg_type="rfq.request",
            payload=payload,
            seal="p2p",
            topic="mesh.rfq",
        )

    def send_route_request(self, to_agent: str, payload: dict) -> None:
        if self.bus is None:
            raise MeshError("not connected to the mesh bus")
        self.bus.build_and_send(
            to_agent=to_agent,
            msg_type="route.request",
            payload=payload,
            seal="p2p",
            topic="mesh.rfq",
        )

    def send_quote(self, to_agent: str, msg_type: str, payload: dict) -> None:
        if self.bus is None:
            raise MeshError("not connected to the mesh bus")
        self.bus.build_and_send(
            to_agent=to_agent,
            msg_type=msg_type,
            payload=payload,
            seal="p2p",
            topic="mesh.rfq",
        )
        self.counters["quotes_sent"] += 1

    def broadcast(self, msg_type: str, payload: dict) -> None:
        """Best-effort group broadcast; never raises when disconnected."""
        if self.bus is None:
            logger.warning("%s: broadcast skipped (not connected)", self.config.name)
            return
        try:
            self.bus.build_and_send(
                to_agent="*",
                msg_type=msg_type,
                payload=payload,
                seal="group",
                topic="mesh.task",
            )
            self.counters["broadcasts_sent"] += 1
        except MeshError as exc:
            self.last_error = str(exc)
            logger.warning("%s: broadcast failed: %s", self.config.name, exc)

    # ------------------------------------------------------------ status

    def status(self) -> dict[str, Any]:
        return {
            "role": self.config.role,
            "name": self.config.name,
            "profile": self.config.profile,
            "org": self.config.org,
            "agent_id": self.agent_id,
            "connected": self.connected,
            "capabilities": self.config.capabilities,
            "mesh": {
                "agent_id": self.agent_id,
                "connected": self.connected,
                "group_key_epoch": (self.group_key or {}).get("epoch"),
                "last_error": self.last_error,
            },
            "counters": dict(self.counters),
            "tasks": self.tasks.counts()
            if self.config.role == "buyer"
            else None,
            "last_broadcasts": list(self.last_broadcasts[-5:]),
        }
