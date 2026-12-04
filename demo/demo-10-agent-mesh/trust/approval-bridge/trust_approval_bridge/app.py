"""Approval Bridge — connects broker require_approval intents to mesh HITL.

Polls the broker for pending intents (default every 2 s), creates a HitlIntent
for each new one (source "broker", ref = broker intent id), then watches the
HITL board and relays approve/reject decisions back to the broker, which
executes (or permanently blocks) the queued tool call.

The bridge is idempotent (relayed/decisioned ids are tracked in memory and in
``SUPERBP_DATA_DIR/bridge-state.json``) and resilient to peer downtime: poll
errors are logged and retried on the next tick.
"""

from __future__ import annotations

import json
import logging
import threading
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import FastAPI
from superbp_common.config import load_service_settings
from superbp_common.mesh_client import BrokerClient, HitlClient
from superbp_common.storage import atomic_write_text
from superbp_common.telemetry import setup_telemetry

logger = logging.getLogger("trust_approval_bridge")

SERVICE_NAME = "trust-approval-bridge"
tracer, meter = setup_telemetry(SERVICE_NAME)
settings = load_service_settings(SERVICE_NAME, 8084)


class BridgeConfig:
    """Explicit configuration so tests can construct isolated instances."""

    def __init__(
        self,
        broker_url: str = "http://127.0.0.1:8080",
        hitl_url: str = "http://127.0.0.1:8103",
        data_dir: str | Path = "./data",
        poll_seconds: float = 2.0,
        bridge_token: str = "",
    ):
        self.broker_url = broker_url
        self.hitl_url = hitl_url
        self.data_dir = str(data_dir)
        self.poll_seconds = poll_seconds
        self.bridge_token = bridge_token

    @classmethod
    def from_env(cls) -> BridgeConfig:
        from superbp_common.config import default_urls, env_str

        urls = default_urls()
        try:
            poll_seconds = float(env_str("BRIDGE_POLL_SECONDS", "2.0"))
        except ValueError:
            poll_seconds = 2.0
        return cls(
            broker_url=urls["broker"],
            hitl_url=urls["hitl"],
            data_dir=load_service_settings(SERVICE_NAME, 8084).data_dir,
            poll_seconds=poll_seconds,
            bridge_token=env_str("BRIDGE_TOKEN", "bridge-demo-token"),
        )


class ApprovalBridge:
    """The relay loop plus its persisted relay/decision bookkeeping."""

    def __init__(self, config: BridgeConfig):
        self.config = config
        self.broker = BrokerClient(
            config.broker_url, timeout=10.0, bridge_token=config.bridge_token
        )
        self.hitl = HitlClient(config.hitl_url, timeout=10.0)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.state_path = Path(config.data_dir) / "bridge-state.json"
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self.state: dict[str, Any] = {"relayed": {}, "decisioned": []}
        self.errors = 0
        self.last_poll_ts: str | None = None
        self._load_state()

    # ------------------------------------------------------------ state

    def _load_state(self) -> None:
        if self.state_path.exists():
            try:
                loaded = json.loads(self.state_path.read_text())
                self.state["relayed"] = loaded.get("relayed", {})
                self.state["decisioned"] = loaded.get("decisioned", [])
            except (ValueError, OSError):
                logger.warning("could not load bridge state; starting fresh")

    def _persist_state(self) -> None:
        atomic_write_text(self.state_path, json.dumps(self.state))

    # ------------------------------------------------------------ loop

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="bridge")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.is_set():
            for step in (self.poll_broker_pending, self.poll_hitl_decisions):
                try:
                    step()
                except Exception as exc:  # noqa: BLE001 — resilience is the point
                    self.errors += 1
                    logger.warning("%s failed (will retry): %s", step.__name__, exc)
            self._stop.wait(self.config.poll_seconds)

    def poll_broker_pending(self) -> None:
        """Relay new pending broker intents to the HITL board."""
        from superbp_common.schemas import utcnow

        self.last_poll_ts = utcnow()
        for intent in self.broker.list_intents(status="pending"):
            if intent.intent_id in self.state["relayed"]:
                continue
            args_summary = json.dumps(intent.action.args, sort_keys=True)
            hitl_intent = self.hitl.create_intent(
                title=f"Approve {intent.action.tool}",
                description=f"{intent.reason}\nTool: {intent.action.tool} {args_summary}",
                requested_by=intent.agent_id,
                source="broker",
                ref=intent.intent_id,
                payload={
                    "tool": intent.action.tool,
                    "args": intent.action.args,
                },
            )
            self.state["relayed"][intent.intent_id] = hitl_intent.id
            self._persist_state()
            logger.info(
                "relayed broker intent %s to hitl intent %s",
                intent.intent_id,
                hitl_intent.id,
            )

    def poll_hitl_decisions(self) -> None:
        """Relay HITL decisions back to the broker (idempotent)."""
        for hitl_intent in self.hitl.list_intents(source="broker"):
            status = hitl_intent.status.value
            if status not in ("approved", "rejected"):
                continue
            ref = hitl_intent.ref
            if not ref or ref not in self.state["relayed"] or ref in self.state["decisioned"]:
                continue
            self.broker.decide_intent(
                ref,
                approve=status == "approved",
                decided_by=hitl_intent.decided_by or "hitl",
                note=hitl_intent.note,
            )
            self.state["decisioned"].append(ref)
            self._persist_state()
            logger.info("relayed hitl decision (%s) for broker intent %s", status, ref)

    def status(self) -> dict:
        return {
            "running": self._thread is not None and self._thread.is_alive(),
            "relayed": len(self.state["relayed"]),
            "decisioned": len(self.state["decisioned"]),
            "errors": self.errors,
            "last_poll_ts": self.last_poll_ts,
            "poll_seconds": self.config.poll_seconds,
            "broker_url": self.config.broker_url,
            "hitl_url": self.config.hitl_url,
        }


def create_app(config: BridgeConfig | None = None) -> FastAPI:
    """Build the bridge app (module-level `app` uses environment config)."""
    cfg = config or BridgeConfig.from_env()
    bridge = ApprovalBridge(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        bridge.start()
        try:
            yield
        finally:
            bridge.stop()

    app = FastAPI(title="SuperBlueprint Approval Bridge", version="0.1.0", lifespan=lifespan)
    app.state.bridge = bridge
    app.state.config = cfg

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": SERVICE_NAME}

    @app.get("/status")
    def status() -> dict:
        return bridge.status()

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    uvicorn.run(app, host=settings.host, port=settings.port)
