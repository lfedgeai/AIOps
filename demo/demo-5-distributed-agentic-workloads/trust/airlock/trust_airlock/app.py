"""PTC Airlock — the 9-gate inbound validation receiver (trust plane).

Fronts the buyer agent. Every operator message enters the mesh through
POST /chat and must pass, in order: transport auth, identity, schema, freshness,
trust map, dedup, injection screen (off by default), provenance stamp, and emit.
A failure at any gate drops the message with the gate's drop reason; accepted
messages are stamped with a PTCEnvelope and forwarded to the upstream agent.

See docs/CONTRACTS.md (trust/airlock) for the binding contract.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from superbp_common.config import env_bool, env_str, load_service_settings
from superbp_common.crypto import (
    canonical_json,
    constant_time_equals,
    generate_keypair,
    sign_bytes,
    sign_ptc,
)
from superbp_common.mesh_client import MeshError, MeshRegistryClient
from superbp_common.schemas import (
    AirlockChatRequest,
    OnboardRequest,
    ProvenanceEntry,
    PTCEnvelope,
    SenderClass,
    utcnow,
)
from superbp_common.telemetry import setup_telemetry

logger = logging.getLogger("trust_airlock")

SERVICE_NAME = "trust-airlock"
tracer, meter = setup_telemetry(SERVICE_NAME)
settings = load_service_settings(SERVICE_NAME, 8082)

# ---------------------------------------------------------------- gate names

GATE_AUTH = "1.transport_auth"
GATE_IDENTITY = "2.identity"
GATE_SCHEMA = "3.schema"
GATE_FRESHNESS = "4.freshness"
GATE_TRUST_MAP = "5.trust_map"
GATE_DEDUP = "6.dedup"
GATE_SCREEN = "7.injection_screen"
GATE_STAMP = "8.stamp"
GATE_EMIT = "9.emit"

GATE_ORDER = [
    GATE_AUTH,
    GATE_IDENTITY,
    GATE_SCHEMA,
    GATE_FRESHNESS,
    GATE_TRUST_MAP,
    GATE_DEDUP,
    GATE_SCREEN,
    GATE_STAMP,
    GATE_EMIT,
]

DEFAULT_TOKEN = "airlock-demo-token"
FRESHNESS_WINDOW_SECONDS = 300.0
DEDUP_LRU_SIZE = 1024
VALID_SENDER_CLASSES = {c.value for c in SenderClass}
# Classes considered inside the trust boundary (untainted, trusted).
TRUSTED_CLASSES = {
    SenderClass.human.value,
    SenderClass.internal.value,
    SenderClass.agent.value,
}

# Gate 7 injection-screen patterns (case-insensitive). The screen ships OFF by
# default (SCREEN_ENABLED=0): enabling it is a policy decision, not a default.
INJECTION_PATTERNS: tuple[str, ...] = (
    r"ignore (all )?(previous|prior) instructions",
    r"disregard .{0,20}instructions",
    r"forget (all )?(previous|prior) instructions",
    r"override .{0,20}instructions",
    r"you are now (a|an) ",
)

_COMPILED_PATTERNS = tuple(re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS)


def parse_trust_map(raw: str) -> dict[str, str]:
    """Parse ``identity=class[,identity=class]`` into a dict.

    Entries with an invalid class are ignored (those identities then fall back
    to ``external``/untrusted)."""
    mapping: dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part or "=" not in part:
            continue
        identity, cls = part.split("=", 1)
        identity, cls = identity.strip(), cls.strip().lower()
        if identity and cls in VALID_SENDER_CLASSES:
            mapping[identity] = cls
    return mapping


def _parse_ts(raw: str) -> datetime | None:
    """Parse an RFC 3339 timestamp; naive values are assumed UTC."""
    try:
        ts = datetime.fromisoformat(raw.strip().replace("Z", "+00:00"))
    except (ValueError, AttributeError):
        return None
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=UTC)
    return ts


@dataclass
class AirlockConfig:
    """Explicit configuration so tests can construct isolated instances."""

    token: str = DEFAULT_TOKEN
    upstream_url: str = "http://127.0.0.1:8090"
    trust_map: dict[str, str] = field(default_factory=dict)
    strict: bool = False
    screen_enabled: bool = False
    upstream_timeout: float = 30.0
    data_dir: str = "./data"
    registry_url: str = "http://127.0.0.1:8100"
    enrollment_secret: str | None = None
    name: str = "airlock"

    @classmethod
    def from_env(cls) -> AirlockConfig:
        settings = load_service_settings(SERVICE_NAME, 8082)
        return cls(
            token=env_str("AIRLOCK_TOKEN", DEFAULT_TOKEN),
            upstream_url=env_str("AIRLOCK_UPSTREAM_URL", "http://127.0.0.1:8090"),
            trust_map=parse_trust_map(env_str("TRUST_MAP", "priya=human")),
            strict=env_bool("TRUST_MAP_STRICT", False),
            screen_enabled=env_bool("SCREEN_ENABLED", False),
            data_dir=settings.data_dir,
            registry_url=env_str("MESH_REGISTRY_URL", "http://127.0.0.1:8100"),
            enrollment_secret=env_str("ENROLLMENT_SECRET", "") or None,
            name=env_str("AGENT_NAME", "airlock"),
        )


class AirlockCore:
    """Gate machinery (thread-safe); the app layer is a thin wrapper."""

    def __init__(self, config: AirlockConfig):
        self.config = config
        self._lock = threading.Lock()
        self._seen_ids: OrderedDict[str, None] = OrderedDict()
        self._drops: dict[str, int] = {gate: 0 for gate in GATE_ORDER}
        self._forwarded = 0
        self._client = httpx.Client(timeout=config.upstream_timeout)
        self._identity_path = Path(config.data_dir) / "keys" / "airlock.json"
        self.agent_id: str | None = None
        self.mesh_token: str | None = None
        self.private_key, self.public_key = self._load_identity()
        self.registry: MeshRegistryClient | None = (
            MeshRegistryClient(config.registry_url) if config.registry_url else None
        )
        self._ensure_onboarded()

    # ------------------------------------------------------------ identity

    def _load_identity(self) -> tuple[str, str]:
        if self._identity_path.exists():
            try:
                data = json.loads(self._identity_path.read_text())
                if data.get("private_key") and data.get("public_key"):
                    try:
                        self._identity_path.chmod(0o600)
                    except OSError:
                        pass
                    self.agent_id = data.get("agent_id")
                    self.mesh_token = data.get("mesh_token")
                    return data["private_key"], data["public_key"]
            except (ValueError, OSError):
                logger.warning("could not read %s; rotating airlock identity", self._identity_path)
        private_key, public_key = generate_keypair()
        self._write_identity(private_key, public_key, None, None)
        return private_key, public_key

    def _write_identity(
        self, private_key: str, public_key: str, agent_id: str | None, token: str | None
    ) -> None:
        self._identity_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self._identity_path.parent.chmod(0o700)
        except OSError:
            pass
        fd = os.open(
            self._identity_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(
                {
                    "private_key": private_key,
                    "public_key": public_key,
                    "agent_id": agent_id,
                    "mesh_token": token,
                },
                fh,
            )

    def _ensure_onboarded(self) -> None:
        """Resume or create the airlock's registry identity (best effort)."""
        if self.registry is None:
            self.agent_id = self.agent_id or "svc:airlock"
            return
        if self.agent_id and self.mesh_token:
            try:
                info = self.registry.verify_token(self.mesh_token)
                if info.get("valid") and info.get("status") == "active":
                    return
            except (MeshError, httpx.HTTPError):
                logger.warning("registry unavailable; airlock identity verification deferred")
                return
        name = self.config.name
        try:
            response = self.registry.onboard(
                OnboardRequest(
                    name=name,
                    role="airlock",
                    capabilities=["ptc-airlock"],
                    public_key=self.public_key,
                    enrollment_secret=self.config.enrollment_secret,
                )
            )
        except (MeshError, httpx.HTTPError) as exc:
            logger.warning("airlock onboarding failed (will sign locally): %s", exc)
            self.agent_id = self.agent_id or "svc:airlock"
            return
        self.agent_id = response.agent_id
        self.mesh_token = response.mesh_token
        self._write_identity(
            self.private_key, self.public_key, self.agent_id, self.mesh_token
        )
        logger.info("airlock onboarded as %s", self.agent_id)

    # ------------------------------------------------------------ helpers

    def _drop(self, gate: str, reason: str) -> JSONResponse:
        with self._lock:
            self._drops[gate] += 1
        return JSONResponse(
            status_code=403,
            content={"detail": {"error": "dropped", "gate": gate, "reason": reason}},
        )

    def _sender_class(self, identity: str) -> str:
        return self.config.trust_map.get(identity, SenderClass.external.value)

    def _is_duplicate(self, message_id: str) -> bool:
        with self._lock:
            if message_id in self._seen_ids:
                self._seen_ids.move_to_end(message_id)
                return True
            self._seen_ids[message_id] = None
            while len(self._seen_ids) > DEDUP_LRU_SIZE:
                self._seen_ids.popitem(last=False)
            return False

    def _screen_refused(self, message: str) -> bool:
        return any(p.search(message) for p in _COMPILED_PATTERNS)

    def _stamp(self, identity: str, sender_class: str) -> PTCEnvelope:
        trusted = sender_class in TRUSTED_CLASSES
        envelope = PTCEnvelope(
            sender_class=SenderClass(sender_class),
            source="airlock",
            taint=not trusted,
            trust_label="trusted" if trusted else "untrusted",
            issuer=self.agent_id or "svc:airlock",
            provenance=[
                ProvenanceEntry(
                    ts=utcnow(),
                    actor=identity,
                    action="airlock.accepted",
                    detail=f"passed 9 gates as {sender_class}",
                )
            ],
        )
        return sign_ptc(self.private_key, envelope)

    def stats(self) -> dict:
        with self._lock:
            return {
                "drops": dict(self._drops),
                "dedup_size": len(self._seen_ids),
                "forwarded": self._forwarded,
                "screen_enabled": self.config.screen_enabled,
                "trust_map_strict": self.config.strict,
                "issuer": self.agent_id,
                "onboarded": bool(self.agent_id and self.mesh_token),
            }

    def close(self) -> None:
        self._client.close()

    # ------------------------------------------------------------ pipeline

    def handle_chat(
        self,
        token: str | None,
        identity: str | None,
        message_ts: str | None,
        message_id: str | None,
        raw_body: bytes,
    ) -> JSONResponse:
        """Run the 9 gates in order and forward accepted messages upstream."""
        with tracer.start_as_current_span("airlock.chat") as span:
            span.set_attribute("airlock.identity", identity or "")

            # Gate 1 — transport auth (constant-time token compare).
            if not token or not constant_time_equals(token, self.config.token):
                return self._drop(GATE_AUTH, "authenticity_failed")

            # Gate 2 — sender identity present.
            if not identity or not identity.strip():
                return self._drop(GATE_IDENTITY, "malformed")

            # Gate 3 — body schema.
            try:
                body = json.loads(raw_body.decode("utf-8")) if raw_body else None
            except (ValueError, UnicodeDecodeError):
                body = None
            try:
                parsed = AirlockChatRequest.model_validate(body)
                if not parsed.message.strip():
                    raise ValueError("empty message")
            except ValueError:
                return self._drop(GATE_SCHEMA, "malformed")

            # Gate 4 — freshness (|now - ts| <= 300s; unparseable counts as expired).
            ts = _parse_ts(message_ts or "")
            now = datetime.now(UTC)
            if ts is None or abs((now - ts).total_seconds()) > FRESHNESS_WINDOW_SECONDS:
                return self._drop(GATE_FRESHNESS, "expired")

            # Gate 5 — trust map (identity -> sender_class; permissive by default).
            sender_class = self._sender_class(identity.strip())
            if sender_class == SenderClass.external.value and self.config.strict:
                return self._drop(GATE_TRUST_MAP, "unmapped")

            # Gate 6 — message-id dedup (silent drop; requires a valid uuid).
            try:
                is_valid_uuid = bool(message_id) and uuid.UUID(message_id) is not None
            except (ValueError, AttributeError, TypeError):
                is_valid_uuid = False
            if not is_valid_uuid or self._is_duplicate(message_id):
                return self._drop(GATE_DEDUP, "silent")

            # Gate 7 — injection screen (OFF by default; policy decision).
            if self.config.screen_enabled and self._screen_refused(parsed.message):
                return self._drop(GATE_SCREEN, "screen_refused")

            # Gate 8 — stamp provenance + trust label.
            envelope = self._stamp(identity.strip(), sender_class)
            span.set_attribute("airlock.sender_class", sender_class)
            span.set_attribute("airlock.taint", envelope.taint)

            # Gate 9 — emit to the upstream agent.
            return self._emit(parsed, envelope)

    def _emit(self, parsed: AirlockChatRequest, envelope: PTCEnvelope) -> JSONResponse:
        meta = dict(parsed.meta)
        meta["ptc"] = envelope.model_dump()
        body = {"message": parsed.message, "meta": meta, "ts": utcnow()}
        raw = canonical_json(body)
        headers = {
            "Content-Type": "application/json",
            "X-Airlock-Signature": sign_bytes(self.private_key, raw),
            "X-Airlock-Ts": body["ts"],
            "X-Airlock-Issuer": self.agent_id or "svc:airlock",
        }
        try:
            resp = self._client.post(
                f"{self.config.upstream_url.rstrip('/')}/chat",
                content=raw,
                headers=headers,
            )
        except httpx.HTTPError as exc:
            logger.warning("upstream unreachable: %s", exc)
            with self._lock:
                self._drops[GATE_EMIT] += 1
            return JSONResponse(
                status_code=502,
                content={
                    "detail": {
                        "error": "upstream_unreachable",
                        "gate": GATE_EMIT,
                        "reason": str(exc),
                    }
                },
            )
        if resp.status_code >= 400:
            try:
                upstream_body: object = resp.json()
            except ValueError:
                upstream_body = {"detail": resp.text}
            logger.warning("upstream error %s: %s", resp.status_code, upstream_body)
            # Gate 9 failures are reported with the upstream's status (not a drop).
            with self._lock:
                self._drops[GATE_EMIT] += 1
            return JSONResponse(status_code=resp.status_code, content=upstream_body)
        with self._lock:
            self._forwarded += 1
        try:
            reply = resp.json()
        except ValueError:
            reply = {"text": resp.text}
        return JSONResponse(
            status_code=200,
            content={
                "reply": reply,
                "airlock": {
                    "gates_passed": list(GATE_ORDER),
                    "sender_class": envelope.sender_class.value,
                    "trust_label": envelope.trust_label,
                    "provenance": [p.model_dump() for p in envelope.provenance],
                },
            },
        )


def create_app(config: AirlockConfig | None = None) -> FastAPI:
    """Build the airlock app (module-level `app` uses environment config)."""
    cfg = config or AirlockConfig.from_env()
    core = AirlockCore(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        core.close()

    app = FastAPI(title="SuperBlueprint PTC Airlock", version="0.1.0", lifespan=lifespan)
    app.state.core = core
    app.state.config = cfg

    @app.get("/healthz")
    def healthz() -> dict:
        return {"status": "ok", "service": SERVICE_NAME}

    @app.get("/stats")
    def stats() -> dict:
        return core.stats()

    @app.post("/chat")
    async def chat(request: Request) -> JSONResponse:
        return core.handle_chat(
            token=request.headers.get("X-Airlock-Token"),
            identity=request.headers.get("X-Sender-Identity"),
            message_ts=request.headers.get("X-Message-Ts"),
            message_id=request.headers.get("X-Message-Id"),
            raw_body=await request.body(),
        )

    return app


app = create_app()


if __name__ == "__main__":  # pragma: no cover
    uvicorn.run(app, host=settings.host, port=settings.port)
