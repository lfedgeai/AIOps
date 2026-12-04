"""Persistent state for mesh-registry: agent records, mesh tokens, signing secret.

Everything lives under SUPERBP_DATA_DIR:

    registry.json         {"agents": {agent_id: AgentRecord},
                           "tokens": {agent_id: {"token", "expires_at"}}}
    registry-secret.txt   random 32-byte hex, generated once — tokens minted with
                          it stay valid across restarts
"""

from __future__ import annotations

import json
import os
import secrets
import threading
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from superbp_common.config import env_int
from superbp_common.crypto import mint_token
from superbp_common.crypto import verify_token as verify_signed_token
from superbp_common.schemas import AgentRecord, AgentStatus
from superbp_common.storage import atomic_write_text

DEFAULT_TOKEN_TTL_SECONDS = 24 * 60 * 60


def _atomic_write(path: Path, text: str, mode: int = 0o600) -> None:
    """Write text to path atomically, private by default."""
    atomic_write_text(path, text, mode=mode)


class RegistryStore:
    """Thread-safe registry state, persisted as JSON with atomic writes."""

    def __init__(self, data_dir: str | Path, token_ttl_seconds: int | None = None) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "registry.json"
        self.secret_path = self.data_dir / "registry-secret.txt"
        self.token_ttl_seconds = (
            token_ttl_seconds
            if token_ttl_seconds is not None
            else env_int("TOKEN_TTL_SECONDS", DEFAULT_TOKEN_TTL_SECONDS)
        )
        self.lock = threading.RLock()
        self.agents: dict[str, AgentRecord] = {}
        self.tokens: dict[str, dict[str, str]] = {}  # agent_id -> {token, expires_at}
        self._secret = ""
        self._load()
        self._load_or_create_secret()

    # ------------------------------------------------------------ persistence

    def _load(self) -> None:
        if not self.path.exists():
            return
        raw = json.loads(self.path.read_text(encoding="utf-8"))
        self.agents = {
            rec["agent_id"]: AgentRecord.model_validate(rec)
            for rec in raw.get("agents", {}).values()
        }
        # Older files stored the raw bearer token. Keep only the expiry: the
        # token is deterministic HMAC(secret, agent_id) and is re-verified.
        self.tokens = {
            aid: {"expires_at": entry["expires_at"]}
            for aid, entry in raw.get("tokens", {}).items()
            if "expires_at" in entry
        }

    def _load_or_create_secret(self) -> None:
        if self.secret_path.exists():
            secret = self.secret_path.read_text(encoding="utf-8").strip()
            if secret:
                self._secret = secret
                return
        self._secret = secrets.token_hex(32)
        fd = os.open(
            self.secret_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600
        )
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(self._secret + "\n")
        try:
            os.chmod(self.secret_path, 0o600)
        except OSError:
            pass  # best effort on exotic filesystems

    def persist(self) -> None:
        payload = {
            "agents": {aid: rec.model_dump() for aid, rec in self.agents.items()},
            "tokens": self.tokens,
        }
        _atomic_write(self.path, json.dumps(payload, indent=2))

    @property
    def secret(self) -> str:
        """The registry HMAC secret (never leaves the owning process)."""
        return self._secret

    # ------------------------------------------------------------ agents

    def get(self, agent_id: str) -> AgentRecord | None:
        with self.lock:
            return self.agents.get(agent_id)

    def find_active_by_name(self, name: str) -> AgentRecord | None:
        with self.lock:
            for record in self.agents.values():
                if record.name == name and record.status == AgentStatus.active:
                    return record
        return None

    def add_agent(self, record: AgentRecord, mesh_token: str, expires_at: str) -> None:
        """Store a new AgentRecord plus its token and persist atomically."""
        with self.lock:
            self.agents[record.agent_id] = record
            self.tokens[record.agent_id] = {"expires_at": expires_at}
            self.persist()

    def retire(self, agent_id: str) -> None:
        """Mark an agent retired and invalidate its tokens."""
        with self.lock:
            record = self.agents.get(agent_id)
            if record is not None:
                record.status = AgentStatus.retired
            self.tokens.pop(agent_id, None)
            self.persist()

    # ------------------------------------------------------------ tokens

    def mint_and_store_token(self, agent_id: str) -> tuple[str, str]:
        """Mint a mesh token for agent_id; returns (token, expires_at).

        Callers persist via add_agent(); the token entry is written alongside the
        agent record in one atomic save.
        """
        token = mint_token(self._secret, agent_id)
        expires_at = (datetime.now(UTC) + timedelta(seconds=self.token_ttl_seconds)).isoformat()
        self.tokens[agent_id] = {"expires_at": expires_at}
        return token, expires_at

    def verify(self, token: str) -> dict[str, Any]:
        """Full token check: HMAC, existence, expiry, active status.

        The raw token is never persisted; it is deterministically re-derived from
        the registry secret and the agent_id. Fast and in-memory — the other mesh
        services call POST /v1/tokens/verify on every authenticated request and
        cache the result for 30 s.
        """
        with self.lock:
            agent_id = verify_signed_token(self._secret, token)
            if agent_id is None:
                return {"valid": False}
            record = self.agents.get(agent_id)
            result: dict[str, Any] = {
                "valid": False,
                "agent_id": agent_id,
                "name": record.name if record else None,
                "status": record.status.value if record else None,
            }
            if record is None:
                return result
            entry = self.tokens.get(agent_id)
            if entry is None:
                return result
            try:
                expired = datetime.now(UTC) >= datetime.fromisoformat(entry["expires_at"])
            except ValueError:
                expired = True
            if expired or record.status != AgentStatus.active:
                return result
            result["valid"] = True
            return result
