"""Environment-based configuration helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass

# Demo default for broker-authenticated bus publishes. Production must override it.
DEFAULT_BUS_EGRESS_TOKEN = "bus-egress-demo-token"


def env_str(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None or value == "" else value


def env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, "") or default)
    except ValueError:
        return default


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class ServiceSettings:
    name: str
    host: str
    port: int
    data_dir: str


def load_service_settings(name: str, default_port: int) -> ServiceSettings:
    """Standard service settings from the environment (see docs/CONTRACTS.md)."""
    return ServiceSettings(
        name=name,
        host="0.0.0.0",
        port=env_int("PORT", default_port),
        data_dir=env_str("SUPERBP_DATA_DIR", "./data"),
    )


def default_urls() -> dict[str, str]:
    """Default peer URLs (localhost); overridden in containers/k8s by env vars."""
    return {
        "registry": env_str("MESH_REGISTRY_URL", "http://127.0.0.1:8100"),
        "bus": env_str("MESH_BUS_URL", "http://127.0.0.1:8101"),
        "state": env_str("MESH_STATE_URL", "http://127.0.0.1:8102"),
        "hitl": env_str("MESH_HITL_URL", "http://127.0.0.1:8103"),
        "broker": env_str("BROKER_URL", "http://127.0.0.1:8080"),
        "mcp_tools": env_str("MCP_TOOLS_URL", "http://127.0.0.1:8095"),
        # canonical name; CORE_SYSTEMS_URL remains an accepted alias for older
        # deployments and scripts.
        "logistics_participants_core_systems": env_str(
            "LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL",
            env_str("CORE_SYSTEMS_URL", "http://127.0.0.1:8096"),
        ),
        "factory_edge": env_str(
            "CORE_SYSTEMS_URL",
            env_str("LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL", "http://127.0.0.1:8096"),
        ),
        "llm": env_str("SUPERBP_LLM_URL", "http://127.0.0.1:4000"),
    }
