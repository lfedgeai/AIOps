"""Broker egress policy for A2A messages.

Agents never publish to the mesh bus directly. They hand the broker a plaintext
publish request; the broker applies this policy, redacts proprietary fields,
seals the payload, signs the envelope with the broker key, and relays it to the
bus. The bus accepts publishes only from the authenticated broker.

The redaction list is a reference policy, not a full DLP engine. It removes
common cost, margin, and internal-note fields at any nesting depth. A production
deployment should replace it with an OPA policy or a dedicated DLP service.
"""

from __future__ import annotations

from typing import Any

from superbp_common.crypto import canonical_json

MAX_PAYLOAD_BYTES = 64 * 1024

# P2P message types an agent may publish.
ALLOWED_P2P_TYPES = frozenset({"rfq.request", "route.request", "rfq.quote", "route.quote"})

# Broadcast types an agent may publish. The bus enforces the same allowlist.
ALLOWED_BROADCAST_TYPES = frozenset({"task.completed", "task.failed", "mesh.announcement"})

# Proprietary fields stripped from every outbound payload, at any depth.
SENSITIVE_KEYS = frozenset(
    {
        "base_cost",
        "cost_basis",
        "cost_price",
        "floor_price",
        "internal_note",
        "internal_notes",
        "margin",
        "margin_pct",
        "max_discount",
        "reserve_price",
        "supplier_cost",
        "unit_cost",
        "wholesale_cost",
    }
)


class EgressPolicyError(ValueError):
    """The publish request violates the broker egress policy."""


def _redact(value: Any, path: tuple[str, ...], redactions: list[str]) -> Any:
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for raw_key, item in value.items():
            key = str(raw_key)
            if key.lower() in SENSITIVE_KEYS:
                redactions.append(".".join((*path, key)))
                continue
            out[key] = _redact(item, (*path, key), redactions)
        return out
    if isinstance(value, list):
        return [
            _redact(item, (*path, f"[{index}]"), redactions)
            for index, item in enumerate(value)
        ]
    return value


def redact_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return a redacted copy of ``payload`` and the JSON paths that were removed."""
    redactions: list[str] = []
    redacted = _redact(payload, (), redactions)
    if not isinstance(redacted, dict):  # defensive: the request model enforces a dict
        raise EgressPolicyError("payload must be an object")
    return redacted, redactions


def validate_publish(to_agent: str, msg_type: str, seal: str, payload: dict[str, Any]) -> None:
    """Validate routing, type, and size. Raise ``EgressPolicyError`` on a violation."""
    if not to_agent:
        raise EgressPolicyError("to_agent is required")
    if not msg_type:
        raise EgressPolicyError("msg_type is required")
    if seal not in {"p2p", "group"}:
        raise EgressPolicyError("seal must be p2p or group")

    if to_agent == "*":
        if msg_type not in ALLOWED_BROADCAST_TYPES:
            raise EgressPolicyError(f"broadcast not allowed for msg_type {msg_type!r}")
        if seal != "group":
            raise EgressPolicyError("broadcasts must use group sealing")
    else:
        if msg_type not in ALLOWED_P2P_TYPES:
            raise EgressPolicyError(f"p2p publish not allowed for msg_type {msg_type!r}")
        if seal != "p2p":
            raise EgressPolicyError("point-to-point messages must use p2p sealing")

    size = len(canonical_json(payload))
    if size > MAX_PAYLOAD_BYTES:
        raise EgressPolicyError(f"payload too large: {size} > {MAX_PAYLOAD_BYTES} bytes")
