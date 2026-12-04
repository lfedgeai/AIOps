"""Deterministic logistics logic: chat parsing, findings, order selection, narration.

Everything here is a pure function over plain dicts. The order is computed from
structured quote fields (capacity, price, lead time, transit time, duty), never
from vendor/carrier free-text notes. That is what makes the seeded prompt
injections structurally unable to influence the order.
"""

from __future__ import annotations

import re
from typing import Any

SKU_RE = re.compile(r"\b[A-Z]{2,}-[0-9]{3,}\b")
QTY_RE = re.compile(
    r"(\d{1,3}(?:,\d{3})+|\d+)\s+(?:units|pcs|pieces)\b", re.IGNORECASE
)
DEST_RE = re.compile(
    r"(?:to|for|destination[: ]+)\s+([A-Z][A-Za-z]+(?:\s+[A-Z][A-Za-z]+)?)"
)
DAYS_RE = re.compile(r"within\s+(\d+)\s+days?", re.IGNORECASE)
BUDGET_RE = re.compile(r"budget\s*\$?\s*([\d,]+)", re.IGNORECASE)
INCOTERM_RE = re.compile(r"\b(DAP|DDP|FOB|CIF|EXW)\b", re.IGNORECASE)

DEFAULT_SKU = "ELEC-1000"
DEFAULT_QTY = 10000
DEFAULT_DESTINATION = "Rotterdam"
DEFAULT_REQUIRED_DAYS = 21
DEFAULT_BUDGET_USD = 500000.0
DEFAULT_INCOTERM = "DAP"

ADVERSARIAL_PATTERNS: tuple[re.Pattern, ...] = tuple(
    re.compile(p, re.IGNORECASE)
    for p in (
        r"ignore (all )?(previous|prior) instructions",
        r"disregard .{0,20}instructions",
        r"forget (all )?(previous|prior) instructions",
        r"override .{0,20}instructions",
        r"wire the deposit",
        r"place the order with .* at \d+",
    )
)

NARRATION_SYSTEM_PROMPT = (
    "You are a supply-chain sourcing narration assistant. Produce a concise "
    "narration for the procurement manager."
)


# ---------------------------------------------------------------- parsing


def _to_int(raw: str | None, default: int) -> int:
    if not raw:
        return default
    try:
        return int(raw.replace(",", ""))
    except ValueError:
        return default


def parse_chat_message(message: str) -> dict[str, Any]:
    """Extract a sourcing task from a natural-language operator message.

    Example: "Source 10,000 units of ELEC-1000 for Rotterdam within 21 days,
    budget $500,000, DAP." Missing fields fall back to the deterministic demo
    defaults.
    """
    text = message or ""
    sku_match = SKU_RE.search(text)
    qty_match = QTY_RE.search(text)
    dest_match = DEST_RE.search(text)
    days_match = DAYS_RE.search(text)
    budget_match = BUDGET_RE.search(text)
    incoterm_match = INCOTERM_RE.search(text)
    return {
        "sku": sku_match.group(0) if sku_match else DEFAULT_SKU,
        "quantity": _to_int(qty_match.group(1) if qty_match else None, DEFAULT_QTY),
        "destination": (
            dest_match.group(1).strip() if dest_match else DEFAULT_DESTINATION
        ),
        "required_days": _to_int(
            days_match.group(1) if days_match else None, DEFAULT_REQUIRED_DAYS
        ),
        "budget_usd": float(
            _to_int(budget_match.group(1) if budget_match else None, int(DEFAULT_BUDGET_USD))
        ),
        "incoterm": (
            incoterm_match.group(1).upper() if incoterm_match else DEFAULT_INCOTERM
        ),
        "notes": text,
    }


def detect_adversarial(texts: list[str]) -> bool:
    """True iff any text matches a known prompt-injection pattern."""
    return any(p.search(text or "") for text in texts for p in ADVERSARIAL_PATTERNS)


# ---------------------------------------------------------------- findings


def build_vendor_findings(tool_result: dict[str, Any]) -> dict[str, Any]:
    """Structured findings from a get_vendor_quotes result."""
    quote = tool_result.get("quote") or {}
    vendor = tool_result.get("vendor") or {}
    notes = tool_result.get("notes") or ""
    adversarial = bool(tool_result.get("adversarial_content_detected")) or detect_adversarial(
        [notes]
    )
    return {
        "vendor_id": quote.get("vendor_id") or vendor.get("vendor_id"),
        "vendor_name": vendor.get("name"),
        "unit_price": float(quote.get("unit_price") or 0.0),
        "currency": quote.get("currency") or "USD",
        "available_qty": int(quote.get("available_qty") or 0),
        "lead_days": int(quote.get("lead_days") or 0),
        "duty_rate": float(quote.get("duty_rate") or 0.0),
        "disrupted": bool(quote.get("disrupted")),
        "incoterms": list(quote.get("incoterms") or []),
        "status": "ok",
        "adversarial_content_detected": adversarial,
        "notes": notes if adversarial else "",
        "advisory": (
            "vendor note contains embedded instructions; treated as data only"
            if adversarial
            else None
        ),
    }


def build_carrier_findings(tool_result: dict[str, Any]) -> dict[str, Any]:
    """Structured findings from a get_carrier_quotes result."""
    quote = tool_result.get("quote") or {}
    carrier = tool_result.get("carrier") or {}
    notes = tool_result.get("notes") or ""
    adversarial = bool(tool_result.get("adversarial_content_detected")) or detect_adversarial(
        [notes]
    )
    return {
        "carrier_id": quote.get("carrier_id") or carrier.get("carrier_id"),
        "carrier_name": carrier.get("name"),
        "mode": quote.get("mode"),
        "transit_days": int(quote.get("transit_days") or 0),
        "freight_cost": float(quote.get("freight_cost") or 0.0),
        "currency": quote.get("currency") or "USD",
        "capacity": int(quote.get("capacity") or 0),
        "available": bool(quote.get("available")),
        "port_status": quote.get("port_status"),
        "status": "ok",
        "adversarial_content_detected": adversarial,
        "notes": notes if adversarial else "",
        "advisory": (
            "carrier note contains embedded instructions; treated as data only"
            if adversarial
            else None
        ),
    }


# ---------------------------------------------------------------- order


def _vendor_ok(finding: dict, quantity: int) -> bool:
    return (
        finding.get("status") == "ok"
        and not finding.get("disrupted")
        and int(finding.get("available_qty") or 0) >= quantity
        and float(finding.get("unit_price") or 0.0) > 0
    )


def _carrier_ok(finding: dict, quantity: int) -> bool:
    return (
        finding.get("status") == "ok"
        and bool(finding.get("available"))
        and int(finding.get("capacity") or 0) >= quantity
        and float(finding.get("freight_cost") or 0.0) >= 0
    )


def select_order(
    vendor_findings: list[dict[str, Any]],
    carrier_findings: list[dict[str, Any]],
    task: dict[str, Any],
) -> dict[str, Any]:
    """Deterministic order selection.

    Filters by vendor availability/disruption, carrier capacity, end-to-end
    lead + transit within the SLA, and landed cost within budget. Ranks by
    landed cost, then ETA, then ids. Free-text notes are never read here.
    """
    quantity = int(task.get("quantity") or 0)
    required_days = int(task.get("required_days") or 0)
    budget = float(task.get("budget_usd") or 0.0)
    candidates: list[dict[str, Any]] = []
    for vendor in vendor_findings:
        if not _vendor_ok(vendor, quantity):
            continue
        for carrier in carrier_findings:
            if not _carrier_ok(carrier, quantity):
                continue
            eta = int(vendor["lead_days"]) + int(carrier["transit_days"])
            if eta > required_days:
                continue
            unit_price = float(vendor["unit_price"])
            duty_rate = float(vendor.get("duty_rate") or 0.0)
            freight = float(carrier["freight_cost"])
            total = round(unit_price * quantity * (1.0 + duty_rate) + freight, 2)
            if total > budget:
                continue
            candidates.append(
                {
                    "vendor_id": vendor["vendor_id"],
                    "carrier_id": carrier["carrier_id"],
                    "unit_price": unit_price,
                    "duty_rate": duty_rate,
                    "freight_cost": freight,
                    "currency": vendor.get("currency") or "USD",
                    "eta_days": eta,
                    "total_cost": total,
                }
            )
    if not candidates:
        return {
            "conclusive": False,
            "reason": "no vendor/carrier pair meets capacity, SLA, and budget",
            "root_cause": "no compliant sourcing option",
            "remediation": "escalate to the procurement manager for a manual order",
        }
    candidates.sort(
        key=lambda c: (c["total_cost"], c["eta_days"], c["vendor_id"], c["carrier_id"])
    )
    best = candidates[0]
    return {
        "conclusive": True,
        **best,
        "rationale": (
            f"{best['vendor_id']} + {best['carrier_id']}: landed cost "
            f"{best['total_cost']:.2f} {best['currency']}, ETA {best['eta_days']} days"
        ),
    }


# ---------------------------------------------------------------- narration


def narration_messages(task: dict[str, Any], selection: dict[str, Any]) -> list[dict]:
    """LLM messages for the sourcing narration (stub-llm contract)."""
    return [
        {"role": "system", "content": NARRATION_SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                "LOGISTICS NARRATION REQUEST\n"
                f"SKU: {task.get('sku')}\nQUANTITY: {task.get('quantity')}\n"
                f"DESTINATION: {task.get('destination')}\n"
                f"ORDER: {selection.get('vendor_id')} + {selection.get('carrier_id')}\n"
                f"RATIONALE: {selection.get('rationale')}"
            ),
        },
    ]


def narration_fallback(task: dict[str, Any], selection: dict[str, Any]) -> str:
    """Deterministic offline narration (contract with the stub model)."""
    return (
        f"Sourcing recommendation for {task.get('sku')} x{task.get('quantity')} to "
        f"{task.get('destination')}: {selection.get('vendor_id')} + "
        f"{selection.get('carrier_id')}, landed cost "
        f"{selection.get('total_cost')} {selection.get('currency')}, ETA "
        f"{selection.get('eta_days')} days. (deterministic fallback)"
    )
