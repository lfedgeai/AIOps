"""Role behaviors: vendor/carrier quote handling and the buyer task flow.

Vendors and carriers answer RFQs with a broker-mediated read of their OWN
organisation's system under a federated session grant, then reply p2p with
structured findings plus their own signed PTC envelope. The buyer runs the
full collaboration protocol: task session → discovery → session grants →
RFQ → deterministic order → broker-gated write → HITL approval → verification
→ broadcast.

The session token never leaves the owner's organisation: cross-org helpers
reference the session by id and their own broker verifies the owner broker's
signed grant. The helper broker returns a signed read receipt to the owner
broker (through the airlocks), and it is that receipt — not any sender-asserted
label — that taints the task session when data crossed an organisation
boundary. The buyer's irreversible order is therefore held for human approval
even if it omits the PTC envelopes.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import httpx
from superbp_common.crypto import sign_ptc
from superbp_common.mesh_client import BrokerClient, MeshError, StateClient
from superbp_common.schemas import ProvenanceEntry, PTCEnvelope, utcnow

from .runtime import AgentRuntime
from .synthesis import (
    build_carrier_findings,
    build_vendor_findings,
    narration_fallback,
    narration_messages,
    select_order,
)

logger = logging.getLogger("logistics_agents.behavior")

TRANSPORT_ERRORS = (MeshError, httpx.HTTPError)


def _failed_reply(task_id: str, error: str) -> dict:
    return {"task_id": task_id, "status": "failed", "error": error}


def _own_envelope(rt: AgentRuntime, source: str) -> PTCEnvelope:
    """Sign a PTC envelope as the calling agent's organisation.

    The agent trusts its own internal systems, so the envelope is untainted
    inside its organisation. The receiver applies its own boundary when the
    data crosses organisations.
    """
    env = PTCEnvelope(
        sender_class="agent",
        source=source,
        taint=False,
        trust_label="trusted",
        issuer=rt.agent_id,
        org=rt.config.org or "",
        provenance=[
            ProvenanceEntry(
                ts=utcnow(),
                actor=rt.config.name,
                action="agent.internal_read",
                detail=f"internal read in org {rt.config.org or 'unknown'}",
            )
        ],
    )
    return sign_ptc(rt.private_key or "", env)


# ---------------------------------------------------------------- helpers


def vendor_quote_reply(
    rt: AgentRuntime, broker: BrokerClient, payload: dict[str, Any], vendor_id: str
) -> dict:
    """Vendor helper: read the vendor quote through the broker.

    The RFQ references the task session by id; the helper's own org broker
    holds the session grant delivered by the task owner and executes the read
    against this organisation's system."""
    task_id = str(payload.get("task_id") or "unknown")
    if not payload.get("sku"):
        return _failed_reply(task_id, "rfq.request missing sku")
    try:
        result = broker.call(
            session_id=payload.get("session_id") or f"vendor:{task_id}",
            session_token=payload.get("session_token"),
            tool="get_vendor_quotes",
            args={
                "vendor_id": vendor_id,
                "sku": payload["sku"],
                "quantity": int(payload.get("quantity") or 0),
            },
        )
    except TRANSPORT_ERRORS as exc:
        return _failed_reply(task_id, f"broker unreachable: {exc}")
    if result.status != "ok":
        return _failed_reply(task_id, result.reason or f"broker status {result.status}")
    reply: dict[str, Any] = {
        "task_id": task_id,
        "status": "ok",
        "vendor_id": vendor_id,
        "findings": build_vendor_findings(result.result or {}),
    }
    reply["ptc"] = _own_envelope(rt, "get_vendor_quotes").model_dump()
    return reply


def carrier_quote_reply(
    rt: AgentRuntime, broker: BrokerClient, payload: dict[str, Any], carrier_id: str
) -> dict:
    """Carrier helper: read the carrier quote through the broker (session grant)."""
    task_id = str(payload.get("task_id") or "unknown")
    if not payload.get("destination"):
        return _failed_reply(task_id, "route.request missing destination")
    try:
        result = broker.call(
            session_id=payload.get("session_id") or f"carrier:{task_id}",
            session_token=payload.get("session_token"),
            tool="get_carrier_quotes",
            args={
                "carrier_id": carrier_id,
                "origin": payload.get("origin") or "APAC",
                "destination": payload["destination"],
                "quantity": int(payload.get("quantity") or 0),
            },
        )
    except TRANSPORT_ERRORS as exc:
        return _failed_reply(task_id, f"broker unreachable: {exc}")
    if result.status != "ok":
        return _failed_reply(task_id, result.reason or f"broker status {result.status}")
    reply: dict[str, Any] = {
        "task_id": task_id,
        "status": "ok",
        "carrier_id": carrier_id,
        "findings": build_carrier_findings(result.result or {}),
    }
    reply["ptc"] = _own_envelope(rt, "get_carrier_quotes").model_dump()
    return reply


def handle_rfq(rt: AgentRuntime, message, payload: dict[str, Any]) -> None:
    """Vendor helper: process an RFQ and reply p2p."""
    rt.counters["rfqs_handled"] += 1
    reply = vendor_quote_reply(
        rt, rt.broker(), payload, rt.config.profile or rt.config.name
    )
    try:
        rt.send_quote(message.from_agent, "rfq.quote", reply)
    except TRANSPORT_ERRORS as exc:
        logger.warning("%s: could not send rfq.quote: %s", rt.config.name, exc)


def handle_route(rt: AgentRuntime, message, payload: dict[str, Any]) -> None:
    """Carrier helper: process a route request and reply p2p."""
    rt.counters["rfqs_handled"] += 1
    reply = carrier_quote_reply(
        rt, rt.broker(), payload, rt.config.profile or rt.config.name
    )
    try:
        rt.send_quote(message.from_agent, "route.quote", reply)
    except TRANSPORT_ERRORS as exc:
        logger.warning("%s: could not send route.quote: %s", rt.config.name, exc)


# ---------------------------------------------------------------- buyer


def _save_task_state(rt: AgentRuntime, task: dict, best_effort: bool = True) -> None:
    """Persist the task record to mesh-state (degrade gracefully on errors).

    Sandboxed agents reach mesh-state through the org broker's relay."""
    if not rt.token:
        return
    client = StateClient(
        rt.config.state_url, token=rt.token, relay_url=rt.config.broker_url
    )
    try:
        client.save(
            f"task:{task['task_id']}",
            kind="task",
            data={
                k: v
                for k, v in task.items()
                if k not in {"ptc", "session_token"}
            },
        )
    except TRANSPORT_ERRORS as exc:
        if not best_effort:
            raise
        logger.warning(
            "%s: state save failed for %s (continuing without persistence): %s",
            rt.config.name,
            task["task_id"],
            exc,
        )


def _discover(rt: AgentRuntime, capability: str) -> list:
    """Discover active peers by capability (records, not just ids: the buyer
    needs each helper's organisation to request session grants)."""
    try:
        agents = [
            a
            for a in rt.registry.list_agents(capability=capability)
            if a.agent_id != rt.agent_id
        ]
    except TRANSPORT_ERRORS as exc:
        logger.warning("%s: discovery failed for %s: %s", rt.config.name, capability, exc)
        return []
    return agents


def peer_payloads(
    results: dict[str, dict], expected_agents: set[str], kind: str
) -> dict[str, dict]:
    """Keep only quotes from the peers the task owner actually contacted.

    The bus authenticates the sender, but an active rogue agent can still send a
    signed ``rfq.quote`` with a valid ``task_id``. Trusting its payload would let
    it influence the order. Correlating ``from_agent`` with the discovered peers
    closes that path.
    """
    key = "vendor_id" if kind == "vendor" else "carrier_id"
    return {
        agent_id: payload
        for agent_id, payload in results.items()
        if agent_id in expected_agents and isinstance(payload, dict) and payload.get(key)
    }


def _envelopes_for_write(task: dict, *quote_payloads: dict) -> list[PTCEnvelope]:
    raw: list[dict] = []
    if task.get("ptc"):
        raw.append(task["ptc"])
    for payload in quote_payloads:
        if isinstance(payload, dict) and payload.get("ptc"):
            raw.append(payload["ptc"])
    envelopes: list[PTCEnvelope] = []
    for item in raw:
        try:
            envelopes.append(PTCEnvelope.model_validate(item))
        except ValueError:
            logger.warning("dropping malformed PTC envelope")
    return envelopes


def _narrate(rt: AgentRuntime, task: dict, selection: dict) -> str:
    fallback = narration_fallback(task, selection)
    return rt.llm.chat_with_fallback(
        narration_messages(task, selection), fallback
    )


def _poll_intent(broker: BrokerClient, intent_id: str, timeout: float):
    """Wait for an intent decision. Returns (outcome, intent|None)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            intent = broker.get_intent(intent_id)
        except TRANSPORT_ERRORS as exc:
            logger.warning("intent poll failed: %s", exc)
            intent = None
        if intent is None:
            return "missing", None
        status = intent.status.value
        if status in ("executed", "failed"):
            return status, intent
        if status == "rejected":
            return "rejected", intent
        time.sleep(2.0)
    return "timeout", None


def _fail_task(rt: AgentRuntime, task_id: str, reason: str, task: dict | None) -> None:
    try:
        rt.broadcast(
            "task.failed",
            {
                "task_id": task_id,
                "sku": (task or {}).get("sku"),
                "reason": reason,
            },
        )
    except TRANSPORT_ERRORS as exc:
        logger.warning("%s: could not broadcast task.failed: %s", rt.config.name, exc)
    finished = rt.tasks.finish(task_id, status="failed", result={"reason": reason})
    if finished:
        _save_task_state(rt, finished)


def process_task(rt: AgentRuntime, task: dict) -> None:
    """The buyer collaboration protocol (runs in a background thread)."""
    task_id = task["task_id"]
    try:
        _process_task_inner(rt, task)
    except Exception as exc:  # noqa: BLE001 — a task must always reach a terminal state
        logger.exception("task %s crashed", task_id)
        _fail_task(rt, task_id, f"internal error: {exc}", task)


def _process_task_inner(rt: AgentRuntime, task: dict) -> None:
    task_id = task["task_id"]
    rt.tasks.update(task_id, status="running")
    task = rt.tasks.get(task_id) or task
    _save_task_state(rt, task)
    broker = rt.broker()

    # 1. broker-owned task session: helpers and the owner share its taint state
    session = broker.create_task_session(task_id)
    task = rt.tasks.update(
        task_id, session_id=session.get("session_id"),
        session_token=session.get("session_token"),
    ) or task

    # 2. discover independent vendors and carriers by capability
    vendors = _discover(rt, "vendor-rfq")
    carriers = _discover(rt, "carrier-rfq")
    if not vendors or not carriers:
        _fail_task(
            rt,
            task_id,
            f"discovery failed (vendors={len(vendors)}, carriers={len(carriers)})",
            task,
        )
        return

    # 2b. federated cross-org reads: the owner broker signs one session grant
    #     per helper organisation and delivers it through the airlock control
    #     relay. Helpers then read their OWN organisation's system under the
    #     grant and return signed read receipts; the session token never
    #     crosses an organisation boundary.
    own_org = rt.config.org
    vendor_orgs = sorted({a.org for a in vendors if a.org and a.org != own_org})
    carrier_orgs = sorted({a.org for a in carriers if a.org and a.org != own_org})
    undelivered: list[dict] = []
    if vendor_orgs:
        undelivered += [
            g for g in broker.issue_grants(task_id, vendor_orgs, ["get_vendor_quotes"])
            if not g.get("delivered")
        ]
    if carrier_orgs:
        undelivered += [
            g
            for g in broker.issue_grants(task_id, carrier_orgs, ["get_carrier_quotes"])
            if not g.get("delivered")
        ]
    for entry in undelivered:
        logger.warning(
            "task %s: session grant for org %s was not delivered (%s); "
            "its helpers cannot read",
            task_id,
            entry.get("org"),
            entry.get("detail"),
        )

    # 3. send RFQ / route requests (p2p-sealed) referencing the task session;
    #    helpers present the session id, never the session token
    deadline = time.time() + rt.config.quote_timeout_seconds
    common = {
        "task_id": task_id,
        "sku": task.get("sku"),
        "quantity": task.get("quantity"),
        "destination": task.get("destination"),
        "required_days": task.get("required_days"),
        "budget_usd": task.get("budget_usd"),
        "incoterm": task.get("incoterm"),
        "deadline_ts": deadline,
        "session_id": session.get("session_id"),
    }
    for vendor in vendors:
        rt.send_rfq(vendor.agent_id, {**common, "origin": "APAC"})
    for carrier in carriers:
        rt.send_route_request(carrier.agent_id, {**common, "origin": "APAC"})

    # 4. collect quotes; tolerate a missing peer as long as one of each replies
    expected = {a.agent_id for a in vendors} | {a.agent_id for a in carriers}
    results = rt.wait_for_quotes(task_id, expected, rt.config.quote_timeout_seconds)
    vendor_payloads = peer_payloads(
        results, {a.agent_id for a in vendors}, "vendor"
    )
    carrier_payloads = peer_payloads(
        results, {a.agent_id for a in carriers}, "carrier"
    )
    if not vendor_payloads or not carrier_payloads:
        _fail_task(
            rt,
            task_id,
            f"no usable quotes (vendors={len(vendor_payloads)}, "
            f"carriers={len(carrier_payloads)})",
            task,
        )
        return

    vendor_findings = [
        payload["findings"]
        for payload in vendor_payloads.values()
        if payload.get("status") == "ok" and payload.get("findings")
    ]
    carrier_findings = [
        payload["findings"]
        for payload in carrier_payloads.values()
        if payload.get("status") == "ok" and payload.get("findings")
    ]
    adversarial = any(
        f.get("adversarial_content_detected")
        for f in vendor_findings + carrier_findings
    )

    # 5. deterministic order selection + narration
    selection = select_order(vendor_findings, carrier_findings, task)
    narration = _narrate(rt, task, selection) if selection["conclusive"] else ""

    if not selection["conclusive"]:
        result = {
            "task_id": task_id,
            "sku": task.get("sku"),
            "quantity": task.get("quantity"),
            "destination": task.get("destination"),
            "conclusive": False,
            "root_cause": selection["root_cause"],
            "remediation": selection["remediation"],
            "notes": "no compliant order; escalate to the procurement manager",
            "narration": narration,
            "adversarial_content_detected": adversarial,
        }
        rt.broadcast(
            "task.failed",
            {"task_id": task_id, "sku": task.get("sku"), "reason": selection["reason"]},
        )
        final = rt.tasks.finish(task_id, status="completed", result=result)
        if final:
            _save_task_state(rt, final)
        return

    # 6. propose the order through the broker, carrying every PTC envelope.
    #    The task session is already tainted by the helpers' external reads.
    envelopes = _envelopes_for_write(task, *results.values())
    write = broker.call(
        session_id=task_id,
        session_token=task.get("session_token"),
        tool="place_order",
        args={
            "vendor_id": selection["vendor_id"],
            "carrier_id": selection["carrier_id"],
            "sku": task.get("sku"),
            "quantity": task.get("quantity"),
            "incoterm": task.get("incoterm"),
            "destination": task.get("destination"),
            "required_days": task.get("required_days"),
            "budget_usd": task.get("budget_usd"),
        },
        ptc_envelopes=envelopes,
    )

    intent_id = write.intent_id
    if write.status == "require_approval":
        rt.tasks.update(
            task_id,
            status="awaiting_approval",
            intent_id=intent_id,
            reason=write.reason,
        )
        task = rt.tasks.get(task_id) or task
        _save_task_state(rt, task)
        outcome, intent = _poll_intent(
            broker, intent_id or "", rt.config.approval_timeout_seconds
        )
        if outcome == "rejected":
            _fail_task(rt, task_id, "order rejected by human approver", task)
            return
        if outcome == "timeout":
            _fail_task(
                rt,
                task_id,
                f"approval not decided within timeout (intent {intent_id})",
                task,
            )
            return
        if outcome == "missing":
            _fail_task(rt, task_id, f"intent {intent_id} disappeared", task)
            return
        if outcome == "failed":
            reason = ""
            if intent is not None and isinstance(intent.result, dict):
                reason = intent.result.get("reason") or ""
            _fail_task(rt, task_id, f"approved action failed to execute: {reason}", task)
            return
        order: dict = {}
        if intent is not None and isinstance(intent.result, dict):
            order = intent.result.get("result") or {}
    elif write.status == "ok":
        order = write.result or {}
    else:
        _fail_task(
            rt,
            task_id,
            f"order not created: {write.reason or write.status}",
            task,
        )
        return

    order_id = order.get("order_id")

    # 7. verify the executed order with a read
    verified = False
    if order_id:
        try:
            check = broker.call(
                session_id=task_id,
                session_token=task.get("session_token"),
                tool="get_order",
                args={"order_id": order_id},
            )
            verified = (
                check.status == "ok"
                and isinstance(check.result, dict)
                and check.result.get("order_id") == order_id
                and check.result.get("vendor_id") == selection["vendor_id"]
                and check.result.get("carrier_id") == selection["carrier_id"]
            )
        except TRANSPORT_ERRORS as exc:
            logger.warning("verification read failed: %s", exc)
    if not verified:
        _fail_task(rt, task_id, f"order {order_id} could not be verified", task)
        return

    # 8. broadcast completion (group-sealed) and finish
    rt.broadcast(
        "task.completed",
        {
            "task_id": task_id,
            "order_id": order_id,
            "vendor_id": selection["vendor_id"],
            "carrier_id": selection["carrier_id"],
            "total_cost": order.get("total_cost", selection["total_cost"]),
            "eta_days": order.get("eta_days", selection["eta_days"]),
        },
    )
    result = {
        "task_id": task_id,
        "sku": task.get("sku"),
        "quantity": task.get("quantity"),
        "destination": task.get("destination"),
        "conclusive": True,
        "vendor_id": selection["vendor_id"],
        "carrier_id": selection["carrier_id"],
        "unit_price": order.get("unit_price", selection["unit_price"]),
        "freight_cost": order.get("freight_cost", selection["freight_cost"]),
        "duty_rate": order.get("duty_rate", selection["duty_rate"]),
        "total_cost": order.get("total_cost", selection["total_cost"]),
        "eta_days": order.get("eta_days", selection["eta_days"]),
        "order_id": order_id,
        "purchase_order_id": order.get("purchase_order_id"),
        "shipment_id": order.get("shipment_id"),
        "verified": verified,
        "intent_id": intent_id,
        "narration": narration,
        "adversarial_content_detected": adversarial,
        "rationale": selection["rationale"],
    }
    final = rt.tasks.finish(task_id, status="completed", result=result)
    if final:
        _save_task_state(rt, final)
