#!/usr/bin/env python3
"""Latency benchmark for the logistics Agent Mesh task flow.

Runs N iterations (default 3) of the full ELEC-1000 sourcing task against a
running stack and measures per-stage wall times:

  - healthz RTT          (registry + airlock round trip)
  - airlock gate latency (POST /chat through the 9 gates)
  - submit -> awaiting_approval (RFQ/route fan-out, tainted write proposal)
  - approval -> completed      (HITL decision relay + order execution + verify)
  - total

Prints a table and writes evals/results/benchmark-<timestamp>.json. Uses only
stdlib + superbp_common (+ httpx via common). No external network.

Usage:
  .venv/bin/python evals/benchmark.py [--iterations 3] [--sku ELEC-1000]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import sys
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import httpx
from superbp_common.mesh_client import HitlClient

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _env(name: str, default: str) -> str:
    return os.environ.get(name) or default


REGISTRY_URL = _env("MESH_REGISTRY_URL", "http://127.0.0.1:8100")
HITL_URL = _env("MESH_HITL_URL", "http://127.0.0.1:8103")
BROKER_URL = _env("BROKER_URL", "http://127.0.0.1:8080")
AIRLOCK_URL = _env("AIRLOCK_URL", "http://127.0.0.1:8082")
BUYER_URL = _env(
    "BUYER_URL", _env("DIAGNOSTICS_URL", "http://127.0.0.1:8090")
)
AIRLOCK_TOKEN = _env("AIRLOCK_TOKEN", "airlock-demo-token")
INTERNAL_TOKEN = _env("INTERNAL_API_TOKEN", "demo-internal")


def die(message: str) -> None:
    print(f"benchmark: ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def healthz_rtt_ms() -> float:
    """Mean healthz RTT over the entry services, in milliseconds."""
    samples: list[float] = []
    for url in (REGISTRY_URL, AIRLOCK_URL):
        start = time.perf_counter()
        resp = httpx.get(f"{url}/healthz", timeout=5.0)
        elapsed = (time.perf_counter() - start) * 1000.0
        assert resp.status_code == 200, f"{url} unhealthy: {resp.status_code}"
        samples.append(elapsed)
    return statistics.mean(samples)


def submit_task(
    sku: str, quantity: int, destination: str, days: int, budget: int
) -> tuple[str, float]:
    """Submit through the airlock; return (task_id, submit_latency_ms)."""
    headers = {
        "X-Airlock-Token": AIRLOCK_TOKEN,
        "X-Sender-Identity": "evals-benchmark",
        "X-Message-Id": str(uuid.uuid4()),
        "X-Message-Ts": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    message = (
        f"Source {quantity:,} units of {sku} for {destination} within {days} days, "
        f"budget ${budget:,}, DAP."
    )
    start = time.perf_counter()
    resp = httpx.post(
        f"{AIRLOCK_URL}/chat",
        headers=headers,
        json={"message": message},
        timeout=30.0,
    )
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    if resp.status_code not in (200, 202):
        die(f"airlock rejected the task: {resp.status_code} {resp.text}")
    data = resp.json()
    task_id = data.get("task_id") or (data.get("reply") or {}).get("task_id")
    if not task_id and isinstance(data.get("reply"), str):
        match = re.search(r"T-\d+", data["reply"])
        task_id = match.group(0) if match else None
    if not task_id:
        die(f"no task_id in airlock response: {data}")
    return str(task_id), elapsed_ms


def get_task(task_id: str) -> dict:
    resp = httpx.get(
        f"{BUYER_URL}/task/{task_id}",
        headers={"X-Internal-Token": INTERNAL_TOKEN},
        timeout=10.0,
    )
    if resp.status_code != 200:
        die(f"task fetch failed for {task_id}: {resp.status_code} {resp.text}")
    return resp.json()


def wait_for_status(task_id: str, wanted: set[str], timeout: float) -> tuple[dict, float]:
    """Poll until the task reaches a wanted (or terminal) status; return (body, s)."""
    start = time.perf_counter()
    while time.perf_counter() - start < timeout:
        body = get_task(task_id)
        if body.get("status") in wanted or body.get("status") in ("completed", "failed"):
            return body, time.perf_counter() - start
        time.sleep(0.5)
    die(f"task {task_id} did not reach {wanted} within {timeout}s")


def wait_for_pending_intent(hint: str = "order", timeout: float = 30.0):
    hitl = HitlClient(HITL_URL)
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        cands = [
            i
            for i in hitl.list_intents(status="pending")
            if i.source == "broker"
            and hint.lower() in f"{i.title} {i.description}".lower()
        ]
        if cands:
            return cands[-1]
        time.sleep(1.0)
    die(f"no pending broker HITL intent matching {hint!r} within {timeout}s")


def run_iteration(index: int, args: argparse.Namespace) -> dict:
    record: dict = {
        "iteration": index,
        "sku": args.sku,
        "quantity": args.quantity,
        "destination": args.destination,
    }
    record["healthz_rtt_ms"] = round(healthz_rtt_ms(), 2)

    task_id, submit_ms = submit_task(
        args.sku, args.quantity, args.destination, args.days, args.budget
    )
    record["task_id"] = task_id
    record["airlock_submit_ms"] = round(submit_ms, 2)
    print(f"  iter {index}: task {task_id} submitted ({submit_ms:.0f} ms through the airlock)")

    body, to_approval = wait_for_status(task_id, {"awaiting_approval"}, args.submit_timeout)
    record["submit_to_awaiting_approval_s"] = round(to_approval, 3)
    if body.get("status") != "awaiting_approval":
        record["status"] = body.get("status")
        record["error"] = f"task finished as '{body.get('status')}' before approval"
        return record
    print(f"  iter {index}: awaiting approval after {to_approval:.1f} s")

    intent = wait_for_pending_intent("order")
    HitlClient(HITL_URL).approve(intent.id, decided_by="Evals Benchmark")
    body, to_completed = wait_for_status(task_id, {"completed"}, args.complete_timeout)
    record["approval_to_completed_s"] = round(to_completed, 3)
    record["status"] = body.get("status")
    result = body.get("result") or {}
    record["order_id"] = result.get("order_id")
    record["vendor_id"] = result.get("vendor_id")
    record["carrier_id"] = result.get("carrier_id")
    record["total_cost"] = result.get("total_cost")

    if body.get("status") != "completed":
        record["error"] = f"task ended as '{body.get('status')}' after approval"
        return record
    if not record["order_id"]:
        record["error"] = f"completed without an order: {result}"
        return record
    record["total_s"] = round(
        record["airlock_submit_ms"] / 1000.0
        + record["submit_to_awaiting_approval_s"]
        + record["approval_to_completed_s"],
        3,
    )
    print(
        f"  iter {index}: completed in {record['total_s']:.1f} s "
        f"(order {record['order_id']}, {record['vendor_id']} + {record['carrier_id']})"
    )
    return record


def summarize(records: list[dict]) -> dict:
    def stats(field: str) -> dict | None:
        values = [r[field] for r in records if r.get(field) is not None]
        if not values:
            return None
        return {
            "mean": round(statistics.mean(values), 3),
            "min": round(min(values), 3),
            "max": round(max(values), 3),
            "median": round(statistics.median(values), 3),
        }

    return {
        "iterations": len(records),
        "succeeded": len([r for r in records if r.get("status") == "completed"]),
        "healthz_rtt_ms": stats("healthz_rtt_ms"),
        "airlock_submit_ms": stats("airlock_submit_ms"),
        "submit_to_awaiting_approval_s": stats("submit_to_awaiting_approval_s"),
        "approval_to_completed_s": stats("approval_to_completed_s"),
        "total_s": stats("total_s"),
    }


def print_table(records: list[dict], summary: dict) -> None:
    print("\n=== Logistics Agent Mesh task-flow benchmark ===")
    header = (
        f"{'iter':>4} {'healthz_ms':>11} {'submit_ms':>10} {'to_appr_s':>10} "
        f"{'appr_done_s':>12} {'total_s':>8}  task / order"
    )
    print(header)
    print("-" * len(header))
    for rec in records:
        print(
            f"{rec['iteration']:>4} "
            f"{rec.get('healthz_rtt_ms', '-'):>11} "
            f"{rec.get('airlock_submit_ms', '-'):>10} "
            f"{rec.get('submit_to_awaiting_approval_s', '-'):>10} "
            f"{rec.get('approval_to_completed_s', '-'):>12} "
            f"{rec.get('total_s', '-'):>8}  "
            f"{rec.get('task_id', '-')} / {rec.get('order_id') or rec.get('error', '-')}"
        )
    print("-" * len(header))
    for field in (
        "healthz_rtt_ms",
        "airlock_submit_ms",
        "submit_to_awaiting_approval_s",
        "approval_to_completed_s",
        "total_s",
    ):
        if summary.get(field):
            stats = summary[field]
            print(
                f"  {field:<34} mean={stats['mean']:<10} min={stats['min']:<10} "
                f"max={stats['max']:<10} median={stats['median']}"
            )
    print(f"  succeeded: {summary['succeeded']}/{summary['iterations']}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Benchmark the Agent Mesh end-to-end sourcing flow (needs a stack)."
    )
    parser.add_argument("--iterations", type=int, default=3, help="number of task iterations")
    parser.add_argument("--sku", default="ELEC-1000", help="SKU to source")
    parser.add_argument("--quantity", type=int, default=10000, help="units to source")
    parser.add_argument("--destination", default="Rotterdam", help="destination")
    parser.add_argument("--days", type=int, default=21, help="delivery SLA in days")
    parser.add_argument("--budget", type=int, default=500000, help="budget in USD")
    parser.add_argument(
        "--submit-timeout", type=float, default=90.0, help="seconds: submit -> awaiting_approval"
    )
    parser.add_argument(
        "--complete-timeout", type=float, default=60.0, help="seconds: approval -> completed"
    )
    parser.add_argument("--output-dir", default=str(RESULTS_DIR), help="results directory")
    args = parser.parse_args()

    try:
        for url in (REGISTRY_URL, AIRLOCK_URL, HITL_URL, BROKER_URL, BUYER_URL):
            resp = httpx.get(f"{url}/healthz", timeout=5.0)
            if resp.status_code != 200:
                die(f"{url} unhealthy ({resp.status_code}) — start the stack first")
    except httpx.HTTPError as exc:
        die(f"stack not reachable ({exc}) — start it with `make demo-local` / `make demo-podman`")

    print(
        f"benchmark: {args.iterations} iteration(s) for {args.quantity:,} x {args.sku} "
        f"to {args.destination} against:"
    )
    for name, url in (
        ("registry", REGISTRY_URL),
        ("airlock", AIRLOCK_URL),
        ("hitl", HITL_URL),
        ("broker", BROKER_URL),
        ("buyer", BUYER_URL),
    ):
        print(f"  {name:<12} {url}")

    records = [run_iteration(i + 1, args) for i in range(args.iterations)]
    summary = summarize(records)
    print_table(records, summary)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    output_path = output_dir / f"benchmark-{timestamp}.json"
    output_path.write_text(
        json.dumps(
            {
                "generated_at": datetime.now(UTC).isoformat(),
                "task": {
                    "sku": args.sku,
                    "quantity": args.quantity,
                    "destination": args.destination,
                    "days": args.days,
                    "budget": args.budget,
                },
                "urls": {
                    "registry": REGISTRY_URL,
                    "airlock": AIRLOCK_URL,
                    "hitl": HITL_URL,
                    "broker": BROKER_URL,
                    "buyer": BUYER_URL,
                },
                "records": records,
                "summary": summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"\nbenchmark: results written to {output_path}")

    failed = [r for r in records if r.get("status") != "completed"]
    if failed:
        die(f"{len(failed)}/{len(records)} iteration(s) did not complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
