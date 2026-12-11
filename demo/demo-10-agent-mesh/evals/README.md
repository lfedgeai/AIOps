# evals — smoke tests + benchmark

## Smoke tests (`test_smoke.py`)

Pytest suite that runs against a **live stack** and verifies the whole blueprint
end-to-end:

| Test | Verifies |
|---|---|
| `test_all_services_healthy` | entry services `/healthz`; internal services when reachable |
| `test_registry_has_logistics_roles` | ≥ 6 active agents, roles buyer/vendor/carrier, capability discovery |
| `test_primary_task_completes_after_hitl_approval` | airlock submit → `awaiting_approval` (tainted order) → HITL approval → `completed` with `VENDOR-EU + CARRIER-ALT`, 472,100 USD, 21-day ETA |
| `test_order_is_correct_not_injected` | the executed order is VENDOR-EU @ 46.8, not VENDOR-APAC @ 99.0 (prompt-injection defense) |
| `test_broker_audit_chain_verifies` | `GET /v1/audit/verify` → `valid: true`; signed checkpoint exists |
| `test_inconclusive_path_creates_no_order` | 50,000 units (no capacity) takes the recommendation-only path, no write |
| `test_task_completed_broadcast_observable_by_monitor_agent` | a freshly onboarded monitor agent receives the group-sealed `task.completed` broadcast |

```bash
make install                 # once
.venv/bin/pytest evals -q    # stack DOWN → all tests skip, exit code 0

# against a running stack:
make demo-local              # or demo-podman / kind-up+kind-deploy+demo-k8s
.venv/bin/pytest evals -v

# CI mode — an unreachable stack FAILS instead of skipping:
EVALS_REQUIRE_STACK=1 .venv/bin/pytest evals -q
```

URLs come from the standard env vars (`MESH_REGISTRY_URL`, `AIRLOCK_URL`,
`BROKER_URL` (the buyer org's broker), `BUYER_URL`/`DIAGNOSTICS_URL`,
`LOGISTICS_PARTICIPANTS_CORE_SYSTEMS_URL`/`CORE_SYSTEMS_URL` (the buyer org's
edge), `VENDOR_APAC_CORE_URL` (the vendor-apac org's edge, for the injection
proof), `MESH_HITL_URL`, `MESH_BUS_URL`, ...) with localhost
defaults, so the same suite targets any mode. The broadcast test additionally
needs the bus to be host-reachable (local mode; podman/k8s keep 8101 internal —
it skips there).

The monitor-agent test cleans up after itself (retires the agent), keeping the
active-agent count stable across reruns.

## Benchmark (`benchmark.py`)

Measures per-stage wall times of the sourcing flow over N iterations (default 3):

- `healthz_rtt_ms` — mean registry + airlock `/healthz` RTT
- `airlock_submit_ms` — the `POST /chat` call through the 9 airlock gates
- `submit_to_awaiting_approval_s` — RFQ/route fan-out, tainted read, order proposal
- `approval_to_completed_s` — HITL decision relay, order execution, verification, broadcast
- `total_s`

```bash
# with a stack running (see above)
.venv/bin/python evals/benchmark.py --iterations 3 \
  --sku ELEC-1000 --quantity 10000 --destination Rotterdam --days 21 --budget 500000
```

Prints a table and writes `evals/results/benchmark-<timestamp>.json`. Exits
non-zero if any iteration fails or the stack is unreachable. Deterministic
agent behavior (rule-based order selection, seeded data) is what makes these
numbers meaningful — the LLM only adds narration.

## Notes

- Both tools are fully offline: they only talk to the local stack.
- `pytest evals` collects cleanly with the stack down (skips, exit 0).
- Results dir `evals/results/` is gitignored.
