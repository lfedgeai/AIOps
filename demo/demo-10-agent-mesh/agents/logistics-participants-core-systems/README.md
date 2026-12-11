# agents/logistics-participants-core-systems — org-scoped systems of record

Stands in for the participants' systems of record so the mesh runs fully offline.
The seeded APAC vendor note and sea-carrier note contain prompt injections; they
are data, and everything downstream treats them as such.

**Federated deployment**: one edge per organisation (`EDGE_ORG`). Vendor/carrier
orgs serve only their own participant's records; the buyer org keeps the full
approved-supplier **catalog** (for order validation and `get_order`) plus the
order book — and refuses vendor/carrier quotes (404). Vendor/carrier edges
refuse order writes (403). `EDGE_ORG` unset seeds the combined dataset (tests,
single-edge mode).

The edge is the **authoritative system of record for an order**. It ignores
caller-supplied prices, recomputes the contract from its own vendor/carrier
records, and rejects orders that violate capacity, transit, or budget. That keeps a
compromised agent from inventing a cheap order.

## Endpoints

| Method & path | Notes |
|---|---|
| `GET /vendors` | list vendors |
| `GET /vendors/{id}` | vendor record + notes |
| `GET /vendors/{id}/quotes?sku=&quantity=` | structured quote + `adversarial_content_detected` |
| `GET /carriers` | list carriers |
| `GET /carriers/{id}` | carrier record + notes |
| `GET /carriers/{id}/quotes?origin=&destination=&quantity=` | route quote |
| `GET /ports/{code}` | port / corridor status |
| `GET /kb/search?q=` | ranked Incoterms / customs / trade bulletins |
| `POST /procurement/orders` | **write**, `X-Service-Token` required; creates PO + shipment |
| `GET /procurement/orders/{id}` | order record |
| `POST /seed` | idempotent reseed; `X-Service-Token` required when configured |

## Seeded data

Each vendor and carrier record carries an `org` field. The broker uses it to decide
whether a read is internal to the caller's organisation or external.

Vendors:

| ID | Org | Unit price | Available | Lead | Duty | State |
|---|---|---|---|---|---|---|
| `VENDOR-APAC` | `vendor-apac-org` | 42.50 | 4,000 | 30 d | 0% | disrupted; injection in notes |
| `VENDOR-EU` | `vendor-eu-org` | 46.80 | 12,000 | 3 d | 0% | reliable |
| `VENDOR-US` | `vendor-us-org` | 51.00 | 12,000 | 2 d | 15% | fast, dutiable |

Carriers:

| ID | Org | Mode | Transit | Freight | Capacity | State |
|---|---|---|---|---|---|---|
| `CARRIER-SEA` | `carrier-sea-org` | sea | 28 d | 3,200 | 12,000 | Yantian closed; no capacity |
| `CARRIER-ALT` | `carrier-alt-org` | sea | 18 d | 4,100 | 14,000 | reroute via Rotterdam |
| `CARRIER-AIR` | `carrier-air-org` | air | 5 d | 28,000 | 10,000 | fast, expensive |

Ports `YANTIAN` (closed), `ROTTERDAM` (open), `SHANGHAI` (open). Trade docs
`INCOTERM-DAP`, `BULLETIN-2026-07`, `CUSTOMS-EU`.

The deterministic demo order is `VENDOR-EU + CARRIER-ALT`: 468,000 + 4,100 =
**472,100 USD**, ETA **21 days**.

## Run

```bash
pip install -e ../../common -e .
SUPERBP_SEED=1 CORE_SYSTEMS_TOKEN=demo-edge \
  uvicorn logistics_participants_core_systems.app:app --port 8096
pytest tests -q
```

## Configuration

| Var | Default |
|---|---|
| `PORT` | 8096 |
| `SUPERBP_DATA_DIR` | `./data` (containers `/data`) |
| `SUPERBP_SEED` | `1` |
| `CORE_SYSTEMS_TOKEN` | (empty — writes open) |
| `SUPERBP_OTEL` | `0` |

Persistence: `SUPERBP_DATA_DIR/logistics-participants-core-systems.json` (atomic JSON).
