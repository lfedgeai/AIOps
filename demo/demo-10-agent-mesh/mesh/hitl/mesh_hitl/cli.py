"""CLI for the mesh-hitl board.

Usage::

    python -m mesh_hitl.cli list [--status pending] [--source broker]
    python -m mesh_hitl.cli approve H-0001 --by "Riya Patel (technician)" [--note "..."]
    python -m mesh_hitl.cli reject  H-0001 --by "Riya Patel (technician)" [--note "..."]

The base URL comes from MESH_HITL_URL (default http://127.0.0.1:8103) or the
--url flag. Exits non-zero when the service reports an error.
"""

from __future__ import annotations

import argparse
import sys

from superbp_common.config import env_str
from superbp_common.mesh_client import HitlClient, MeshError

DEFAULT_HITL_URL = "http://127.0.0.1:8103"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m mesh_hitl.cli",
        description="Human-in-the-loop intent board CLI",
    )
    parser.add_argument(
        "--url",
        default=env_str("MESH_HITL_URL", DEFAULT_HITL_URL),
        help="mesh-hitl base URL (env MESH_HITL_URL)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    list_parser = sub.add_parser("list", help="list intents (oldest first)")
    list_parser.add_argument("--status", default=None, help="filter by status")
    list_parser.add_argument("--source", default=None, help="filter by source")

    for name, verb in (("approve", "Approve"), ("reject", "Reject")):
        decide_parser = sub.add_parser(name, help=f"{verb} an intent")
        decide_parser.add_argument("intent_id", help="intent id, e.g. H-0001")
        decide_parser.add_argument("--by", required=True, help="human identity of the decider")
        decide_parser.add_argument("--note", default=None, help="optional decision note")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    client = HitlClient(args.url)
    try:
        if args.command == "list":
            intents = client.list_intents(status=args.status, source=args.source)
            if not intents:
                print("no intents")
                return 0
            for intent in intents:
                print(f"{intent.id}  {intent.status:<8}  {intent.source:<16}  {intent.title}")
            return 0
        if args.command == "approve":
            intent = client.approve(args.intent_id, decided_by=args.by, note=args.note)
        else:
            intent = client.reject(args.intent_id, decided_by=args.by, note=args.note)
    except MeshError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"{intent.id} {intent.status} by {intent.decided_by}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
