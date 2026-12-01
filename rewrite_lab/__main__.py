"""CLI entry point for a replay or command-backed proposal loop."""
import argparse
import json
from pathlib import Path

from market_price.rule import BINDING, QuadraticFamily
from net_load.rule import NetLoadFamily

from .certify import check_receipt, command_proposer, replay_proposer, search, write_json

FAMILIES = {family.binding: family for family in (QuadraticFamily(), NetLoadFamily())}


def main():
    parser = argparse.ArgumentParser(prog="python -m rewrite_lab")
    subs = parser.add_subparsers(dest="action", required=True)
    find = subs.add_parser("search")
    candidates = find.add_mutually_exclusive_group(required=True)
    candidates.add_argument("--replay", type=Path)
    candidates.add_argument("--agent-command", help="JSON argv; one JSON request on stdin per attempt")
    find.add_argument("--binding", choices=FAMILIES, default=BINDING)
    find.add_argument("--attempts", default=4, type=int)
    find.add_argument("--profile", type=Path, help="aggregate workload measurements for the proposer")
    find.add_argument("--out", required=True, type=Path)
    verify = subs.add_parser("verify")
    verify.add_argument("--binding", choices=FAMILIES, default=BINDING)
    verify.add_argument("receipt", type=Path)
    args = parser.parse_args()
    if args.action == "verify":
        entry = check_receipt(args.receipt, FAMILIES[args.binding], replay=True)
        print(json.dumps({"verified": entry["binding"], "proof_sha256": entry["proof_sha256"]}))
        return 0
    if args.replay:
        propose = replay_proposer(json.loads(args.replay.read_text(encoding="utf-8")))
    else:
        propose = command_proposer(json.loads(args.agent_command))
    profile = json.loads(args.profile.read_text(encoding="utf-8")) if args.profile else None
    if args.profile and not isinstance(profile, dict):
        parser.error("--profile must contain an aggregate JSON object")
    history, receipt = search(FAMILIES[args.binding], propose, args.attempts, profile=profile,
                              on_attempt=lambda trace: write_json(args.out / "trace.json", trace))
    write_json(args.out / "trace.json", history)
    if receipt:
        write_json(args.out / "receipt.json", receipt)
    else:
        (args.out / "receipt.json").unlink(missing_ok=True)
    print(json.dumps({"attempts": len(history), "accepted": bool(receipt)}))
    return 0 if receipt else 1


if __name__ == "__main__":
    raise SystemExit(main())
