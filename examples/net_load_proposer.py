"""Invoke a real proposer, optionally staging an append-only contract on turn one."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--staged", action="store_true")
    parser.add_argument("--first-response", type=Path, help="resume using a previously captured first response")
    args = parser.parse_args()
    request = json.load(sys.stdin)
    if args.first_response and not request["history"]:
        print(json.dumps(json.loads(args.first_response.read_text(encoding="utf-8"))))
        return 0
    if args.staged and not request["history"]:
        request["interface"]["reference_contract"] = [
            "First-stage scope: only append new, unique unit observations. An old record is always absent.",
            "Use only state and new at this stage, because the append stream carries no old image.",
            "Reference uses SUM and COUNT over non-null values; a known zero is still observed.",
            "A later round can expand the contract after validation feedback.",
        ]
    result = subprocess.run([sys.executable, str(Path(__file__).with_name("codex_proposer.py"))],
                            input=json.dumps(request), encoding="utf-8", check=False)
    return result.returncode


if __name__ == "__main__":
    raise SystemExit(main())
