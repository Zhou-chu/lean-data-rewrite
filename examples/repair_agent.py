"""Deterministic example of the same stdin/stdout protocol used by a model adapter."""
import json
import sys

request = json.load(sys.stdin)
candidate = {"rr": 1, "rd": 0, "dd": 1}
if request["history"]:
    witness = request["history"][-1]["witness"]
    r, d, k, g = (witness[key] for key in ("r", "d", "k", "g"))
    candidate["rd"] = (witness["direct"] - witness["proposed"]) // (g*k*r*d)
print(json.dumps(candidate))
