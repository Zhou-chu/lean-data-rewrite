"""Optional proposer backed by a locally authenticated Codex CLI."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def main():
    request = json.load(sys.stdin)
    properties = {key: {"type": kind} for key, kind in request["interface"]["reply"].items()}
    schema = {
        "type": "object", "properties": properties,
        "required": list(properties), "additionalProperties": False,
    }
    codex = shutil.which("codex")
    if not codex:
        raise SystemExit("install and sign in to the Codex CLI, or use the replay proposer")
    prompt = (
        "You propose an algebraic data rewrite. Use only the contract and any counterexamples below. "
        "Return the coefficients as JSON. Solve this directly without tools.\n"
        + json.dumps(request)
    )
    with tempfile.TemporaryDirectory(prefix="rewrite-proposer-") as temp:
        working = Path(temp)
        output = working / "answer.json"
        schema_path = working / "schema.json"
        schema_path.write_text(json.dumps(schema), encoding="utf-8")
        result = subprocess.run(
            [codex, "-a", "never", "exec", "--ephemeral", "--skip-git-repo-check",
             "-s", "read-only", "--output-schema", str(schema_path),
             "--output-last-message", str(output), "-"],
            cwd=working, input=prompt, encoding="utf-8", capture_output=True, timeout=105,
        )
        if result.returncode:
            raise SystemExit(result.stderr[-2000:])
        print(json.dumps(json.loads(output.read_text(encoding="utf-8"))))


if __name__ == "__main__":
    main()
