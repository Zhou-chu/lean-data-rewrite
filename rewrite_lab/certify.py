"""Small typed interface from proposal through Lean to a reusable receipt."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Protocol, TypeVar

ROOT = Path(__file__).resolve().parent.parent
SCHEMA = "lean-data-rewrite.receipt/v1"
PINNED_VERSION = (ROOT / "lean-toolchain").read_text().strip().split(":v")[1]
ALLOWED_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
CandidateT = TypeVar("CandidateT")


class RuleFamily(Protocol[CandidateT]):
    """The checked interface implemented at the boundary of each workload."""

    binding: str
    contract: str
    source_files: tuple[str, ...]
    prompt: dict
    theorems: tuple[str, ...]

    def parse(self, obj: object) -> CandidateT: ...
    def encode(self, candidate: CandidateT) -> dict: ...
    def counterexample(self, candidate: CandidateT) -> dict | None: ...
    def lean_source(self, candidate: CandidateT) -> str: ...
    def check_adapter(self, candidate: CandidateT) -> int: ...


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def source_hashes(family):
    return {path: digest((ROOT / path).read_text(encoding="utf-8"))
            for path in family.source_files}


def _run(args, *, cwd=ROOT, timeout=90, request=None):
    return subprocess.run(
        args, cwd=cwd, input=request, capture_output=True, text=True,
        encoding="utf-8", errors="replace", timeout=timeout, check=False,
    )


def prove(family: RuleFamily[CandidateT], candidate: CandidateT, source: str):
    version = _run(["lake", "env", "lean", "--version"])
    if version.returncode or not re.search(rf"version {re.escape(PINNED_VERSION)},", version.stdout):
        raise ValueError(f"expected Lean {PINNED_VERSION}: {version.stdout} {version.stderr}")
    with tempfile.TemporaryDirectory(prefix="lean-data-rewrite-") as tmp:
        proof = Path(tmp) / "Candidate.lean"
        proof.write_text(source, encoding="utf-8")
        checked = _run(["lake", "env", "lean", str(proof)])
    if checked.returncode:
        diagnostic = (checked.stdout + checked.stderr).replace(str(proof), proof.name)
        return None, diagnostic.strip()[-6000:]
    axioms = {}
    for name in family.theorems:
        listed = re.search(rf"'{re.escape(name)}' depends on axioms: \[([^\]]*)\]", checked.stdout)
        none = f"'{name}' does not depend on any axioms" in checked.stdout
        if listed is None and not none:
            raise ValueError(f"missing Lean axiom report for {name}")
        dependencies = listed[1].split(", ") if listed and listed[1] else []
        if not set(dependencies) <= ALLOWED_AXIOMS:
            raise ValueError(f"unexpected Lean axioms for {name}: {dependencies}")
        axioms[name] = sorted(dependencies)
    return {
        "schema": SCHEMA, "binding": family.binding, "contract": family.contract,
        "lean_version": PINNED_VERSION, "candidate": family.encode(candidate),
        "proof_source": source, "proof_sha256": digest(source),
        "source_sha256": source_hashes(family), "axioms": axioms,
        "adapter_cases": family.check_adapter(candidate),
    }, None


def check_receipt(path, family: RuleFamily, *, replay=False):
    item = json.loads(Path(path).read_text(encoding="utf-8"))
    candidate = family.parse(item.get("candidate"))
    source = family.lean_source(candidate)
    expected = {
        "schema": SCHEMA, "binding": family.binding, "contract": family.contract,
        "lean_version": PINNED_VERSION, "proof_source": source, "proof_sha256": digest(source),
        "source_sha256": source_hashes(family),
    }
    if any(item.get(key) != value for key, value in expected.items()):
        raise ValueError("proof receipt differs from the active rule or dependency")
    axiom_sets = item.get("axioms", {})
    if not isinstance(axiom_sets, dict) or set(axiom_sets) != set(family.theorems) or any(
        not isinstance(notes, list) or any(not isinstance(x, str) or x not in ALLOWED_AXIOMS for x in notes)
        for notes in axiom_sets.values()
    ) or type(item.get("adapter_cases")) is not int or item["adapter_cases"] < 1:
        raise ValueError("incomplete verification record")
    if family.counterexample(candidate) is not None:
        raise ValueError("receipt contains a rejected candidate")
    if replay:
        build = _run(["lake", "build"], timeout=180)
        if build.returncode:
            raise ValueError(f"Lean library build failed: {build.stdout} {build.stderr}")
        fresh, error = prove(family, candidate, source)
        if error or fresh != item:
            raise ValueError(f"receipt failed reproducibility check: {error}")
    return item


def replay_proposer(candidates):
    stream = iter(candidates)
    return lambda _request: next(stream, None)


def command_proposer(command):
    if not isinstance(command, list) or not command or not all(isinstance(x, str) and x for x in command):
        raise ValueError("expected a JSON array of executable and arguments")

    def propose(request):
        result = _run(command, cwd=Path.cwd(), timeout=180, request=json.dumps(request) + "\n")
        if result.returncode:
            raise ValueError(f"proposer exited with status {result.returncode}: {result.stderr[-1200:]}")
        return json.loads(result.stdout)

    return propose


def search(family: RuleFamily, propose, max_attempts, *, profile=None, on_attempt=None):
    if max_attempts < 1:
        raise ValueError("attempt budget must be positive")
    history = []
    checked_build = False

    def record(entry):
        history.append(entry)
        if on_attempt:
            on_attempt(history)

    for _ in range(max_attempts):
        request = {"binding": family.binding, "interface": family.prompt, "history": history}
        if profile is not None:
            request["measured_workload"] = profile
        try:
            candidate_obj = propose(request)
        except (subprocess.TimeoutExpired, OSError, ValueError) as exc:
            record({"result": "proposer_failed", "reason": str(exc)[-600:]})
            continue
        if candidate_obj is None:
            break
        try:
            candidate = family.parse(candidate_obj)
        except ValueError as exc:
            record({"candidate": candidate_obj, "result": "invalid_schema", "reason": str(exc)})
            continue
        failure = family.counterexample(candidate)
        if failure is not None:
            record({"candidate": candidate_obj, "result": "counterexample", "witness": failure})
            continue
        if not checked_build:
            build = _run(["lake", "build"], timeout=180)
            if build.returncode:
                raise ValueError(f"Lean library build failed: {build.stdout} {build.stderr}")
            checked_build = True
        receipt, reason = prove(family, candidate, family.lean_source(candidate))
        record({
            "candidate": candidate_obj, "result": "kernel_checked" if receipt else "lean_rejected",
            **({"reason": reason} if reason else {}),
        })
        if receipt:
            return history, receipt
    return history, None


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    scratch = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
            scratch = Path(tmp.name)
            json.dump(obj, tmp, ensure_ascii=False, indent=2, sort_keys=True)
            tmp.write("\n")
        scratch.replace(path)
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)
