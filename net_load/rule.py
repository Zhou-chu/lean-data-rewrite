"""Workload contract and proof obligations for the second registered family."""
from dataclasses import dataclass
from itertools import product

from .expressions import Affine, MISSING

BINDING = "net-load.revision-v1"


@dataclass(frozen=True)
class Candidate:
    amount: Affine
    coverage: Affine
    missing: str


class NetLoadFamily:
    binding = BINDING
    contract = "unique-key+verified-before-image;micro-MW;nullable-renewables;fixed-demand-spine"
    source_files = ("MarketPrice/NetLoad.lean", "MarketPrice/NetLoadInvariant.lean",
                    "MarketPrice/KeyedRevision.lean", "MarketPrice/KeyedLedger.lean", "MarketPrice/BoundedArithmetic.lean",
                    "net_load/rule.py", "net_load/expressions.py",
                    "net_load/store.py")
    prompt = {
        "workload": (
            "DuckDB repeatedly scans all renewable observations, GROUP BY (region,time), then "
            "left joins Demand. A 28-day slice can have over one million unit rows; a late "
            "batch can touch only tens or hundreds of time/region keys. "
            "Find a rule that only touches changed keys while emitting the same features."
        ),
        "reference_contract": [
            "One observation per (region,time,unit). Initial inserts, corrections, explicit deletes.",
            "A batch supplies verified before and after images, each absent, NULL or signed micro-MW.",
            "Group reference uses SUM of observed non-NULL renewable values and counts those values.",
            "The same coverage expression is applied to physical row counts using row presence flags; present NULLs count there.",
            "Output net load = demand minus renewable sum if both are known. All-NULL/empty group is missing.",
            "An observed zero or cancelling nonzero values can legitimately give a total of zero.",
        ],
        "candidate_language": {
            "amount": "affine expression using state, old, new, binary +/-, parentheses and constants 0..16. old/new are amounts or 0.",
            "coverage": "same grammar for counts, with old/new as 0/1 observation or presence indicators.",
            "missing": "one of 'observed == 0', 'observed <= 0', 'observed < 1', 'total == 0', 'False'.",
        },
        "reply": {"amount": "string", "coverage": "string", "missing": "string"},
    }
    theorems = (
        "candidate_update", "candidate_missing", "candidate_transaction",
        "candidate_keyed_summary", "candidate_keyed_unit_count", "candidate_missing_on_rows",
        "candidate_render_matches_lean", "candidate_adapter_bound", "candidate_decimal_bounds",
        "MarketPrice.NetLoad.revisions_correct", "MarketPrice.NetLoad.keyed_correct",
        "MarketPrice.NetLoad.sum_append",
        "MarketPrice.NetLoad.summary_perm", "MarketPrice.NetLoad.ledger_correct",
        "MarketPrice.NetLoad.demand_shift", "MarketPrice.NetLoad.observed_le_physical",
        "MarketPrice.NetLoad.KeyedRevision.matching_replace",
        "MarketPrice.NetLoad.KeyedRevision.replacement_net_correct",
        "MarketPrice.NetLoad.KeyedRevision.batch_summary_correct",
        "MarketPrice.NetLoad.KeyedRevision.batch_row_count_correct",
        "MarketPrice.NetLoad.KeyedLedger.patch_state_correct",
        "MarketPrice.NetLoad.KeyedLedger.ledger_correct",
        "MarketPrice.BoundedArithmetic.duckdb_aggregate_fits",
        "MarketPrice.BoundedArithmetic.duckdb_expr_fits",
    )

    @staticmethod
    def parse(obj):
        if not isinstance(obj, dict) or set(obj) != {"amount", "coverage", "missing"}:
            raise ValueError("candidate requires amount, coverage and missing")
        missing = obj["missing"]
        if not isinstance(missing, str) or missing not in MISSING:
            raise ValueError("unsupported missing predicate")
        return Candidate(Affine.parse(obj["amount"]), Affine.parse(obj["coverage"]), missing)

    @staticmethod
    def encode(candidate):
        return {"amount": candidate.amount.text, "coverage": candidate.coverage.text,
                "missing": candidate.missing}

    @staticmethod
    def counterexample(candidate):
        values = (None, 0, 7, -7)
        for unchanged, old, new in product(values, repeat=3):
            total = (unchanged or 0) + (old or 0)
            count = int(unchanged is not None) + int(old is not None)
            expect_total = (unchanged or 0) + (new or 0)
            expect_count = int(unchanged is not None) + int(new is not None)
            new_total = candidate.amount.evaluate(total, old or 0, new or 0)
            new_count = candidate.coverage.evaluate(count, int(old is not None), int(new is not None))
            expected = [expect_total, expect_count, expect_count == 0]
            actual = [new_total, new_count, MISSING[candidate.missing][2](new_total, new_count)]
            if actual != expected:
                return {"unchanged": unchanged, "before": old, "after": new,
                        "initial": [total, count],
                        "fields": ["renewable_sum", "observed", "missing"],
                        "reference": expected, "proposal": actual}
        return None

    @classmethod
    def lean_source(cls, candidate):
        from .store import MAX_MICRO_MW

        args = {"state": "state", "old": "old", "new": "new"}
        amount = candidate.amount.render(args)
        coverage = candidate.coverage.render(args)
        pred = MISSING[candidate.missing][0]
        return f"""import MarketPrice.KeyedLedger
import MarketPrice.BoundedArithmetic
set_option warningAsError true
open MarketPrice.NetLoad
open MarketPrice.NetLoad.KeyedRevision
open MarketPrice.BoundedArithmetic

def amountTree (state old new : Int) : Expr := {candidate.amount.lean_tree()}
def coverageTree (state old new : Int) : Expr := {candidate.coverage.lean_tree()}

theorem candidate_adapter_bound : aggregateLimit = {MAX_MICRO_MW} * (2^63 - 1) := rfl

theorem candidate_render_matches_lean (state old new : Int) :
    eval (amountTree state old new) = {amount} ∧
    eval (coverageTree state old new) = {coverage} := by
  constructor <;> rfl

theorem candidate_decimal_bounds (state old new : Int)
    (hs : Within aggregateLimit state) (ho : Within aggregateLimit old) (hn : Within aggregateLimit new) :
    allWithin decimalLimit (amountTree state old new) ∧ allWithin decimalLimit (coverageTree state old new) := by
  constructor
  · apply duckdb_expr_fits
    · simp [amountTree, leafCount] <;> decide
    · simp [amountTree, boundedLeaves, hs, ho, hn] <;> unfold Within aggregateLimit <;> decide
  · apply duckdb_expr_fits
    · simp [coverageTree, leafCount] <;> decide
    · simp [coverageTree, boundedLeaves, hs, ho, hn] <;> unfold Within aggregateLimit <;> decide

theorem candidate_update (state old new : Int) :
    {amount} = state - old + new ∧
    {coverage} = state - old + new := by
  constructor <;> omega

theorem candidate_missing (_total n : Int) (_nonneg : 0 ≤ n) :
    {pred} ↔ n = 0 := by
  omega

def candidateStep (prev oldVal newVal : State) : State :=
  ⟨(fun state old new => {amount}) prev.total oldVal.total newVal.total,
   (fun state old new => {coverage}) prev.observed oldVal.observed newVal.observed⟩

theorem candidate_transaction (prev : State) (oldVal newVal : State) :
    candidateStep prev oldVal newVal = delta prev oldVal newVal := by
  unfold candidateStep delta
  exact congr (congrArg State.mk (candidate_update prev.total oldVal.total newVal.total).1)
    (candidate_update prev.observed oldVal.observed newVal.observed).2

theorem candidate_keyed_summary (rows before after : List SourceRow)
    (touched : UnitKey → Bool) (slot : Key)
    (validOld : (rows.filter fun row ↦ touched row.1).Perm before) :
    candidateStep (summary (groupValues slot rows)) (summary (groupValues slot before))
      (summary (groupValues slot after)) =
      summary (groupValues slot ((rows.filter fun row ↦ !(touched row.1)) ++ after)) := by
  rw [candidate_transaction, batch_summary_correct rows before after touched slot validOld]

theorem candidate_keyed_unit_count (rows before after : List SourceRow)
    (touched : UnitKey → Bool) (slot : Key)
    (validOld : (rows.filter fun row ↦ touched row.1).Perm before) :
    (fun (state old new : Int) => {coverage}) (groupValues slot rows).length
      (groupValues slot before).length (groupValues slot after).length =
      ((groupValues slot ((rows.filter fun row ↦ !(touched row.1)) ++ after)).length : Int) := by
  exact (candidate_update (groupValues slot rows).length (groupValues slot before).length
    (groupValues slot after).length).2.trans (batch_row_count_correct rows before after touched slot validOld)

theorem candidate_missing_on_rows (rows : List (Option Int)) :
    let _total := (summary rows).total
    let n := (summary rows).observed
    {pred} ↔ n = 0 := by
  exact candidate_missing (summary rows).total (summary rows).observed (observed_nonnegative rows)

""" + "\n".join(f"#print axioms {name}" for name in cls.theorems) + "\n"

    @staticmethod
    def check_adapter(candidate):
        from .store import replay_adapter
        return replay_adapter(candidate)
