import MarketPrice.NetLoad

set_option warningAsError true

namespace MarketPrice.NetLoad

theorem add_comm (a b : State) : add a b = add b a := by
  cases a; cases b
  simp [add, Int.add_comm]

/-- Result order is independent of SQL row order in the integer model. -/
theorem summary_perm {xs ys : List (Option Int)} (perm : xs.Perm ys) :
    summary xs = summary ys := by
  induction perm with
  | nil => rfl
  | cons value _ ih => simp [summary, ih]
  | swap a b tail =>
    simp only [summary, ← add_assoc]
    rw [add_comm (contribution b) (contribution a)]
  | trans _ _ left right => exact left.trans right

theorem observed_nonnegative (xs : List (Option Int)) : 0 ≤ (summary xs).observed := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons cell rest ih =>
    cases cell <;> simp [summary, contribution, zero, add] <;> omega

/-- A known measurement is also a physical row. A present NULL is only a physical row. -/
theorem observed_le_physical (xs : List (Option Int)) :
    (summary xs).observed ≤ (xs.length : Int) := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons cell rest ih =>
    cases cell <;> simp [summary, contribution, zero, add] <;> omega

/-- A measured zero keeps a known net load even when no other unit was observed. -/
theorem observed_zero_is_known (demand : Int) :
    netLoad (some demand) (summary [some 0]) = some demand := by
  simp [netLoad, summary, contribution, zero, add]

/-- The unchanged generation summary also suffices when only known demand changes. -/
theorem demand_shift (prior revised : Int) (state : State) :
    netLoad (some revised) state =
      (netLoad (some prior) state).map (· + (revised - prior)) := by
  by_cases noCapacity : state.observed = 0
  · simp [netLoad, noCapacity]
  · simp [netLoad, noCapacity] <;> omega

/-- A composable sequence whose before-image decomposition is part of its witness. -/
inductive Ledger : List (Option Int) → List (Option Int) → Type
  | done (rows) : Ledger rows rows
  | patch (rest old new : List (Option Int)) {result : List (Option Int)}
      (tail : Ledger (rest ++ new) result) : Ledger (rest ++ old) result

def runLedger {start result : List (Option Int)} (state : State) :
    Ledger start result → State
  | .done _ => state
  | .patch _ old new tail => runLedger (delta state (summary old) (summary new)) tail

theorem ledger_correct {start result : List (Option Int)} (ledger : Ledger start result) :
    runLedger (summary start) ledger = summary result := by
  induction ledger with
  | done => rfl
  | patch rest old new tail ih =>
    simp only [runLedger, revisions_correct, ih]

#print axioms summary_perm
#print axioms observed_nonnegative
#print axioms observed_le_physical
#print axioms observed_zero_is_known
#print axioms demand_shift
#print axioms ledger_correct

end MarketPrice.NetLoad
