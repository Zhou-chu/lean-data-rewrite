import Lean

set_option warningAsError true

namespace MarketPrice.Chronology

structure Dated (α : Type) where
  day : Int
  record : α

def prior (cutoff : Int) (rows : List (Dated α)) : List (Dated α) :=
  rows.filter fun row ↦ decide (row.day < cutoff)

theorem prior_membership (cutoff : Int) (rows : List (Dated α)) (row : Dated α) :
    row ∈ prior cutoff rows ↔ row ∈ rows ∧ row.day < cutoff := by
  simp [prior]

theorem future_filtered_empty (cutoff : Int) (future : List (Dated α))
    (tooLate : ∀ row ∈ future, cutoff ≤ row.day) : prior cutoff future = [] := by
  induction future with
  | nil => rfl
  | cons row rest ih =>
    have skip : ¬ row.day < cutoff := Int.not_lt.mpr (tooLate row (List.mem_cons_self ..))
    have restSkipped := ih fun item member ↦ tooLate item (List.mem_cons_of_mem _ member)
    simpa only [prior, List.filter_cons, decide_eq_false skip, Bool.false_eq_true, if_false] using restSkipped

/-- Late label additions cannot affect a precisely cutoff-indexed training fold. -/
theorem append_future_irrelevant (cutoff : Int) (history future : List (Dated α))
    (tooLate : ∀ row ∈ future, cutoff ≤ row.day) :
    prior cutoff (history ++ future) = prior cutoff history := by
  simp only [prior, List.filter_append]
  have filtered := future_filtered_empty cutoff future tooLate
  change future.filter _ = [] at filtered
  rw [filtered, List.append_nil]

#print axioms prior_membership
#print axioms append_future_irrelevant

end MarketPrice.Chronology
