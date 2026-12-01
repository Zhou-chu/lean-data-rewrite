import Lean

set_option warningAsError true

namespace MarketPrice.SupplyShape

def total : List Int → Int
  | [] => 0
  | x :: xs => x + total xs

def energy : List Int → Int
  | [] => 0
  | x :: xs => x * x + energy xs

theorem total_append (xs ys : List Int) :
    total (xs ++ ys) = total xs + total ys := by
  induction xs with
  | nil => simp [total]
  | cons x xs ih => simp [total, ih, Int.add_assoc]

theorem energy_append (xs ys : List Int) :
    energy (xs ++ ys) = energy xs + energy ys := by
  induction xs with
  | nil => simp [energy]
  | cons x xs ih => simp [energy, ih, Int.add_assoc]

theorem total_nonnegative (xs : List Int) (valid : ∀ x ∈ xs, 0 ≤ x) :
    0 ≤ total xs := by
  induction xs with
  | nil => exact Int.le_refl 0
  | cons x xs ih =>
    exact Int.add_nonneg (valid x (by simp)) (ih (fun y hy ↦ valid y (by simp [hy])))

/-- After clearing the positive denominator, the concentration index is at most one.
    The inference contract checks nonnegative capacities before using this conclusion. -/
theorem energy_le_total_sq (xs : List Int) (valid : ∀ x ∈ xs, 0 ≤ x) :
    energy xs ≤ total xs * total xs := by
  induction xs with
  | nil => decide
  | cons x xs ih =>
    have hx := valid x (by simp)
    have hxs : ∀ y ∈ xs, 0 ≤ y := fun y hy ↦ valid y (by simp [hy])
    have hprod := Int.mul_nonneg hx (total_nonnegative xs hxs)
    have last : x * x + total xs * total xs + (x * total xs + x * total xs) =
        (x + total xs) * (x + total xs) := by grind
    simp only [energy, total, ← last]
    have htail := ih hxs
    omega

#print axioms total_append
#print axioms energy_append
#print axioms energy_le_total_sq

end MarketPrice.SupplyShape
