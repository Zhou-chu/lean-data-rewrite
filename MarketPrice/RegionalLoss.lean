import MarketPrice.Blend
import MarketPrice.SupplyShape

set_option warningAsError true

namespace MarketPrice.RegionalLoss

/-- One region's nonnegative weight and its integer numerator for each decision.
    A common positive denominator can encode any finite rational scoring fold. -/
structure Term (Decision : Type) where
  weight : Int
  loss : Decision → Int

def total {Decision : Type} : List (Term Decision × Decision) → Int
  | [] => 0
  | (r, choice) :: rows => r.weight * r.loss choice + total rows

def common {Decision : Type} (choice : Decision) :
    List (Term Decision × Decision) → Int
  | [] => 0
  | (r, _) :: rows => r.weight * r.loss choice + common choice rows

/-- Clearing denominators lets a regional scaling factor be assigned to every row.
    This is the exact objective represented by per-row weights in the trainer. -/
theorem row_weights_reassociate (weight : Int) (squaredErrors : List Int) :
    (squaredErrors.map (weight * ·)).sum = weight * squaredErrors.sum := by
  induction squaredErrors with
  | nil => simp
  | cons x xs ih => simp [ih, Int.mul_add]

theorem energy_scale (scale : Int) (values : List Int) :
    SupplyShape.energy (values.map (scale * ·)) =
      scale * scale * SupplyShape.energy values := by
  induction values with
  | nil => simp [SupplyShape.energy]
  | cons v tail ih =>
    simp only [List.map_cons, SupplyShape.energy, ih]
    grind

/-- Scaling prices and residuals by the same constant preserves normalized regional loss
    when both denominators are positive. This statement clears those denominators. -/
theorem normalizing_target_preserves_loss (scale : Int) (labels errors : List Int) :
    SupplyShape.energy (errors.map (scale * ·)) * SupplyShape.energy labels =
      SupplyShape.energy errors * SupplyShape.energy (labels.map (scale * ·)) := by
  simp only [energy_scale]
  grind

theorem dominates_common {Decision : Type} (choice : Decision)
    (rows : List (Term Decision × Decision))
    (valid : ∀ row ∈ rows, 0 ≤ row.1.weight ∧ row.1.loss row.2 ≤ row.1.loss choice) :
    total rows ≤ common choice rows := by
  induction rows with
  | nil => simp [total, common]
  | cons head tail ih =>
    have h := valid head (by simp)
    have htail : ∀ row ∈ tail, 0 ≤ row.1.weight ∧ row.1.loss row.2 ≤ row.1.loss choice :=
      fun row hr ↦ valid row (by simp [hr])
    have combined := Int.add_le_add (Int.mul_le_mul_of_nonneg_left h.2 h.1) (ih htail)
    cases head
    exact combined

/-- Adding a nonnegative penalty toward a common choice changes only the quadratic moments. -/
theorem penalized_quadratic (a b c penalty k grid anchor : Int) :
    a * k * k - 2 * b * k * grid + c * grid * grid +
      penalty * (k - anchor) * (k - anchor) =
    (a + penalty) * k * k - 2 * b * k * grid -
      2 * penalty * anchor * k + c * grid * grid + penalty * anchor * anchor := by
  grind

#print axioms row_weights_reassociate
#print axioms normalizing_target_preserves_loss
#print axioms dominates_common
#print axioms penalized_quadratic

end MarketPrice.RegionalLoss
