import Lean

set_option warningAsError true

namespace MarketPrice.CompetitionScore

/-- The argument is already the nonnegative square root of normalized loss. -/
def score (root : Rat) : Rat := (1 + root)⁻¹

theorem score_reverses_root_order (low high : Rat)
    (lowNonnegative : 0 ≤ low) (highNonnegative : 0 ≤ high) :
    score high ≤ score low ↔ low ≤ high := by
  have lowPositive : 0 < 1 + low := by grind
  have highPositive : 0 < 1 + high := by grind
  have lowNonzero : 1 + low ≠ 0 := by grind
  have highNonzero : 1 + high ≠ 0 := by grind
  have positive : 0 < (1 + low) * (1 + high) := Rat.mul_pos lowPositive highPositive
  have left : ((1 + low) * (1 + high)) * score high = 1 + low := by
    rw [score, Rat.mul_assoc, Rat.mul_inv_cancel _ highNonzero, Rat.mul_one]
  have right : ((1 + low) * (1 + high)) * score low = 1 + high := by
    rw [Rat.mul_comm (1 + low) (1 + high), score, Rat.mul_assoc, Rat.mul_inv_cancel _ lowNonzero, Rat.mul_one]
  constructor
  · intro h
    have scaled := Rat.mul_le_mul_of_nonneg_left h (Rat.le_of_lt positive)
    rw [left, right] at scaled
    grind
  · intro h
    apply Rat.le_of_mul_le_mul_left _ positive
    rw [left, right]
    grind

theorem square_order_iff (low high : Rat) (lowNonnegative : 0 ≤ low) (highNonnegative : 0 ≤ high) :
    low*low ≤ high*high ↔ low ≤ high := by
  constructor
  · intro h
    by_cases ordered : low ≤ high
    · exact ordered
    · have reversal := Rat.not_le.mp ordered
      have lowPositive : 0 < low := by grind
      have upper := Rat.mul_lt_mul_of_pos_right reversal lowPositive
      have lower := Rat.mul_le_mul_of_nonneg_left (Rat.le_of_lt reversal) highNonnegative
      grind
  · intro h
    exact Rat.le_trans (Rat.mul_le_mul_of_nonneg_right h lowNonnegative)
      (Rat.mul_le_mul_of_nonneg_left h highNonnegative)

theorem score_reverses_loss_order (lowRoot highRoot : Rat)
    (lowNonnegative : 0 ≤ lowRoot) (highNonnegative : 0 ≤ highRoot) :
    score highRoot ≤ score lowRoot ↔ lowRoot*lowRoot ≤ highRoot*highRoot :=
  (score_reverses_root_order _ _ lowNonnegative highNonnegative).trans
    (square_order_iff _ _ lowNonnegative highNonnegative).symm

structure Weeks where
  first : Rat
  second : Rat
  third : Rat

def overall (root : Weeks) : Rat :=
  (2 * score root.first + 3 * score root.second + 5 * score root.third) / 10

/-- Per-week dominance transfers to the course's weighted three-week score. -/
theorem overall_mono (low high : Weeks)
    (first : 0 ≤ low.first ∧ low.first ≤ high.first)
    (second : 0 ≤ low.second ∧ low.second ≤ high.second)
    (third : 0 ≤ low.third ∧ low.third ≤ high.third) :
    overall high ≤ overall low := by
  have a := (score_reverses_root_order _ _ first.1 (Rat.le_trans first.1 first.2)).mpr first.2
  have b := (score_reverses_root_order _ _ second.1 (Rat.le_trans second.1 second.2)).mpr second.2
  have c := (score_reverses_root_order _ _ third.1 (Rat.le_trans third.1 third.2)).mpr third.2
  have wa := Rat.mul_le_mul_of_nonneg_left a (show (0 : Rat) ≤ 2 by grind)
  have wb := Rat.mul_le_mul_of_nonneg_left b (show (0 : Rat) ≤ 3 by grind)
  have wc := Rat.mul_le_mul_of_nonneg_left c (show (0 : Rat) ≤ 5 by grind)
  have combined : 2 * score high.first + 3 * score high.second + 5 * score high.third ≤
      2 * score low.first + 3 * score low.second + 5 * score low.third := by grind
  have scale : 0 ≤ (10 : Rat)⁻¹ := Rat.le_of_lt (Rat.inv_pos.mpr (by grind))
  simpa [overall, Rat.div_def] using Rat.mul_le_mul_of_nonneg_right combined scale

def meanLoss (root : Weeks) : Rat :=
  (root.first*root.first + root.second*root.second + root.third*root.third) / 3

def nonnegative (root : Weeks) : Prop := 0 ≤ root.first ∧ 0 ≤ root.second ∧ 0 ≤ root.third

/-- A smaller mean loss can coexist with a smaller weighted three-week score. -/
theorem mean_order_can_disagree :
    ∃ low high : Weeks, nonnegative low ∧ nonnegative high ∧
      meanLoss low < meanLoss high ∧ overall low < overall high := by
  refine ⟨⟨2/5, 2/5, 9/10⟩, ⟨7/10, 7/10, 1/2⟩, ?_, ?_, ?_, ?_⟩
  all_goals (try unfold nonnegative) <;> decide +kernel

#print axioms score_reverses_root_order
#print axioms score_reverses_loss_order
#print axioms overall_mono
#print axioms mean_order_can_disagree

end MarketPrice.CompetitionScore
