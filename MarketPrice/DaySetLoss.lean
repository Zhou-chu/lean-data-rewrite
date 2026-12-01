import Lean

set_option warningAsError true

namespace MarketPrice.DaySetLoss

structure Day where
  selected : Bool
  squaredError : Int
  priceEnergy : Int

def moments : List Day → Int × Int
  | [] => (0, 0)
  | row :: rows =>
    if row.selected then
      ((moments rows).1 + row.squaredError, (moments rows).2 + row.priceEnergy)
    else moments rows

/-- For each selected subset, numerator and denominator can be split independently.
    Division is performed after combining halves to preserve the course loss. -/
theorem split_moments (left right : List Day) :
    moments (left ++ right) =
      ((moments left).1+(moments right).1, (moments left).2+(moments right).2) := by
  induction left with
  | nil => simp [moments]
  | cons row rows ih =>
    cases row with
    | mk sel err power =>
      cases sel <;> simp [moments, ih] <;> omega

def weightedDays (error coefficient : Nat → Rat) : List Nat → Rat
  | [] => 0
  | i :: rest => error i * coefficient i + weightedDays error coefficient rest

def summedWeight (day : Nat) : List (Nat → Rat) → Rat
  | [] => 0
  | weight :: rest => weight day + summedWeight day rest

def summedRisk (days : List Nat) (error : Nat → Rat) : List (Nat → Rat) → Rat
  | [] => 0
  | weight :: rest => weightedDays error weight days + summedRisk days error rest

theorem weightedDays_add (error p q : Nat → Rat) (days : List Nat) :
    weightedDays error (fun i ↦ p i + q i) days =
      weightedDays error p days + weightedDays error q days := by
  induction days with
  | nil => simp [weightedDays, Rat.zero_add]
  | cons i rest ih =>
    simp only [weightedDays, Rat.mul_add, ih]
    grind

/-- A subset coefficient is the inverse regional energy on selected days and zero elsewhere.
    One coefficient per day can therefore be reused for every fixed model's subset risk. -/
theorem factor_subset_risk (days : List Nat) (error : Nat → Rat) (weights : List (Nat → Rat)) :
    summedRisk days error weights = weightedDays error (fun i ↦ summedWeight i weights) days := by
  induction weights with
  | nil =>
    induction days with
    | nil => rfl
    | cons i rest ih =>
      change 0 = error i * 0 + weightedDays error (fun _ ↦ 0) rest
      simpa only [Rat.mul_zero, Rat.zero_add] using ih
  | cons weight rest ih =>
    simpa only [summedRisk, summedWeight, ih] using
      (weightedDays_add error weight (fun i ↦ summedWeight i rest) days).symm

#print axioms split_moments
#print axioms factor_subset_risk

end MarketPrice.DaySetLoss
