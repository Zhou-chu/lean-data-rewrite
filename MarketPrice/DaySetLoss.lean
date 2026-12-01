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

structure Sample where
  selected : Nat → Bool
  priceEnergy : Rat

def Sample.coefficient (sample : Sample) (day : Nat) : Rat :=
  if sample.selected day then 1 / sample.priceEnergy else 0

def selectedError (sample : Sample) (error : Nat → Rat) : List Nat → Rat
  | [] => 0
  | day :: rest =>
    if sample.selected day then error day + selectedError sample error rest
    else selectedError sample error rest

theorem sample_coefficient_correct (sample : Sample) (error : Nat → Rat) (days : List Nat) :
    weightedDays error sample.coefficient days = selectedError sample error days * (1 / sample.priceEnergy) := by
  induction days with
  | nil => simp [weightedDays, selectedError, Rat.zero_mul]
  | cons i rest ih =>
    cases mark : sample.selected i <;>
      simp [weightedDays, selectedError, Sample.coefficient, mark, ih, Rat.add_mul, Rat.mul_zero, Rat.zero_add]

def directSampleRisk (days : List Nat) (error : Nat → Rat) : List Sample → Rat
  | [] => 0
  | sample :: rest =>
    selectedError sample error days * (1 / sample.priceEnergy) + directSampleRisk days error rest

/-- Exact rearrangement of the masked regional losses, with a positive energy required
    by the scoring contract for each input sample. Normalization by sample count is common. -/
theorem factor_normalized_risk (days : List Nat) (error : Nat → Rat) (samples : List Sample) :
    directSampleRisk days error samples =
      weightedDays error (fun i ↦ summedWeight i (samples.map Sample.coefficient)) days := by
  rw [← factor_subset_risk]
  induction samples with
  | nil => rfl
  | cons sample rest ih => simp [directSampleRisk, summedRisk, sample_coefficient_correct, ih]

#print axioms split_moments
#print axioms factor_subset_risk
#print axioms factor_normalized_risk

end MarketPrice.DaySetLoss
