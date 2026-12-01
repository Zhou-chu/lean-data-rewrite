import Lean

set_option warningAsError true

namespace MarketPrice.NetLoad

structure State where
  total : Int
  observed : Int
  deriving DecidableEq, Repr

def zero : State := ⟨0, 0⟩

def add (a b : State) : State := ⟨a.total + b.total, a.observed + b.observed⟩

def contribution : Option Int → State
  | none => zero
  | some mw => ⟨mw, 1⟩

def summary : List (Option Int) → State
  | [] => zero
  | x :: xs => add (contribution x) (summary xs)

def delta (state old new : State) : State :=
  ⟨state.total - old.total + new.total,
   state.observed - old.observed + new.observed⟩

def netLoad (demand : Option Int) (state : State) : Option Int :=
  if state.observed = 0 then none else demand.map (· - state.total)

theorem add_assoc (a b c : State) : add (add a b) c = add a (add b c) := by
  cases a; cases b; cases c
  simp [add, Int.add_assoc]

theorem sum_append (xs ys : List (Option Int)) :
    summary (xs ++ ys) = add (summary xs) (summary ys) := by
  induction xs with
  | nil => simp [summary, add, zero]
  | cons x xs ih => simp [summary, ih, add_assoc]

/-- Replace exactly the before-image subbag, leaving the remaining observations in place. -/
theorem revisions_correct (unchanged before after : List (Option Int)) :
    delta (summary (unchanged ++ before)) (summary before) (summary after) =
      summary (unchanged ++ after) := by
  rw [sum_append, sum_append]
  simp [delta, add]

abbrev Key := Nat × Nat
abbrev Record := Key × Option Int

def valuesAt (key : Key) (records : List Record) : List (Option Int) :=
  (records.filter fun record => record.1 == key).map Prod.snd

/-- One theorem for every region/time key, including keys outside the change batch. -/
theorem keyed_correct (k : Key) (demand : Option Int)
    (unchanged before after : List Record) :
    netLoad demand
      (delta (summary (valuesAt k (unchanged ++ before)))
        (summary (valuesAt k before)) (summary (valuesAt k after))) =
      netLoad demand (summary (valuesAt k (unchanged ++ after))) := by
  simp only [valuesAt, List.filter_append, List.map_append]
  rw [revisions_correct]

#print axioms sum_append
#print axioms revisions_correct
#print axioms keyed_correct

end MarketPrice.NetLoad
