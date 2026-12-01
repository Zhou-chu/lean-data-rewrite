import Lean

set_option warningAsError true

namespace MarketPrice.Reserve

structure Region where
  firm : Int
  net : Int

def margin (row : Region) : Int := row.firm - row.net

def sumBy (column : Region → Int) : List Region → Int
  | [] => 0
  | first :: rest => column first + sumBy column rest

theorem sum_margin (rows : List Region) :
    sumBy margin rows = sumBy Region.firm rows - sumBy Region.net rows := by
  induction rows with
  | nil => rfl
  | cons first rest ih =>
    simp only [sumBy, margin, ih]
    omega

def observedMargins : List (Option Region) → Option (List Region)
  | [] => some []
  | first :: rest => do
    let row ← first
    let tail ← observedMargins rest
    return row :: tail

def regionalRoute (observations : List (Option Region)) : Option Int :=
  (observedMargins observations).map (sumBy margin)

def systemRoute (observations : List (Option Region)) : Option Int :=
  (observedMargins observations).map fun rows => sumBy Region.firm rows - sumBy Region.net rows

/-- Both routes preserve absence of any required regional value. -/
theorem compatible_routes (observations : List (Option Region)) :
    regionalRoute observations = systemRoute observations := by
  unfold regionalRoute systemRoute
  cases observedMargins observations with
  | none => rfl
  | some rows => simp only [Option.map_some, sum_margin]

#print axioms sum_margin
#print axioms compatible_routes

end MarketPrice.Reserve
