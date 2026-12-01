import Lean

set_option warningAsError true

namespace MarketPrice

/-- Integer residual against the first model, and the difference of the two models. -/
structure Row where
  y : Int
  low : Int
  high : Int
  deriving Repr

def residual (row : Row) : Int := row.y - row.low
def delta (row : Row) : Int := row.high - row.low

/-- The regional energy and the three coefficients of the residual quadratic. -/
structure Moments where
  energy : Int
  rr : Int
  rd : Int
  dd : Int
  deriving Repr

def empty : Moments := ⟨0, 0, 0, 0⟩

def merge (a b : Moments) : Moments :=
  ⟨a.energy + b.energy, a.rr + b.rr, a.rd + b.rd, a.dd + b.dd⟩

def collectRow (row : Row) : Moments :=
  let r := residual row
  let d := delta row
  ⟨row.y * row.y, r * r, r * d, d * d⟩

def collect : List Row → Moments
  | [] => empty
  | row :: rows => merge (collectRow row) (collect rows)

def scaledLoss (row : Row) (k grid : Int) : Int :=
  let e := grid * residual row - k * delta row
  e * e

def expanded (s : Moments) (k grid : Int) : Int :=
  grid * grid * s.rr - 2 * grid * k * s.rd + k * k * s.dd

def direct (k grid : Int) : List Row → Int
  | [] => 0
  | row :: rows => scaledLoss row k grid + direct k grid rows

theorem merge_assoc (a b c : Moments) :
    merge (merge a b) c = merge a (merge b c) := by
  cases a; cases b; cases c
  simp [merge, Int.add_assoc]

theorem merge_comm (a b : Moments) : merge a b = merge b a := by
  cases a; cases b
  simp [merge, Int.add_comm]

theorem collect_append (xs ys : List Row) :
    collect (xs ++ ys) = merge (collect xs) (collect ys) := by
  induction xs with
  | nil => simp [collect, merge, empty]
  | cons x xs ih => simp [collect, ih, merge_assoc]

theorem expanded_merge (a b : Moments) (k grid : Int) :
    expanded (merge a b) k grid = expanded a k grid + expanded b k grid := by
  simp only [expanded, merge]
  grind

theorem expanded_row (row : Row) (k grid : Int) :
    expanded (collectRow row) k grid = scaledLoss row k grid := by
  simp only [expanded, collectRow, scaledLoss]
  grind

theorem expanded_eq_direct (rows : List Row) (k grid : Int) :
    expanded (collect rows) k grid = direct k grid rows := by
  induction rows with
  | nil => simp [collect, direct, expanded, empty]
  | cons row rows ih => simp [collect, direct, expanded_merge, expanded_row, ih]

/-- Clearing positive denominators reduces the vertex argument to an integer identity. -/
theorem completed_square (a b c k grid : Int) :
    a * (a * k * k - 2 * b * k * grid + c * grid * grid)
      = (a * k - b * grid) * (a * k - b * grid) + (a * c - b * b) * grid * grid := by
  grind

/-- A positive quadratic orders grid points by squared distance to its vertex.
    The vertex is represented without division by comparing `a*k - b*grid`. -/
theorem objective_order_iff_distance (a b c k j grid : Int) (positive : 0 < a) :
    a * k * k - 2 * b * k * grid + c * grid * grid ≤
      a * j * j - 2 * b * j * grid + c * grid * grid ↔
    (a * k - b * grid) * (a * k - b * grid) ≤
      (a * j - b * grid) * (a * j - b * grid) := by
  have hk := completed_square a b c k grid
  have hj := completed_square a b c j grid
  constructor
  · intro h
    have scaled := Int.mul_le_mul_of_nonneg_left h (Int.le_of_lt positive)
    omega
  · intro h
    apply Int.le_of_mul_le_mul_left _ positive
    omega

#print axioms merge_assoc
#print axioms merge_comm
#print axioms collect_append
#print axioms expanded_eq_direct
#print axioms completed_square
#print axioms objective_order_iff_distance

end MarketPrice
