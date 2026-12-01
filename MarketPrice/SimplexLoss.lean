import Lean

set_option warningAsError true

namespace MarketPrice.SimplexLoss

/-- Differences relative to a fixed base prediction. -/
structure Row where
  residual : Int
  first : Int
  second : Int

structure Summary where
  rr : Int
  r1 : Int
  r2 : Int
  d11 : Int
  d12 : Int
  d22 : Int

def empty : Summary := ⟨0, 0, 0, 0, 0, 0⟩

def merge (x y : Summary) : Summary :=
  ⟨x.rr + y.rr, x.r1 + y.r1, x.r2 + y.r2, x.d11 + y.d11,
   x.d12 + y.d12, x.d22 + y.d22⟩

def one (row : Row) : Summary :=
  let r := row.residual
  let d := row.first
  let e := row.second
  ⟨r*r, r*d, r*e, d*d, d*e, e*e⟩

def collect : List Row → Summary
  | [] => empty
  | x :: xs => merge (one x) (collect xs)

def evaluate (k l g : Int) (s : Summary) : Int :=
  g*g*s.rr - 2*g*(k*s.r1+l*s.r2) + k*k*s.d11 + 2*k*l*s.d12 + l*l*s.d22

def direct (k l g : Int) : List Row → Int
  | [] => 0
  | x :: xs =>
    let residual := g*x.residual-k*x.first-l*x.second
    residual*residual + direct k l g xs

theorem eval_merge (k l g : Int) (x y : Summary) :
    evaluate k l g (merge x y) = evaluate k l g x + evaluate k l g y := by
  simp only [evaluate, merge]
  grind

theorem eval_one (k l g : Int) (x : Row) :
    evaluate k l g (one x) = direct k l g [x] := by
  simp [evaluate, one, direct]
  grind

/-- Covariance moments compute the exact squared loss of any three-model mixture. -/
theorem eval_eq_direct (k l g : Int) (rows : List Row) :
    evaluate k l g (collect rows) = direct k l g rows := by
  induction rows with
  | nil => simp [collect, direct, evaluate, empty]
  | cons x xs ih =>
    rw [collect, eval_merge, eval_one, ih]
    simp [direct]

/-- Any lattice optimum dominates each of the three vertex predictors on the calibration fold. -/
theorem minimum_dominates_vertices (risk : Int → Int → Int) (grid k l : Int) (positive : 0 ≤ grid)
    (optimal : ∀ a b, 0 ≤ a → 0 ≤ b → a+b ≤ grid → risk k l ≤ risk a b) :
    risk k l ≤ risk 0 0 ∧ risk k l ≤ risk grid 0 ∧ risk k l ≤ risk 0 grid := by
  exact ⟨optimal 0 0 (by omega) (by omega) (by omega),
         optimal grid 0 positive (by omega) (by omega),
         optimal 0 grid (by omega) positive (by omega)⟩

#print axioms eval_eq_direct
#print axioms minimum_dominates_vertices

end MarketPrice.SimplexLoss
