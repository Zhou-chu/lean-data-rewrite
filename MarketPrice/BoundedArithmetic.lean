import Lean

set_option warningAsError true

namespace MarketPrice.BoundedArithmetic

inductive Expr where
  | leaf (value : Int)
  | add (left right : Expr)
  | sub (left right : Expr)

def eval : Expr → Int
  | .leaf value => value
  | .add left right => eval left + eval right
  | .sub left right => eval left - eval right

def leafCount : Expr → Nat
  | .leaf _ => 1
  | .add left right | .sub left right => leafCount left + leafCount right

def Within (limit value : Int) : Prop := -limit ≤ value ∧ value ≤ limit

def boundedLeaves (cap : Int) : Expr → Prop
  | .leaf value => Within cap value
  | .add left right | .sub left right => boundedLeaves cap left ∧ boundedLeaves cap right

def allWithin (cap : Int) : Expr → Prop
  | .leaf value => Within cap value
  | .add left right =>
    Within cap (eval (.add left right)) ∧ allWithin cap left ∧ allWithin cap right
  | .sub left right =>
    Within cap (eval (.sub left right)) ∧ allWithin cap left ∧ allWithin cap right

theorem eval_within (expr : Expr) (cap : Int) (h : boundedLeaves cap expr) :
    Within (cap * (leafCount expr : Int)) (eval expr) := by
  induction expr with
  | leaf value => simpa [boundedLeaves, leafCount, eval] using h
  | add left right hl hr =>
    have leftRange := hl h.1
    have rightRange := hr h.2
    simp only [leafCount, Int.natCast_add, Int.mul_add, eval, Within] at *
    omega
  | sub left right hl hr =>
    have leftRange := hl h.1
    have rightRange := hr h.2
    simp only [leafCount, Int.natCast_add, Int.mul_add, eval, Within] at *
    omega

private theorem root_within (expr : Expr) (input output : Int) (leaves : Nat)
    (inputNonnegative : 0 ≤ input) (budget : input * (leaves : Int) ≤ output)
    (size : leafCount expr ≤ leaves) (values : boundedLeaves input expr) :
    Within output (eval expr) := by
  have bounded := eval_within expr input values
  have order : (leafCount expr : Int) ≤ leaves := Int.ofNat_le.mpr size
  have upper := Int.le_trans (Int.mul_le_mul_of_nonneg_left order inputNonnegative) budget
  unfold Within at *
  omega

/-- A grammar bound controls every intermediate, including large opposing terms. -/
theorem all_results_fit (expr : Expr) (input output : Int) (leaves : Nat)
    (inputNonnegative : 0 ≤ input) (budget : input * (leaves : Int) ≤ output)
    (size : leafCount expr ≤ leaves) (values : boundedLeaves input expr) :
    allWithin output expr := by
  induction expr with
  | leaf value => exact root_within (.leaf value) input output leaves inputNonnegative budget size values
  | add left right ihl ihr =>
    have node := root_within (.add left right) input output leaves inputNonnegative budget size values
    change leafCount left + leafCount right ≤ leaves at size
    exact ⟨node, ihl (by omega) values.1, ihr (by omega) values.2⟩
  | sub left right ihl ihr =>
    have node := root_within (.sub left right) input output leaves inputNonnegative budget size values
    change leafCount left + leafCount right ≤ leaves at size
    exact ⟨node, ihl (by omega) values.1, ihr (by omega) values.2⟩

def aggregateLimit : Int := 100000000000000 * (2^63 - 1)
def decimalLimit : Int := 10^38 - 1

theorem sum_within (values : List Int) (cellLimit : Int)
    (bounded : ∀ value ∈ values, Within cellLimit value) :
    Within (cellLimit * (values.length : Int)) values.sum := by
  induction values with
  | nil => simp [Within]
  | cons value rest ih =>
    have here := bounded value (List.mem_cons_self ..)
    have remaining := ih fun cell member ↦ bounded cell (List.mem_cons_of_mem _ member)
    simp only [List.length_cons, List.sum_cons, Int.natCast_add, Int.mul_add, Within] at *
    omega

theorem duckdb_aggregate_fits (values : List Int) (rowLimit : values.length ≤ 2^63 - 1)
    (bounded : ∀ value ∈ values, Within 100000000000000 value) : Within aggregateLimit values.sum := by
  have lower := sum_within values 100000000000000 bounded
  have size : (values.length : Int) ≤ ((2^63 - 1 : Nat) : Int) := Int.ofNat_le.mpr rowLimit
  unfold Within aggregateLimit at *
  omega

theorem duckdb_expr_fits (expr : Expr) (size : leafCount expr ≤ 100)
    (values : boundedLeaves aggregateLimit expr) : allWithin decimalLimit expr :=
  all_results_fit expr aggregateLimit decimalLimit 100 (by decide) (by decide) size values

#print axioms eval_within
#print axioms duckdb_aggregate_fits
#print axioms duckdb_expr_fits

end MarketPrice.BoundedArithmetic
