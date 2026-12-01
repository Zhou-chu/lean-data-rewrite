import MarketPrice.NetLoadInvariant

set_option warningAsError true

namespace MarketPrice.NetLoad.KeyedRevision

abbrev UnitKey := Key × Nat
abbrev SourceRow := UnitKey × Option Int

def sameUnit (k : UnitKey) (row : SourceRow) : Bool := row.1 == k

def sameGroup (slot : Key) (row : SourceRow) : Bool := row.1.1 == slot

def matching (k : UnitKey) (rows : List SourceRow) : List SourceRow :=
  rows.filter (sameUnit k)

def remaining (k : UnitKey) (rows : List SourceRow) : List SourceRow :=
  rows.filter fun row ↦ !(sameUnit k row)

/-- The outer option means row existence. The inner option is the nullable amount. -/
def imageRows (k : UnitKey) : Option (Option Int) → List SourceRow
  | none => []
  | some amount => [(k, amount)]

def replace (rows : List SourceRow) (k : UnitKey) (after : Option (Option Int)) :
    List SourceRow :=
  remaining k rows ++ imageRows k after

def groupValues (slot : Key) (rows : List SourceRow) : List (Option Int) :=
  (rows.filter (sameGroup slot)).map Prod.snd

theorem groupValues_append (slot : Key) (left right : List SourceRow) :
    groupValues slot (left ++ right) = groupValues slot left ++ groupValues slot right := by
  simp [groupValues, List.filter_append]

theorem remaining_matching_perm (rows : List SourceRow) (k : UnitKey) :
    (remaining k rows ++ matching k rows).Perm rows := by
  exact List.perm_append_comm.trans (List.filter_append_perm (sameUnit k) rows)

theorem matching_replace (rows : List SourceRow) (k : UnitKey) (after : Option (Option Int)) :
    matching k (replace rows k after) = imageRows k after := by
  have noneLeft : (remaining k rows).filter (sameUnit k) = [] := by
    simp [remaining, List.filter_filter]
  cases after <;> simp [matching, replace, imageRows, List.filter_append, noneLeft, sameUnit]

/-- Explicit old-image validation links a keyed replacement to the arithmetic rule.
    Row order may change, while both observed count and total stay exact. -/
theorem replacement_summary_correct (rows : List SourceRow) (k : UnitKey) (slot : Key)
    (before after : Option (Option Int))
    (validOld : matching k rows = imageRows k before) :
    delta (summary (groupValues slot rows)) (summary (groupValues slot (imageRows k before)))
      (summary (groupValues slot (imageRows k after))) =
      summary (groupValues slot (replace rows k after)) := by
  have perm := (remaining_matching_perm rows k).filter (sameGroup slot)
  have original := summary_perm (perm.map Prod.snd)
  change summary (groupValues slot (remaining k rows ++ matching k rows)) =
    summary (groupValues slot rows) at original
  rw [← original, groupValues_append, validOld, revisions_correct, replace, groupValues_append]

theorem replacement_net_correct (rows : List SourceRow) (k : UnitKey) (slot : Key)
    (before after : Option (Option Int)) (demand : Option Int)
    (validOld : matching k rows = imageRows k before) :
    netLoad demand
      (delta (summary (groupValues slot rows)) (summary (groupValues slot (imageRows k before)))
        (summary (groupValues slot (imageRows k after)))) =
      netLoad demand (summary (groupValues slot (replace rows k after))) := by
  rw [replacement_summary_correct rows k slot before after validOld]

private theorem keep_before_perm (rows before : List SourceRow) (touched : UnitKey → Bool)
    (validOld : (rows.filter fun row ↦ touched row.1).Perm before) :
    ((rows.filter fun row ↦ !(touched row.1)) ++ before).Perm rows := by
  let keep := rows.filter fun row ↦ !(touched row.1)
  have split : (keep ++ (rows.filter fun row ↦ touched row.1)).Perm rows :=
    List.perm_append_comm.trans (List.filter_append_perm (fun row ↦ touched row.1) rows)
  exact ((List.Perm.refl keep).append validOld.symm).trans split

/-- A batch is allowed to enumerate its validated before images in any order. -/
theorem batch_summary_correct (rows before after : List SourceRow)
    (touched : UnitKey → Bool) (slot : Key)
    (validOld : (rows.filter fun row ↦ touched row.1).Perm before) :
    delta (summary (groupValues slot rows)) (summary (groupValues slot before))
      (summary (groupValues slot after)) =
      summary (groupValues slot ((rows.filter fun row ↦ !(touched row.1)) ++ after)) := by
  let keep := rows.filter fun row ↦ !(touched row.1)
  have replaced := keep_before_perm rows before touched validOld
  have current := summary_perm ((replaced.filter (sameGroup slot)).map Prod.snd)
  change summary (groupValues slot (keep ++ before)) = summary (groupValues slot rows) at current
  rw [← current, groupValues_append, revisions_correct, groupValues_append]

/-- The number of physical rows counts present NULLs as well as observed values. -/
theorem batch_row_count_correct (rows before after : List SourceRow)
    (touched : UnitKey → Bool) (slot : Key)
    (validOld : (rows.filter fun row ↦ touched row.1).Perm before) :
    (groupValues slot rows).length - ((groupValues slot before).length : Int) +
      (groupValues slot after).length =
      ((groupValues slot ((rows.filter fun row ↦ !(touched row.1)) ++ after)).length : Int) := by
  let keep := rows.filter fun row ↦ !(touched row.1)
  have replaced := keep_before_perm rows before touched validOld
  have current := ((replaced.filter (sameGroup slot)).map Prod.snd).length_eq
  change (groupValues slot (keep ++ before)).length = (groupValues slot rows).length at current
  rw [← current, groupValues_append, groupValues_append, List.length_append, List.length_append]
  dsimp [keep]
  omega

#print axioms matching_replace
#print axioms replacement_summary_correct
#print axioms replacement_net_correct
#print axioms batch_summary_correct
#print axioms batch_row_count_correct

end MarketPrice.NetLoad.KeyedRevision
